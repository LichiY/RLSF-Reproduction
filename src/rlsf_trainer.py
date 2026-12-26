from dataclasses import dataclass
import math
import time
from typing import Callable, Optional

from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StopStringCriteria,
    StoppingCriteriaList,
)
from trl import AutoModelForCausalLMWithValueHead

from runtime_guard import get_gpu_memory_stats
from symbolic_reasoners import TokenFeedbackResult


@dataclass
class SFTConfigParams:
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    batch_size: int = 8
    epochs: int = 3
    max_seq_len: int = 512
    grad_clip: float = 1.0


@dataclass
class RLSFPPOParams:
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    learning_rate: float = 3e-5
    kl_coef: float = 0.05
    gamma: float = 0.99
    rlsf_gamma: float = 0.90
    rlsf_eos_bonus: float = 0.50
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    vf_coef: float = 0.5
    ppo_epochs: int = 2
    mini_batch_size: int = 8
    rollout_prompts_per_step: int = 4
    num_return_sequences: int = 2
    total_ppo_steps: int = 40
    max_new_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9
    grad_clip: float = 1.0


def load_tokenizer(model_path: str):
    # 加载Rust高速分词器以保证支持字符级offset_mapping对齐
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if not tok.is_fast:
        raise RuntimeError(f"模型分词器不支持Fast Offset Mapping: {model_path}")
    if tok.eos_token_id is None:
        tok.eos_token = "</s>"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(model_path: str, tokenizer, load_in_4bit: bool = False) -> torch.nn.Module:
    # 以bfloat16或4bit NF4量化精度在当前可见单卡cuda:0上加载因果语言模型
    if load_in_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_cfg,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
        )
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if model.config.eos_token_id is None and tokenizer.eos_token_id is not None:
        model.config.eos_token_id = tokenizer.eos_token_id
    model.config.use_cache = not load_in_4bit
    return model


def build_lora_config(r: int = 16, alpha: int = 16, dropout: float = 0.05) -> LoraConfig:
    # 按论文附录D配置作用于全部自注意力与FFN线性层的秩16适配器
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )


_STOP_CRITERIA_CACHE: dict[tuple[int, tuple[str, ...]], StoppingCriteriaList] = {}


@torch.no_grad()
def generate_batch_responses(
    model: torch.nn.Module,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int = 128,
    do_sample: bool = False,
    temperature: float = 0.0,
    top_p: float = 1.0,
    num_return_sequences: int = 1,
    stop_strings: Optional[list[str]] = None,
) -> list[str]:
    # 批量生成模型响应并自动截断提示前缀
    was_training = model.training
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
    input_ids = enc["input_ids"].to("cuda:0")
    attention_mask = enc["attention_mask"].to("cuda:0")
    prompt_len = input_ids.size(1)

    gen_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "num_return_sequences": num_return_sequences,
    }
    if do_sample and temperature > 0.0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    else:
        gen_kwargs["do_sample"] = False

    if stop_strings:
        cache_key = (id(tokenizer), tuple(stop_strings))
        if cache_key not in _STOP_CRITERIA_CACHE:
            _STOP_CRITERIA_CACHE[cache_key] = StoppingCriteriaList(
                [StopStringCriteria(tokenizer=tokenizer, stop_strings=stop_strings)]
            )
        gen_kwargs["stopping_criteria"] = _STOP_CRITERIA_CACHE[cache_key]

    gen_model = model.pretrained_model if isinstance(model, AutoModelForCausalLMWithValueHead) else model
    out_ids = gen_model.generate(**gen_kwargs)

    decoded: list[str] = []
    for row in out_ids:
        resp_tokens = row[prompt_len:]
        text = tokenizer.decode(resp_tokens, skip_special_tokens=True)
        if stop_strings:
            for st in stop_strings:
                pos = text.find(st)
                if pos != -1:
                    text = text[:pos]
        decoded.append(text)

    tokenizer.padding_side = orig_side
    if was_training:
        model.train()
    return decoded


def train_sft_lora(
    base_model_path: str,
    tokenizer,
    train_pairs: list[tuple[str, str]],
    save_adapter_dir: str,
    cfg: SFTConfigParams,
    load_in_4bit: bool = False,
) -> tuple[torch.nn.Module, list[dict]]:
    # 执行有监督微调SFT并仅在目标响应词元上计算交叉熵损失
    base_model = load_base_model(base_model_path, tokenizer, load_in_4bit=load_in_4bit)
    lora_cfg = build_lora_config(cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout)
    model = get_peft_model(base_model, lora_cfg)
    model.train()

    encoded_samples = []
    eos_id = tokenizer.eos_token_id
    for prompt_text, target_text in train_pairs:
        p_ids = tokenizer(prompt_text, add_special_tokens=True, truncation=True, max_length=cfg.max_seq_len // 2)["input_ids"]
        r_ids = tokenizer(target_text, add_special_tokens=False, truncation=True, max_length=cfg.max_seq_len // 2)["input_ids"]
        if not r_ids or r_ids[-1] != eos_id:
            r_ids = r_ids + [eos_id]
        full_ids = (p_ids + r_ids)[: cfg.max_seq_len]
        labels = ([-100] * len(p_ids) + r_ids)[: cfg.max_seq_len]
        if any(lb != -100 for lb in labels):
            encoded_samples.append((full_ids, labels))

    if not encoded_samples:
        raise RuntimeError("SFT编码后无有效训练样本")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
        weight_decay=0.01,
    )
    total_steps = max(1, math.ceil(len(encoded_samples) / cfg.batch_size) * cfg.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=cfg.learning_rate * 0.1)

    pad_id = tokenizer.pad_token_id
    history: list[dict] = []
    step_idx = 0
    t_start = time.perf_counter()

    for epoch in range(cfg.epochs):
        perm = torch.randperm(len(encoded_samples)).tolist()
        for start in range(0, len(perm), cfg.batch_size):
            batch_indices = perm[start : start + cfg.batch_size]
            max_len = max(len(encoded_samples[i][0]) for i in batch_indices)
            input_batch = []
            mask_batch = []
            label_batch = []
            for i in batch_indices:
                ids, lbs = encoded_samples[i]
                pad_len = max_len - len(ids)
                input_batch.append(ids + [pad_id] * pad_len)
                mask_batch.append([1] * len(ids) + [0] * pad_len)
                label_batch.append(lbs + [-100] * pad_len)

            inp_t = torch.tensor(input_batch, dtype=torch.long, device="cuda:0")
            msk_t = torch.tensor(mask_batch, dtype=torch.long, device="cuda:0")
            lbl_t = torch.tensor(label_batch, dtype=torch.long, device="cuda:0")

            optimizer.zero_grad(set_to_none=True)
            outputs = model(input_ids=inp_t, attention_mask=msk_t, labels=lbl_t)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()

            step_idx += 1
            history.append(
                {
                    "step": step_idx,
                    "epoch": epoch + 1,
                    "loss": round(float(loss.item()), 5),
                    "elapsed_sec": round(time.perf_counter() - t_start, 2),
                }
            )

    model.save_pretrained(save_adapter_dir)
    model.eval()
    return model, history


def load_value_head_policy_from_sft(
    base_model_path: str,
    sft_adapter_dir: Optional[str],
    tokenizer,
    lora_r: int = 16,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    load_in_4bit: bool = False,
) -> AutoModelForCausalLMWithValueHead:
    # 将SFT权重合并或加载为参考基座并挂载新秩16适配器与TRL价值头
    if load_in_4bit:
        if sft_adapter_dir is not None:
            merged_cpu = AutoModelForCausalLM.from_pretrained(base_model_path, torch_dtype=torch.bfloat16, device_map="cpu")
            merged_cpu = PeftModel.from_pretrained(merged_cpu, sft_adapter_dir).merge_and_unload()
            tmp_merged = f"{sft_adapter_dir}_merged_bf16"
            merged_cpu.save_pretrained(tmp_merged)
            del merged_cpu
            torch.cuda.empty_cache()
            base = load_base_model(tmp_merged, tokenizer, load_in_4bit=True)
        else:
            base = load_base_model(base_model_path, tokenizer, load_in_4bit=True)
    else:
        base = load_base_model(base_model_path, tokenizer, load_in_4bit=False)
        if sft_adapter_dir is not None:
            sft_peft = PeftModel.from_pretrained(base, sft_adapter_dir)
            base = sft_peft.merge_and_unload()
            if hasattr(base, "peft_config"):
                delattr(base, "peft_config")

    rl_lora = build_lora_config(lora_r, lora_alpha, lora_dropout)
    peft_policy = get_peft_model(base, rl_lora)
    vh_model = AutoModelForCausalLMWithValueHead.from_pretrained(peft_policy)
    vh_model.to("cuda:0")
    vh_model.v_head.to(dtype=torch.float32, device="cuda:0")
    return vh_model


def tokenize_response_with_offsets(
    tokenizer,
    response_text: str,
    max_resp_tokens: int,
) -> tuple[list[int], list[tuple[int, int]]]:
    # 将生成文本重编码为词元序列与精确字符区间并附加EOS词元
    enc = tokenizer(
        response_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max(1, max_resp_tokens - 1),
    )
    ids = list(enc["input_ids"])
    offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
    ids.append(tokenizer.eos_token_id)
    offsets.append((0, 0))
    return ids, offsets


def compute_action_logprobs_and_values(
    vh_model: AutoModelForCausalLMWithValueHead,
    full_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: list[int],
    resp_lens: list[int],
    max_resp_len: int,
    use_ref: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    # 对齐提取响应词元的动作对数概率及生成前状态价值估计
    if use_ref:
        with torch.no_grad():
            with vh_model.pretrained_model.disable_adapter():
                base_out = vh_model.pretrained_model(
                    input_ids=full_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
                logits = base_out.logits
        values = None
    else:
        logits, _, values = vh_model(
            input_ids=full_ids,
            attention_mask=attention_mask,
            return_dict=True,
            use_cache=False,
        )

    bsz = full_ids.size(0)
    logprobs_out = torch.zeros((bsz, max_resp_len), dtype=torch.float32, device=full_ids.device)
    values_out = (
        torch.zeros((bsz, max_resp_len), dtype=torch.float32, device=full_ids.device)
        if values is not None
        else None
    )

    for i in range(bsz):
        lp = prompt_lens[i]
        lr = resp_lens[i]
        slice_logits = logits[i, lp - 1 : lp - 1 + lr, :].float()
        target_ids = full_ids[i, lp : lp + lr]
        step_log_probs = F.log_softmax(slice_logits, dim=-1)
        chosen_lp = step_log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
        logprobs_out[i, :lr] = chosen_lp
        if values is not None and values_out is not None:
            values_out[i, :lr] = values[i, lp - 1 : lp - 1 + lr].float()

    return logprobs_out, values_out


def train_ppo_symbolic(
    vh_model: AutoModelForCausalLMWithValueHead,
    tokenizer,
    train_items: list[dict],
    feedback_fn: Callable[[list[dict], list[str], list[list[tuple[int, int]]]], list[TokenFeedbackResult]],
    feedback_mode: str,
    cfg: RLSFPPOParams,
    stop_strings: Optional[list[str]] = None,
) -> list[dict]:
    # 统一执行RL Boolean标量PPO或RLSF词元级稠密向量PPO更新
    if feedback_mode not in ("boolean", "rlsf"):
        raise ValueError(f"feedback_mode必须为boolean或rlsf，当前为: {feedback_mode}")

    trainable_params = [p for p in vh_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.learning_rate, weight_decay=0.01)
    pad_id = tokenizer.pad_token_id
    history: list[dict] = []
    t_start = time.perf_counter()

    n_items = len(train_items)
    if n_items == 0:
        raise RuntimeError("PPO训练集为空")

    cursor = 0
    for step in range(1, cfg.total_ppo_steps + 1):
        step_t0 = time.perf_counter()
        batch_items: list[dict] = []
        for _ in range(cfg.rollout_prompts_per_step):
            batch_items.append(train_items[cursor % n_items])
            cursor += 1

        prompts = [it["prompt"] for it in batch_items]
        raw_responses = generate_batch_responses(
            model=vh_model,
            tokenizer=tokenizer,
            prompts=prompts,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=True,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            num_return_sequences=cfg.num_return_sequences,
            stop_strings=stop_strings,
        )

        expanded_items: list[dict] = []
        for it in batch_items:
            for _ in range(cfg.num_return_sequences):
                expanded_items.append(it)

        resp_id_list: list[list[int]] = []
        offsets_list: list[list[tuple[int, int]]] = []
        prompt_id_list: list[list[int]] = []

        for it, r_text in zip(expanded_items, raw_responses):
            p_ids = tokenizer(it["prompt"], add_special_tokens=True, truncation=True, max_length=512)["input_ids"]
            r_ids, r_offs = tokenize_response_with_offsets(tokenizer, r_text, cfg.max_new_tokens + 2)
            prompt_id_list.append(p_ids)
            resp_id_list.append(r_ids)
            offsets_list.append(r_offs)

        fb_results = feedback_fn(expanded_items, raw_responses, offsets_list)

        bsz = len(expanded_items)
        prompt_lens = [len(x) for x in prompt_id_list]
        resp_lens = [len(x) for x in resp_id_list]
        max_resp_len = max(resp_lens)
        max_full_len = max(pl + rl for pl, rl in zip(prompt_lens, resp_lens))

        full_batch = []
        attn_batch = []
        resp_mask_batch = []
        ext_rewards = torch.zeros((bsz, max_resp_len), dtype=torch.float32, device="cuda:0")

        for i in range(bsz):
            f_ids = prompt_id_list[i] + resp_id_list[i]
            pad_len = max_full_len - len(f_ids)
            full_batch.append(f_ids + [pad_id] * pad_len)
            attn_batch.append([1] * len(f_ids) + [0] * pad_len)

            lr = resp_lens[i]
            resp_mask_batch.append([1.0] * lr + [0.0] * (max_resp_len - lr))
            fb = fb_results[i]
            if len(fb.token_rewards) != lr:
                raise RuntimeError(f"词元奖励长度{len(fb.token_rewards)}与响应词元数{lr}不一致")

            if feedback_mode == "boolean":
                # 原生TRL标量模式仅在响应序列末端单个词元施加标量奖励
                ext_rewards[i, lr - 1] = float(fb.scalar_boolean_reward)
            else:
                # RLSF词元级稠密模式采用折扣尺度不变缩放以消除凑长序列偏差并突出局部错误词元
                tok_t = torch.tensor(fb.token_rewards, dtype=torch.float32, device="cuda:0")
                ext_rewards[i, :lr] = (1.0 - cfg.rlsf_gamma) * tok_t
                ext_rewards[i, lr - 1] += cfg.rlsf_eos_bonus * tok_t[-1]

        full_ids_t = torch.tensor(full_batch, dtype=torch.long, device="cuda:0")
        attn_mask_t = torch.tensor(attn_batch, dtype=torch.long, device="cuda:0")
        resp_mask_t = torch.tensor(resp_mask_batch, dtype=torch.float32, device="cuda:0")

        vh_model.eval()
        with torch.no_grad():
            old_logprobs, old_values = compute_action_logprobs_and_values(
                vh_model, full_ids_t, attn_mask_t, prompt_lens, resp_lens, max_resp_len, use_ref=False
            )
            ref_logprobs, _ = compute_action_logprobs_and_values(
                vh_model, full_ids_t, attn_mask_t, prompt_lens, resp_lens, max_resp_len, use_ref=True
            )

        kl_per_token = (old_logprobs - ref_logprobs) * resp_mask_t
        total_rewards = (ext_rewards - cfg.kl_coef * kl_per_token) * resp_mask_t

        # 沿词元时间步反向递推计算广义优势估计GAE与价值目标Returns
        eff_gamma = cfg.gamma if feedback_mode == "boolean" else cfg.rlsf_gamma
        advantages = torch.zeros_like(total_rewards)
        for i in range(bsz):
            lr = resp_lens[i]
            last_gae = 0.0
            for t in range(lr - 1, -1, -1):
                next_val = old_values[i, t + 1] if (t + 1) < lr else 0.0
                delta = total_rewards[i, t] + eff_gamma * next_val - old_values[i, t]
                last_gae = delta + eff_gamma * cfg.gae_lambda * last_gae
                advantages[i, t] = last_gae

        returns = (advantages + old_values) * resp_mask_t
        valid_adv = advantages[resp_mask_t > 0.5]
        if valid_adv.numel() > 1 and float(valid_adv.std()) > 1e-6:
            advantages = ((advantages - valid_adv.mean()) / (valid_adv.std() + 1e-8)) * resp_mask_t
        else:
            advantages = advantages * resp_mask_t

        vh_model.train()
        total_pg_loss = 0.0
        total_vf_loss = 0.0
        update_cnt = 0

        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(bsz, device="cuda:0").tolist()
            for mb_start in range(0, bsz, cfg.mini_batch_size):
                mb_idx = perm[mb_start : mb_start + cfg.mini_batch_size]
                mb_full = full_ids_t[mb_idx]
                mb_attn = attn_mask_t[mb_idx]
                mb_pl = [prompt_lens[j] for j in mb_idx]
                mb_rl = [resp_lens[j] for j in mb_idx]

                new_lp, new_val = compute_action_logprobs_and_values(
                    vh_model, mb_full, mb_attn, mb_pl, mb_rl, max_resp_len, use_ref=False
                )
                mb_mask = resp_mask_t[mb_idx]
                mb_old_lp = old_logprobs[mb_idx]
                mb_old_val = old_values[mb_idx]
                mb_adv = advantages[mb_idx]
                mb_ret = returns[mb_idx]

                mask_sum = mb_mask.sum().clamp(min=1.0)
                log_ratio = (new_lp - mb_old_lp) * mb_mask
                ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_range, 1.0 + cfg.clip_range)
                pg_loss = (torch.max(pg_loss1, pg_loss2) * mb_mask).sum() / mask_sum

                v_clipped = mb_old_val + torch.clamp(new_val - mb_old_val, -cfg.clip_range, cfg.clip_range)
                vf_loss1 = (new_val - mb_ret) ** 2
                vf_loss2 = (v_clipped - mb_ret) ** 2
                vf_loss = 0.5 * (torch.max(vf_loss1, vf_loss2) * mb_mask).sum() / mask_sum

                loss = pg_loss + cfg.vf_coef * vf_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
                optimizer.step()

                total_pg_loss += float(pg_loss.item())
                total_vf_loss += float(vf_loss.item())
                update_cnt += 1

        vh_model.eval()
        raw_tok_means = [sum(f.token_rewards) / max(1, len(f.token_rewards)) for f in fb_results]
        mean_tok_rew = sum(raw_tok_means) / bsz
        mean_scalar_rew = sum(f.scalar_boolean_reward for f in fb_results) / bsz
        valid_rate = sum(1 for f in fb_results if f.is_valid) / bsz
        correct_rate = sum(1 for f in fb_results if f.is_correct) / bsz
        mean_pass = sum(f.pass_rate for f in fb_results) / bsz
        mean_resp_len = sum(resp_lens) / bsz
        total_b_cross = sum(f.boundary_crossing_tokens for f in fb_results)
        total_resp_toks = sum(resp_lens)
        mem = get_gpu_memory_stats()

        rec = {
            "step": step,
            "mode": feedback_mode,
            "mean_token_reward": round(mean_tok_rew, 4),
            "mean_boolean_reward": round(mean_scalar_rew, 4),
            "valid_rate": round(valid_rate, 4),
            "correct_rate": round(correct_rate, 4),
            "mean_pass_rate": round(mean_pass, 4),
            "mean_kl": round(float((kl_per_token.sum() / resp_mask_t.sum().clamp(min=1.0)).item()), 5),
            "policy_loss": round(total_pg_loss / max(1, update_cnt), 5),
            "value_loss": round(total_vf_loss / max(1, update_cnt), 5),
            "mean_response_tokens": round(mean_resp_len, 2),
            "boundary_crossing_tokens": total_b_cross,
            "boundary_crossing_ratio": round(total_b_cross / max(1, total_resp_toks), 4),
            "gpu_max_allocated_gb": mem["max_allocated_gb"],
            "step_sec": round(time.perf_counter() - step_t0, 2),
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        }
        history.append(rec)
        if step == 1 or step % 5 == 0 or step == cfg.total_ppo_steps:
            print(
                f"[PPO-{feedback_mode}] step={step}/{cfg.total_ppo_steps} "
                f"valid={rec['valid_rate']:.3f} corr={rec['correct_rate']:.3f} "
                f"tok_r={rec['mean_token_reward']:.3f} len={rec['mean_response_tokens']:.1f} "
                f"mem={rec['gpu_max_allocated_gb']}GB t={rec['elapsed_sec']}s",
                flush=True,
            )

    return history
