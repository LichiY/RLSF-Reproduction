from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Callable, Optional

import numpy as np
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

from symbolic_reasoners import TokenFeedbackResult


@dataclass
class SFTTrainConfig:
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    learning_rate: float = 1.2e-4
    batch_size: int = 8
    micro_batch_size: int = 4
    epochs: int = 3
    max_seq_len: int = 384
    grad_clip: float = 1.0
    use_4bit: bool = False


@dataclass
class PPOTrainConfig:
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    learning_rate: float = 2.0e-5
    kl_coef: float = 0.08
    gamma: float = 0.99
    rlsf_gamma: float = 0.90
    rlsf_eos_bonus: float = 0.60
    rlsf_length_norm: bool = False
    gae_lambda: float = 0.95
    clip_range: float = 0.20
    vf_coef: float = 0.50
    ppo_epochs: int = 2
    mini_batch_size: int = 8
    micro_batch_size: int = 4
    rollout_prompts_per_step: int = 6
    num_return_sequences: int = 4
    total_ppo_steps: int = 45
    max_new_tokens: int = 112
    temperature: float = 0.70
    top_p: float = 0.90
    grad_clip: float = 1.0
    use_4bit: bool = False


def enforce_single_gpu_runtime(tmpdir_path: str = "./tmp") -> dict:
    # 校验当前进程仅绑定单张可见CUDA显卡并将临时目录指向指定沙箱路径
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() or "0"
    if not torch.cuda.is_available():
        raise RuntimeError("当前环境未检测到可用CUDA设备")
    device_count = torch.cuda.device_count()
    if device_count != 1:
        raise RuntimeError(f"可见CUDA设备数量必须等于1，当前数量为: {device_count}")

    tmp_p = Path(tmpdir_path)
    tmp_p.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp_p)
    os.environ["TEMP"] = str(tmp_p)
    os.environ["TMP"] = str(tmp_p)
    tempfile.tempdir = str(tmp_p)

    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.95, 0)
    return {
        "cuda_visible_devices": visible,
        "device_name": props.name,
        "total_memory_gb": round(total_gb, 3),
        "capped_memory_gb": round(total_gb * 0.95, 3),
        "tmpdir": str(tmp_p),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "unknown",
    }


def set_reproducible_seed(seed: int) -> None:
    # 固定随机种子确保跨配置微调与评测严格可复现
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def free_gpu_memory() -> None:
    # 释放不再使用的显存缓存
    gc.collect()
    torch.cuda.empty_cache()


def read_gpu_mem_gb() -> dict:
    return {
        "allocated_gb": round(torch.cuda.memory_allocated(0) / (1024 ** 3), 3),
        "reserved_gb": round(torch.cuda.memory_reserved(0) / (1024 ** 3), 3),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3),
        "max_reserved_gb": round(torch.cuda.max_memory_reserved(0) / (1024 ** 3), 3),
    }


def load_jsonl_records(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"未找到JSONL数据文件: {path}")
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        raise RuntimeError(f"JSONL数据文件为空: {path}")
    return rows


def load_fast_tokenizer(model_path: str):
    # 加载支持字符偏移映射的Fast分词器并补齐填充词元配置
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    if not tok.is_fast:
        raise RuntimeError(f"分词器不支持Fast Offset Mapping: {model_path}")
    if tok.eos_token_id is None:
        tok.eos_token = "</s>"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_causal_lm(
    model_path: str,
    tokenizer,
    use_4bit: bool = False,
    attn_impl: str = "sdpa",
) -> torch.nn.Module:
    # 按需以bfloat16或4bit NF4量化格式在当前可见cuda:0设备上加载基座模型
    kwargs: dict = {
        "device_map": {"": 0},
        "trust_remote_code": True,
        "attn_implementation": attn_impl,
    }
    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["torch_dtype"] = torch.bfloat16
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if model.config.eos_token_id is None and tokenizer.eos_token_id is not None:
        model.config.eos_token_id = tokenizer.eos_token_id
    model.config.use_cache = True
    return model


def build_standard_lora(r: int = 16, alpha: int = 16, dropout: float = 0.05) -> LoraConfig:
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )


def tokenize_with_char_offsets(
    tokenizer,
    response_text: str,
    max_resp_tokens: int,
) -> tuple[list[int], list[tuple[int, int]]]:
    # 将响应文本编码为词元ID与字符起止偏移并追加终止词元EOS
    enc = tokenizer(
        response_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max(1, max_resp_tokens - 1),
    )
    ids = list(enc["input_ids"])
    offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
    ids.append(int(tokenizer.eos_token_id))
    offsets.append((0, 0))
    return ids, offsets


_STOP_CACHE: dict[tuple[int, tuple[str, ...]], StoppingCriteriaList] = {}


@torch.no_grad()
def generate_responses_batched(
    model: torch.nn.Module,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int = 112,
    do_sample: bool = False,
    temperature: float = 0.0,
    top_p: float = 1.0,
    num_return_sequences: int = 1,
    stop_strings: Optional[list[str]] = None,
) -> list[str]:
    # 使用左填充执行批量自回归生成并剥离提示前缀与停止符后缀
    if not prompts:
        return []
    was_training = model.training
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    gen_model = model.pretrained_model if isinstance(model, AutoModelForCausalLMWithValueHead) else model
    prev_cache = getattr(gen_model.config, "use_cache", True)
    gen_model.config.use_cache = True

    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
    input_ids = enc["input_ids"].to("cuda:0")
    attention_mask = enc["attention_mask"].to("cuda:0")
    prompt_len = input_ids.size(1)

    gen_kwargs: dict = {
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
        if cache_key not in _STOP_CACHE:
            _STOP_CACHE[cache_key] = StoppingCriteriaList(
                [StopStringCriteria(tokenizer=tokenizer, stop_strings=stop_strings)]
            )
        gen_kwargs["stopping_criteria"] = _STOP_CACHE[cache_key]

    temp_merged = False
    is_quant = bool(getattr(gen_model, "is_loaded_in_4bit", False) or getattr(gen_model, "is_loaded_in_8bit", False))
    if not is_quant and hasattr(gen_model, "merge_adapter") and hasattr(gen_model, "unmerge_adapter"):
        gen_model.merge_adapter()
        temp_merged = True
    try:
        out_ids = gen_model.generate(**gen_kwargs)
    finally:
        if temp_merged:
            gen_model.unmerge_adapter()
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

    gen_model.config.use_cache = prev_cache
    tokenizer.padding_side = orig_side
    if was_training:
        model.train()
    return decoded


def train_sft_lora_memopt(
    base_model_path: str,
    tokenizer,
    train_pairs: list[tuple[str, str]],
    save_adapter_dir: str,
    cfg: SFTTrainConfig,
) -> tuple[torch.nn.Module, list[dict]]:
    # 使用梯度检查点与微批次梯度累加在24GB显存内高效完成SFT微调
    base_model = load_causal_lm(base_model_path, tokenizer, use_4bit=cfg.use_4bit, attn_impl="sdpa")
    base_model.config.use_cache = False
    if cfg.use_4bit:
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_model.enable_input_require_grads()

    lora_cfg = build_standard_lora(cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout)
    model = get_peft_model(base_model, lora_cfg)
    model.train()

    encoded_samples: list[tuple[list[int], list[int]]] = []
    eos_id = int(tokenizer.eos_token_id)
    half_cap = max(64, (cfg.max_seq_len * 3) // 5)
    resp_cap = max(64, cfg.max_seq_len - half_cap)
    for prompt_text, target_text in train_pairs:
        p_ids = tokenizer(prompt_text, add_special_tokens=True, truncation=True, max_length=half_cap)["input_ids"]
        r_ids = tokenizer(target_text, add_special_tokens=False, truncation=True, max_length=resp_cap - 1)["input_ids"]
        if not r_ids or r_ids[-1] != eos_id:
            r_ids = list(r_ids) + [eos_id]
        full_ids = (list(p_ids) + list(r_ids))[: cfg.max_seq_len]
        labels = ([-100] * len(p_ids) + list(r_ids))[: cfg.max_seq_len]
        if any(lb != -100 for lb in labels):
            encoded_samples.append((full_ids, labels))

    if not encoded_samples:
        raise RuntimeError("SFT编码后无有效样本")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.learning_rate, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(encoded_samples) / cfg.batch_size) * cfg.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=cfg.learning_rate * 0.1
    )

    pad_id = int(tokenizer.pad_token_id)
    history: list[dict] = []
    step_idx = 0
    t_start = time.perf_counter()

    for epoch in range(cfg.epochs):
        perm = torch.randperm(len(encoded_samples)).tolist()
        for start in range(0, len(perm), cfg.batch_size):
            batch_indices = perm[start : start + cfg.batch_size]
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            n_in_batch = len(batch_indices)

            for mb_s in range(0, n_in_batch, cfg.micro_batch_size):
                sub_idx = batch_indices[mb_s : mb_s + cfg.micro_batch_size]
                max_len = max(len(encoded_samples[i][0]) for i in sub_idx)
                inp_b = []
                msk_b = []
                lbl_b = []
                for i in sub_idx:
                    ids, lbs = encoded_samples[i]
                    pad_len = max_len - len(ids)
                    inp_b.append(ids + [pad_id] * pad_len)
                    msk_b.append([1] * len(ids) + [0] * pad_len)
                    lbl_b.append(lbs + [-100] * pad_len)

                inp_t = torch.tensor(inp_b, dtype=torch.long, device="cuda:0")
                msk_t = torch.tensor(msk_b, dtype=torch.long, device="cuda:0")
                lbl_t = torch.tensor(lbl_b, dtype=torch.long, device="cuda:0")

                weight = len(sub_idx) / max(1, n_in_batch)
                out = model(input_ids=inp_t, attention_mask=msk_t, labels=lbl_t, use_cache=False)
                scaled_loss = out.loss * weight
                scaled_loss.backward()
                accum_loss += float(scaled_loss.item())

            torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            step_idx += 1
            history.append(
                {
                    "step": step_idx,
                    "epoch": epoch + 1,
                    "loss": round(accum_loss, 5),
                    "elapsed_sec": round(time.perf_counter() - t_start, 2),
                }
            )

    Path(save_adapter_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_adapter_dir)
    model.config.use_cache = True
    model.eval()
    return model, history


def load_merged_bf16_for_fast_eval(
    base_model_path: str,
    tokenizer,
    sft_adapter_dir: str = "",
    rl_adapter_dir: str = "",
    rl_was_4bit_continued: bool = False,
    prefer_4bit_when_low_vram: bool = False,
) -> torch.nn.Module:
    # 将适配器合并入bfloat16基座模型加速解码并在空闲显存不足17.5GB时自动回退4bit防溢出
    free_bytes, _ = torch.cuda.mem_get_info(0)
    free_gb = free_bytes / (1024 ** 3)
    if (rl_was_4bit_continued or prefer_4bit_when_low_vram) and free_gb < 17.5:
        return load_sft_model_for_eval(
            base_model_path=base_model_path,
            sft_adapter_dir=sft_adapter_dir,
            tokenizer=tokenizer,
            use_4bit=True,
            rl_adapter_dir=rl_adapter_dir,
            attn_impl="sdpa",
        )

    model = load_causal_lm(base_model_path, tokenizer, use_4bit=False, attn_impl="sdpa")
    if rl_adapter_dir and rl_was_4bit_continued:
        peft_m = PeftModel.from_pretrained(model, rl_adapter_dir)
        model = peft_m.merge_and_unload()
        if hasattr(model, "peft_config"):
            delattr(model, "peft_config")
    else:
        if sft_adapter_dir:
            sft_m = PeftModel.from_pretrained(model, sft_adapter_dir)
            model = sft_m.merge_and_unload()
            if hasattr(model, "peft_config"):
                delattr(model, "peft_config")
        if rl_adapter_dir:
            rl_m = PeftModel.from_pretrained(model, rl_adapter_dir)
            model = rl_m.merge_and_unload()
            if hasattr(model, "peft_config"):
                delattr(model, "peft_config")
    model.config.use_cache = True
    model.eval()
    return model


def load_sft_model_for_eval(
    base_model_path: str,
    sft_adapter_dir: str,
    tokenizer,
    use_4bit: bool = False,
    rl_adapter_dir: str = "",
    attn_impl: str = "sdpa",
) -> torch.nn.Module:
    # 还原单级SFT适配器或两级SFT加RL适配器模型用于确定性评测或注意力提取
    base = load_causal_lm(base_model_path, tokenizer, use_4bit=use_4bit, attn_impl=attn_impl)
    if not rl_adapter_dir:
        sft_m = PeftModel.from_pretrained(base, sft_adapter_dir)
        sft_m.eval()
        return sft_m

    if use_4bit:
        # 4bit量化模式下RL直接在SFT适配器之上微调得到单层最终适配器
        rl_m = PeftModel.from_pretrained(base, rl_adapter_dir)
        rl_m.eval()
        return rl_m

    sft_peft = PeftModel.from_pretrained(base, sft_adapter_dir)
    merged = sft_peft.merge_and_unload()
    if hasattr(merged, "peft_config"):
        delattr(merged, "peft_config")
    rl_m = PeftModel.from_pretrained(merged, rl_adapter_dir)
    rl_m.eval()
    return rl_m


def load_policy_with_value_head_and_ref(
    base_model_path: str,
    sft_adapter_dir: str,
    tokenizer,
    cfg: PPOTrainConfig,
) -> tuple[AutoModelForCausalLMWithValueHead, Optional[dict[str, torch.Tensor]]]:
    # 构建带价值头的PPO策略模型与冻结SFT参考策略快照
    base = load_causal_lm(base_model_path, tokenizer, use_4bit=cfg.use_4bit, attn_impl="sdpa")
    base.config.use_cache = False
    if cfg.use_4bit:
        base = prepare_model_for_kbit_training(
            base,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        peft_policy = PeftModel.from_pretrained(base, sft_adapter_dir, is_trainable=True)
        ref_lora_snapshot = {
            name: param.detach().cpu().clone()
            for name, param in peft_policy.named_parameters()
            if "lora_" in name
        }
    else:
        sft_peft = PeftModel.from_pretrained(base, sft_adapter_dir)
        merged = sft_peft.merge_and_unload()
        if hasattr(merged, "peft_config"):
            delattr(merged, "peft_config")
        merged.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        merged.enable_input_require_grads()
        rl_lora = build_standard_lora(cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout)
        peft_policy = get_peft_model(merged, rl_lora)
        ref_lora_snapshot = None

    vh_model = AutoModelForCausalLMWithValueHead.from_pretrained(peft_policy)
    vh_model.v_head.to(dtype=torch.float32, device="cuda:0")
    return vh_model, ref_lora_snapshot


def _forward_chunk_logprobs_values(
    vh_model: AutoModelForCausalLMWithValueHead,
    full_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: list[int],
    resp_lens: list[int],
    max_resp_len: int,
    use_ref_disable_adapter: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    # 在微批次切片上提取目标响应词元对数概率与价值头输出并立即释放词表维度张量
    if use_ref_disable_adapter:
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
    lp_out = torch.zeros((bsz, max_resp_len), dtype=torch.float32, device=full_ids.device)
    val_out = (
        torch.zeros((bsz, max_resp_len), dtype=torch.float32, device=full_ids.device)
        if values is not None
        else None
    )

    for i in range(bsz):
        lp = prompt_lens[i]
        lr = resp_lens[i]
        slice_logits = logits[i, lp - 1 : lp - 1 + lr, :].float()
        target_ids = full_ids[i, lp : lp + lr]
        step_lp = F.log_softmax(slice_logits, dim=-1)
        chosen_lp = step_lp.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
        lp_out[i, :lr] = chosen_lp
        if values is not None and val_out is not None:
            val_out[i, :lr] = values[i, lp - 1 : lp - 1 + lr].float()

    return lp_out, val_out


@torch.no_grad()
def compute_batched_logprobs_and_values_no_grad(
    vh_model: AutoModelForCausalLMWithValueHead,
    full_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: list[int],
    resp_lens: list[int],
    max_resp_len: int,
    micro_batch_size: int = 4,
    use_ref: bool = False,
    ref_lora_snapshot: Optional[dict[str, torch.Tensor]] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    # 分块无梯度计算旧策略或SFT参考策略的词元对数概率以控制显存峰值
    bsz = full_ids.size(0)
    all_lp = torch.zeros((bsz, max_resp_len), dtype=torch.float32, device=full_ids.device)
    all_val = None if use_ref else torch.zeros((bsz, max_resp_len), dtype=torch.float32, device=full_ids.device)

    saved_current: dict[str, torch.Tensor] = {}
    swapped_4bit_ref = use_ref and (ref_lora_snapshot is not None)
    if swapped_4bit_ref and ref_lora_snapshot is not None:
        for name, param in vh_model.pretrained_model.named_parameters():
            if name in ref_lora_snapshot:
                saved_current[name] = param.data.detach().clone()
                param.data.copy_(ref_lora_snapshot[name].to(device=param.device, dtype=param.dtype))

    use_disable = use_ref and (ref_lora_snapshot is None)
    for s in range(0, bsz, micro_batch_size):
        e = min(bsz, s + micro_batch_size)
        c_lp, c_val = _forward_chunk_logprobs_values(
            vh_model=vh_model,
            full_ids=full_ids[s:e],
            attention_mask=attention_mask[s:e],
            prompt_lens=prompt_lens[s:e],
            resp_lens=resp_lens[s:e],
            max_resp_len=max_resp_len,
            use_ref_disable_adapter=use_disable,
        )
        all_lp[s:e] = c_lp
        if not use_ref and all_val is not None and c_val is not None:
            all_val[s:e] = c_val

    if swapped_4bit_ref:
        for name, param in vh_model.pretrained_model.named_parameters():
            if name in saved_current:
                param.data.copy_(saved_current[name])

    return all_lp, all_val


def build_ppo_external_rewards(
    fb: TokenFeedbackResult,
    resp_len: int,
    feedback_mode: str,
    cfg: PPOTrainConfig,
) -> torch.Tensor:
    # 将符号推理器返回的标量或词元向量转换为PPO外部时间步奖励张量
    out = torch.zeros((resp_len,), dtype=torch.float32, device="cuda:0")
    if len(fb.token_rewards) != resp_len:
        raise RuntimeError(f"词元奖励长度{len(fb.token_rewards)}与响应长度{resp_len}不一致")

    if feedback_mode == "boolean":
        out[resp_len - 1] = float(fb.scalar_boolean_reward)
        return out

    tok_t = torch.tensor(fb.token_rewards, dtype=torch.float32, device="cuda:0")
    if cfg.rlsf_length_norm:
        # 化学SMILES任务采用长度无关的正确词元总和归一化加局部错误词元直接负惩罚
        pos_mask = (tok_t > 0.0).float()
        neg_mask = 1.0 - pos_mask
        pos_unit = 1.0 / max(8.0, float(resp_len))
        out = pos_mask * (tok_t * pos_unit) + neg_mask * (-0.35)
        eos_ok = float(fb.token_rewards[-1]) > 0.0
        out[resp_len - 1] += cfg.rlsf_eos_bonus if eos_ok else (-0.30)
    else:
        out = (1.0 - cfg.rlsf_gamma) * tok_t
        out[resp_len - 1] += cfg.rlsf_eos_bonus * tok_t[-1]
    return out


def train_ppo_symbolic_memopt(
    vh_model: AutoModelForCausalLMWithValueHead,
    ref_lora_snapshot: Optional[dict[str, torch.Tensor]],
    tokenizer,
    train_items: list[dict],
    feedback_fn: Callable[[list[dict], list[str], list[list[tuple[int, int]]]], list[TokenFeedbackResult]],
    feedback_mode: str,
    cfg: PPOTrainConfig,
    stop_strings: Optional[list[str]] = None,
    log_tag: str = "",
) -> list[dict]:
    # 在24GB显存约束下执行RL Boolean标量PPO或RLSF词元级稠密向量PPO训练
    if feedback_mode not in ("boolean", "rlsf"):
        raise ValueError(f"不支持的feedback_mode: {feedback_mode}")
    if not train_items:
        raise RuntimeError("PPO训练集为空")

    trainable_params = [p for p in vh_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.learning_rate, weight_decay=0.01)
    pad_id = int(tokenizer.pad_token_id)
    history: list[dict] = []
    t_start = time.perf_counter()
    n_items = len(train_items)
    cursor = 0
    tag_prefix = f"{log_tag}-" if log_tag else ""

    for step in range(1, cfg.total_ppo_steps + 1):
        step_t0 = time.perf_counter()
        batch_items: list[dict] = []
        for _ in range(cfg.rollout_prompts_per_step):
            batch_items.append(train_items[cursor % n_items])
            cursor += 1

        prompts = [it["prompt"] for it in batch_items]
        raw_responses = generate_responses_batched(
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

        prompt_id_list: list[list[int]] = []
        resp_id_list: list[list[int]] = []
        offsets_list: list[list[tuple[int, int]]] = []
        for it, r_text in zip(expanded_items, raw_responses):
            p_ids = tokenizer(it["prompt"], add_special_tokens=True, truncation=True, max_length=512)["input_ids"]
            r_ids, r_offs = tokenize_with_char_offsets(tokenizer, r_text, cfg.max_new_tokens + 2)
            prompt_id_list.append(list(p_ids))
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
            ext_rewards[i, :lr] = build_ppo_external_rewards(fb_results[i], lr, feedback_mode, cfg)

        full_ids_t = torch.tensor(full_batch, dtype=torch.long, device="cuda:0")
        attn_mask_t = torch.tensor(attn_batch, dtype=torch.long, device="cuda:0")
        resp_mask_t = torch.tensor(resp_mask_batch, dtype=torch.float32, device="cuda:0")

        vh_model.eval()
        old_logprobs, old_values = compute_batched_logprobs_and_values_no_grad(
            vh_model=vh_model,
            full_ids=full_ids_t,
            attention_mask=attn_mask_t,
            prompt_lens=prompt_lens,
            resp_lens=resp_lens,
            max_resp_len=max_resp_len,
            micro_batch_size=cfg.micro_batch_size,
            use_ref=False,
        )
        if old_values is None:
            raise RuntimeError("策略价值头未返回有效old_values")

        ref_logprobs, _ = compute_batched_logprobs_and_values_no_grad(
            vh_model=vh_model,
            full_ids=full_ids_t,
            attention_mask=attn_mask_t,
            prompt_lens=prompt_lens,
            resp_lens=resp_lens,
            max_resp_len=max_resp_len,
            micro_batch_size=cfg.micro_batch_size,
            use_ref=True,
            ref_lora_snapshot=ref_lora_snapshot,
        )

        kl_per_token = (old_logprobs - ref_logprobs) * resp_mask_t
        total_rewards = (ext_rewards - cfg.kl_coef * kl_per_token) * resp_mask_t

        eff_gamma = cfg.gamma if feedback_mode == "boolean" else cfg.rlsf_gamma
        advantages = torch.zeros_like(total_rewards)
        for i in range(bsz):
            lr = resp_lens[i]
            last_gae = 0.0
            for t in range(lr - 1, -1, -1):
                next_val = float(old_values[i, t + 1].item()) if (t + 1) < lr else 0.0
                cur_val = float(old_values[i, t].item())
                rew_t = float(total_rewards[i, t].item())
                delta = rew_t + eff_gamma * next_val - cur_val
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
                optimizer.zero_grad(set_to_none=True)
                mb_total_tokens = resp_mask_t[mb_idx].sum().clamp(min=1.0)

                mb_pg_val = 0.0
                mb_vf_val = 0.0
                for sub_s in range(0, len(mb_idx), cfg.micro_batch_size):
                    c_idx = mb_idx[sub_s : sub_s + cfg.micro_batch_size]
                    c_pl = [prompt_lens[j] for j in c_idx]
                    c_rl = [resp_lens[j] for j in c_idx]
                    new_lp, new_val = _forward_chunk_logprobs_values(
                        vh_model=vh_model,
                        full_ids=full_ids_t[c_idx],
                        attention_mask=attn_mask_t[c_idx],
                        prompt_lens=c_pl,
                        resp_lens=c_rl,
                        max_resp_len=max_resp_len,
                        use_ref_disable_adapter=False,
                    )
                    if new_val is None:
                        raise RuntimeError("训练步未返回new_val")

                    c_mask = resp_mask_t[c_idx]
                    c_old_lp = old_logprobs[c_idx]
                    c_old_val = old_values[c_idx]
                    c_adv = advantages[c_idx]
                    c_ret = returns[c_idx]

                    log_ratio = (new_lp - c_old_lp) * c_mask
                    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))

                    pg_loss1 = -c_adv * ratio
                    pg_loss2 = -c_adv * torch.clamp(ratio, 1.0 - cfg.clip_range, 1.0 + cfg.clip_range)
                    pg_loss = (torch.max(pg_loss1, pg_loss2) * c_mask).sum() / mb_total_tokens

                    v_clipped = c_old_val + torch.clamp(new_val - c_old_val, -cfg.clip_range, cfg.clip_range)
                    vf_loss1 = (new_val - c_ret) ** 2
                    vf_loss2 = (v_clipped - c_ret) ** 2
                    vf_loss = 0.5 * (torch.max(vf_loss1, vf_loss2) * c_mask).sum() / mb_total_tokens

                    loss = pg_loss + cfg.vf_coef * vf_loss
                    loss.backward()
                    mb_pg_val += float(pg_loss.item())
                    mb_vf_val += float(vf_loss.item())

                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
                optimizer.step()
                total_pg_loss += mb_pg_val
                total_vf_loss += mb_vf_val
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
        mem = read_gpu_mem_gb()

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
                f"[{tag_prefix}PPO-{feedback_mode}] step={step}/{cfg.total_ppo_steps} "
                f"valid={rec['valid_rate']:.3f} corr={rec['correct_rate']:.3f} "
                f"tok_r={rec['mean_token_reward']:.3f} len={rec['mean_response_tokens']:.1f} "
                f"kl={rec['mean_kl']:.4f} mem={rec['gpu_max_allocated_gb']}GB t={rec['elapsed_sec']}s",
                flush=True,
            )

    return history


@torch.no_grad()
def extract_token_credit_and_attention_trace(
    base_model_path: str,
    sft_adapter_dir: str,
    rl_adapter_dir: str,
    v_head_weights_path: Optional[str],
    tokenizer,
    prompt_text: str,
    response_text: str,
    fb_result: TokenFeedbackResult,
    ppo_cfg: PPOTrainConfig,
    use_4bit: bool = False,
) -> dict:
    # 以eager注意力模式前向运行真实微调模型并提取词元级符号奖励R_t与优势值A_t及末层注意力权重
    policy_peft = load_sft_model_for_eval(
        base_model_path=base_model_path,
        sft_adapter_dir=sft_adapter_dir,
        tokenizer=tokenizer,
        use_4bit=use_4bit,
        rl_adapter_dir=rl_adapter_dir,
        attn_impl="eager",
    )
    ref_peft = load_sft_model_for_eval(
        base_model_path=base_model_path,
        sft_adapter_dir=sft_adapter_dir,
        tokenizer=tokenizer,
        use_4bit=use_4bit,
        rl_adapter_dir="",
        attn_impl="eager",
    )

    p_ids = list(tokenizer(prompt_text, add_special_tokens=True, truncation=True, max_length=512)["input_ids"])
    r_ids, r_offs = tokenize_with_char_offsets(tokenizer, response_text, ppo_cfg.max_new_tokens + 4)
    if len(fb_result.token_rewards) != len(r_ids):
        raise RuntimeError(f"轨迹提取词元奖励长度{len(fb_result.token_rewards)}与{len(r_ids)}不一致")

    full_ids_t = torch.tensor([p_ids + r_ids], dtype=torch.long, device="cuda:0")
    attn_mask_t = torch.ones_like(full_ids_t)
    lp = len(p_ids)
    lr = len(r_ids)

    pol_out = policy_peft(
        input_ids=full_ids_t,
        attention_mask=attn_mask_t,
        output_attentions=True,
        output_hidden_states=True,
        use_cache=False,
    )
    ref_out = ref_peft(
        input_ids=full_ids_t,
        attention_mask=attn_mask_t,
        output_attentions=False,
        output_hidden_states=False,
        use_cache=False,
    )

    if pol_out.attentions is None or len(pol_out.attentions) == 0:
        raise RuntimeError("eager注意力模式下未获取到末层自注意力矩阵")

    last_attn = pol_out.attentions[-1][0].float().mean(dim=0)
    resp_to_resp_attn = last_attn[lp : lp + lr, lp : lp + lr]
    row_sums = resp_to_resp_attn.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    resp_to_resp_norm = (resp_to_resp_attn / row_sums).cpu().tolist()
    eos_incoming = resp_to_resp_norm[-1]
    mean_incoming = (resp_to_resp_attn / row_sums).mean(dim=0).cpu().tolist()

    pol_slice = pol_out.logits[0, lp - 1 : lp - 1 + lr, :].float()
    ref_slice = ref_out.logits[0, lp - 1 : lp - 1 + lr, :].float()
    target_t = full_ids_t[0, lp : lp + lr]
    pol_lp = F.log_softmax(pol_slice, dim=-1).gather(-1, target_t.unsqueeze(-1)).squeeze(-1)
    ref_lp = F.log_softmax(ref_slice, dim=-1).gather(-1, target_t.unsqueeze(-1)).squeeze(-1)
    kl_vec = pol_lp - ref_lp

    hidden_last = pol_out.hidden_states[-1][0, lp - 1 : lp - 1 + lr, :].float()
    values_vec = torch.zeros((lr,), dtype=torch.float32, device="cuda:0")
    if v_head_weights_path and Path(v_head_weights_path).exists():
        vh_state = torch.load(v_head_weights_path, map_location="cuda:0", weights_only=True)
        w = vh_state["summary.weight"].float()
        b = vh_state["summary.bias"].float()
        values_vec = F.linear(hidden_last, w, b).squeeze(-1)

    ext_rlsf = build_ppo_external_rewards(fb_result, lr, "rlsf", ppo_cfg)
    ext_bool = build_ppo_external_rewards(fb_result, lr, "boolean", ppo_cfg)
    tot_rlsf = ext_rlsf - ppo_cfg.kl_coef * kl_vec
    tot_bool = ext_bool - ppo_cfg.kl_coef * kl_vec

    def _compute_gae(tot_r: torch.Tensor, gamma_val: float) -> list[float]:
        adv = torch.zeros((lr,), dtype=torch.float32, device="cuda:0")
        last_g = 0.0
        for t in range(lr - 1, -1, -1):
            nxt_v = float(values_vec[t + 1].item()) if (t + 1) < lr else 0.0
            cur_v = float(values_vec[t].item())
            delta = float(tot_r[t].item()) + gamma_val * nxt_v - cur_v
            last_g = delta + gamma_val * ppo_cfg.gae_lambda * last_g
            adv[t] = last_g
        if lr > 1 and float(adv.std()) > 1e-6:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return [round(float(x), 4) for x in adv.cpu().tolist()]

    adv_rlsf = _compute_gae(tot_rlsf, ppo_cfg.rlsf_gamma)
    adv_bool = _compute_gae(tot_bool, ppo_cfg.gamma)

    tokens_detail: list[dict] = []
    for idx, (tid, (cs, ce)) in enumerate(zip(r_ids, r_offs)):
        is_eos = (idx == lr - 1) and (ce <= cs)
        tok_display = "<EOS>" if is_eos else tokenizer.decode([tid], skip_special_tokens=False)
        tokens_detail.append(
            {
                "token_idx": idx,
                "token_id": int(tid),
                "token_str": tok_display,
                "char_span": [cs, ce],
                "raw_symbolic_reward_Rt": round(float(fb_result.token_rewards[idx]), 4),
                "rlsf_step_reward": round(float(tot_rlsf[idx].item()), 4),
                "boolean_step_reward": round(float(tot_bool[idx].item()), 4),
                "value_Vt": round(float(values_vec[idx].item()), 4),
                "rlsf_gae_advantage_At": adv_rlsf[idx],
                "boolean_gae_advantage_At": adv_bool[idx],
                "kl_divergence": round(float(kl_vec[idx].item()), 5),
                "eos_incoming_attention": round(float(eos_incoming[idx]), 5),
                "mean_incoming_attention": round(float(mean_incoming[idx]), 5),
            }
        )

    del policy_peft
    del ref_peft
    free_gpu_memory()

    return {
        "prompt": prompt_text,
        "response": response_text,
        "num_response_tokens": lr,
        "certificate_summary": fb_result.certificate_summary,
        "error_spans": [[s, e] for s, e in fb_result.error_spans],
        "is_valid": fb_result.is_valid,
        "is_correct": fb_result.is_correct,
        "tokens": tokens_detail,
        "resp_to_resp_attention_matrix": [
            [round(float(v), 5) for v in row] for row in resp_to_resp_norm
        ],
    }
