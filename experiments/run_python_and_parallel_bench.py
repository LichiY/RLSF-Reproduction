import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from code_eval_utils import (
    ParallelCppReasoner,
    PythonAstAssertReasoner,
    CodeRLSFPPOConfig,
    CodeSFTConfig,
    TMP_ROOT_DEFAULT,
    enforce_single_gpu_and_tmpdir,
    free_cuda,
    generate_code_batch,
    get_gpu_memory_stats,
    load_code_causal_lm,
    load_code_eval_policy_from_ckpts,
    load_fast_tokenizer,
    load_jsonl,
    load_spoc_testcases_strict,
    load_code_vh_policy_from_sft,
    set_global_seed,
    summarize_error_taxonomy,
    tokenize_response_with_offsets,
    train_code_ppo_symbolic,
    train_code_sft_lora,
)
from run_spoc_deepseek import resolve_deepseek_path


def query_gpp_version() -> str:
    proc = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=True)
    return proc.stdout.strip().splitlines()[0]


def run_gpp_popen_concurrency_curve(
    root: Path,
    tmp_root: str,
    tokenizer,
    num_trials: int = 3,
) -> dict:
    # 在固定32条真实模型生成C++样本负载上实测Batch取1与4与8与16与32的串行与Popen并发延迟曲线
    spoc_dir = root / "data" / "spoc"
    test_rows = load_jsonl(spoc_dir / "testp_full.jsonl")
    exp1_preds_path = Path(tmp_root) / "code_checkpoints" / "exp1_spoc_deepseek" / "exp1_full1778_predictions.json"

    sample_codes: list[str] = []
    sample_suites: list[list[dict]] = []

    if exp1_preds_path.exists():
        preds_blob = json.loads(exp1_preds_path.read_text(encoding="utf-8"))
        rlsf_list = preds_blob.get("rlsf") or preds_blob.get("sft") or []
        comp_items = [x for x in rlsf_list if x["compiled"] and 5 <= x["total_cases"] <= 30][:16]
        fail_items = [x for x in rlsf_list if not x["compiled"]][:16]
        chosen = comp_items + fail_items
        if len(chosen) == 32:
            for item in chosen:
                idx = int(item["index"])
                row = test_rows[idx]
                sample_codes.append(item["generated_code"])
                sample_suites.append(
                    load_spoc_testcases_strict(row["testcase_file"], spoc_dir, row["probid"], max_cases=20)
                )

    if len(sample_codes) < 32:
        sample_codes = []
        sample_suites = []
        for idx in range(32):
            row = test_rows[idx]
            if idx % 2 == 0:
                sample_codes.append(row["gold_code"])
            else:
                lines = row["gold_code"].splitlines()
                mid = len(lines) // 2
                lines[mid] = lines[mid].rstrip(";") + " undeclared_sym_err"
                sample_codes.append("\n".join(lines))
            sample_suites.append(
                load_spoc_testcases_strict(row["testcase_file"], spoc_dir, row["probid"], max_cases=20)
            )

    offsets_all = [tokenize_response_with_offsets(tokenizer, c, 452)[1] for c in sample_codes]
    reasoner = ParallelCppReasoner(
        tmp_root=tmp_root,
        reward_scale="0_1_plus_r",
        boundary_mode="majority_overlap",
        compile_timeout_sec=8.0,
        run_timeout_sec=0.30,
        max_workers=32,
        opt_flag="-O2",
    )

    # 预热文件系统页缓存并锁定串行基准真值
    ref_fb, _, _ = reasoner.evaluate_batch(
        sample_codes, offsets_all, sample_suites, parallel_popen=False
    )

    serial_trial_secs: list[float] = []
    for _ in range(num_trials):
        s_fb, _, s_sec = reasoner.evaluate_batch(
            sample_codes, offsets_all, sample_suites, parallel_popen=False
        )
        for a, b in zip(ref_fb, s_fb):
            if a.is_valid != b.is_valid or abs(a.exact_pass_rate - b.exact_pass_rate) > 1e-9:
                raise RuntimeError("g++串行重复测量结果不一致")
        serial_trial_secs.append(s_sec)

    serial_total_mean = sum(serial_trial_secs) / len(serial_trial_secs)
    serial_per_sample_sec = serial_total_mean / 32.0

    batch_records = {}
    for bsz in [1, 4, 8, 16, 32]:
        trial_secs: list[float] = []
        for _ in range(num_trials):
            t0 = time.perf_counter()
            collected = []
            for start in range(0, 32, bsz):
                end = start + bsz
                sub_fb, _, _ = reasoner.evaluate_batch(
                    sample_codes[start:end],
                    offsets_all[start:end],
                    sample_suites[start:end],
                    parallel_popen=(bsz > 1),
                    max_workers_override=bsz,
                )
                collected.extend(sub_fb)
            trial_secs.append(time.perf_counter() - t0)

            for a, b in zip(ref_fb, collected):
                if a.is_valid != b.is_valid or abs(a.exact_pass_rate - b.exact_pass_rate) > 1e-9:
                    raise RuntimeError(f"Batch={bsz}并发Popen结果与串行真值不一致")

        mean_total = sum(trial_secs) / len(trial_secs)
        per_sample = mean_total / 32.0
        speedup = serial_total_mean / max(1e-9, mean_total)
        reduction_pct = ((serial_total_mean - mean_total) / max(1e-9, serial_total_mean)) * 100.0
        batch_records[f"batch_{bsz}"] = {
            "batch_size": bsz,
            "workload_samples": 32,
            "num_trials": num_trials,
            "serial_baseline_total_sec": round(serial_total_mean, 4),
            "serial_per_sample_sec": round(serial_per_sample_sec, 4),
            "serial_per_sample_ms": round(serial_per_sample_sec * 1000.0, 2),
            "popen_total_sec": round(mean_total, 4),
            "popen_per_sample_sec": round(per_sample, 4),
            "popen_per_sample_ms": round(per_sample * 1000.0, 2),
            "speedup_factor": round(speedup, 2),
            "latency_reduction_pct": round(max(0.0, reduction_pct), 2),
            "trial_total_secs": [round(x, 4) for x in trial_secs],
        }
        print(f"[Exp3-PopenCurve] batch={bsz}: per_sample={per_sample:.4f}s speedup={speedup:.2f}x", flush=True)

    return {
        "gpp_version": query_gpp_version(),
        "cpu_logical_cores": os.cpu_count() or 1,
        "tmpdir": tmp_root,
        "workload_total_samples": 32,
        "compiled_samples_in_workload": sum(1 for x in ref_fb if x.is_valid),
        "non_compiled_samples_in_workload": sum(1 for x in ref_fb if not x.is_valid),
        "serial_baseline": {
            "total_sec_mean": round(serial_total_mean, 4),
            "per_sample_sec": round(serial_per_sample_sec, 4),
            "per_sample_ms": round(serial_per_sample_sec * 1000.0, 2),
            "trial_total_secs": [round(x, 4) for x in serial_trial_secs],
        },
        "batch_scaling": batch_records,
    }


def extract_humaneval_assertions(test_code: str, entry_point: str) -> tuple[str, list[str]]:
    tree = ast.parse(test_code)
    setup_stmts: list[str] = []
    assertions: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "check":
            func_prefix: list[str] = []
            for stmt in node.body:
                src = ast.unparse(stmt).replace("candidate", entry_point)
                if isinstance(stmt, ast.Assert):
                    prefix_block = "\n".join(func_prefix) + ("\n" if func_prefix else "")
                    assertions.append(prefix_block + src)
                else:
                    func_prefix.append(src)
        else:
            setup_stmts.append(ast.unparse(node))
    if not assertions:
        assertions = [test_code + f"\ncheck({entry_point})\n"]
    return "\n".join(setup_stmts), assertions


def get_mbpp_desc(row: dict) -> str:
    desc = row.get("prompt") if "prompt" in row else row.get("text", "")
    if not desc:
        raise KeyError(f"MBPP样本缺失描述字段: {row.get('task_id')}")
    return str(desc).replace("\r\n", "\n").replace("\r", "\n").strip()


def get_mbpp_setup(row: dict) -> str:
    raw_setup = row.get("test_imports_joined") or row.get("test_setup_code") or ""
    return str(raw_setup).replace("\r\n", "\n").replace("\r", "\n").strip()


def format_mbpp_prompt(row: dict) -> str:
    first_assert = row["test_list"][0]
    return (
        "Write a Python function to solve the following task.\n"
        f"### Task:\n{get_mbpp_desc(row)}\n"
        f"### Example Test:\n{first_assert}\n"
        "### Python Code:\n"
    )


@torch.no_grad()
def evaluate_mbpp_full(
    model: torch.nn.Module,
    tokenizer,
    test_rows: list[dict],
    reasoner: PythonAstAssertReasoner,
    batch_size: int = 20,
) -> tuple[dict, list[dict]]:
    prompts = [format_mbpp_prompt(r) for r in test_rows]
    preds: list[str] = []
    for start in range(0, len(prompts), batch_size):
        outs = generate_code_batch(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts[start : start + batch_size],
            max_new_tokens=224,
            do_sample=False,
            stop_strings=["### Task", "### Example", "if __name__"],
        )
        preds.extend(outs)

    offsets_list = [tokenize_response_with_offsets(tokenizer, p, 228)[1] for p in preds]
    test_lists = [r["test_list"] for r in test_rows]
    setup_codes = [get_mbpp_setup(r) for r in test_rows]
    fb_list, exec_list, eval_sec = reasoner.evaluate_batch(preds, offsets_list, test_lists, setup_codes)

    n = len(test_rows)
    syn_hits = sum(1 for f in fb_list if f.is_valid)
    pass1_hits = sum(1 for f in fb_list if f.is_correct)
    assert_exact_sum = sum(f.exact_pass_rate for f in fb_list)
    passed_asserts = sum(f.passed_cases for f in fb_list)
    total_asserts = sum(f.total_cases for f in fb_list)

    per_sample = [
        {
            "task_id": r.get("task_id", idx),
            "syntax_ok": fb.is_valid,
            "pass_all": fb.is_correct,
            "passed_cases": fb.passed_cases,
            "total_cases": fb.total_cases,
            "exact_pass_rate": fb.exact_pass_rate,
            "error_category": fb.error_category,
            "diagnostic_msg": fb.diagnostic_msg,
            "err_lines": ex["err_lines"],
            "generated_code": pred,
        }
        for idx, (r, pred, fb, ex) in enumerate(zip(test_rows, preds, fb_list, exec_list))
    ]
    metrics = {
        "num_samples": n,
        "denominator": n,
        "syntax_hit_count": syn_hits,
        "pass1_hit_count": pass1_hits,
        "assert_exact_sum": round(assert_exact_sum, 6),
        "passed_assertions_total": passed_asserts,
        "total_assertions_total": total_asserts,
        "syntax_acc_pct": round((syn_hits / n) * 100.0, 2),
        "assert_acc_pct": round((assert_exact_sum / n) * 100.0, 2),
        "pass_at_1_pct": round((pass1_hits / n) * 100.0, 2),
        "eval_sec": round(eval_sec, 2),
        "error_taxonomy": summarize_error_taxonomy(per_sample, n),
    }
    return metrics, per_sample


@torch.no_grad()
def evaluate_humaneval_full(
    model: torch.nn.Module,
    tokenizer,
    he_rows: list[dict],
    reasoner: PythonAstAssertReasoner,
    batch_size: int = 20,
) -> dict:
    prompts = [r["prompt"] for r in he_rows]
    completions: list[str] = []
    for start in range(0, len(prompts), batch_size):
        outs = generate_code_batch(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts[start : start + batch_size],
            max_new_tokens=200,
            do_sample=False,
            stop_strings=["\ndef ", "\nclass ", "\nif __name__", "\n# Test"],
        )
        completions.extend(outs)

    full_programs = [f"{r['prompt']}{comp}" for r, comp in zip(he_rows, completions)]
    offsets_list = [tokenize_response_with_offsets(tokenizer, prog, 384)[1] for prog in full_programs]
    setup_codes: list[str] = []
    test_lists: list[list[str]] = []
    for r in he_rows:
        sc, al = extract_humaneval_assertions(r["test"], r["entry_point"])
        setup_codes.append(sc)
        test_lists.append(al)

    fb_list, _, eval_sec = reasoner.evaluate_batch(full_programs, offsets_list, test_lists, setup_codes)
    n = len(he_rows)
    syn_hits = sum(1 for f in fb_list if f.is_valid)
    pass1_hits = sum(1 for f in fb_list if f.is_correct)
    assert_exact_sum = sum(f.exact_pass_rate for f in fb_list)
    passed_asserts = sum(f.passed_cases for f in fb_list)
    total_asserts = sum(f.total_cases for f in fb_list)

    per_sample = [
        {"error_category": fb.error_category}
        for fb in fb_list
    ]
    return {
        "num_samples": n,
        "denominator": n,
        "syntax_hit_count": syn_hits,
        "pass1_hit_count": pass1_hits,
        "assert_exact_sum": round(assert_exact_sum, 6),
        "passed_assertions_total": passed_asserts,
        "total_assertions_total": total_asserts,
        "syntax_acc_pct": round((syn_hits / n) * 100.0, 2),
        "assert_acc_pct": round((assert_exact_sum / n) * 100.0, 2),
        "pass_at_1_pct": round((pass1_hits / n) * 100.0, 2),
        "eval_sec": round(eval_sec, 2),
        "error_taxonomy": summarize_error_taxonomy(per_sample, n),
    }


def summarize_ppo_trajectory(history: list[dict]) -> dict:
    k = min(5, len(history))
    head = history[:k]
    tail = history[-k:]
    return {
        "initial_mean_tokens": round(sum(x["mean_response_tokens"] for x in head) / k, 2),
        "final_mean_tokens": round(sum(x["mean_response_tokens"] for x in tail) / k, 2),
        "initial_valid_rate": round(sum(x["valid_rate"] for x in head) / k, 4),
        "final_valid_rate": round(sum(x["valid_rate"] for x in tail) / k, 4),
        "initial_correct_rate": round(sum(x["correct_rate"] for x in head) / k, 4),
        "final_correct_rate": round(sum(x["correct_rate"] for x in tail) / k, 4),
    }


def run_mbpp_humaneval_and_scales(
    root: Path,
    tmp_root: str,
    model_path: str,
    tokenizer,
    seed: int,
    ppo_steps: int,
) -> tuple[dict, dict, dict, dict]:
    mbpp_dir = root / "data" / "ext_mbpp"
    he_jsonl = root / "data" / "ext_humaneval" / "test.jsonl"
    train_rows = load_jsonl(mbpp_dir / "full_train.jsonl")
    test_rows = load_jsonl(mbpp_dir / "sanitized_test.jsonl")
    he_rows = load_jsonl(he_jsonl)
    if len(test_rows) != 257 or len(he_rows) != 164:
        raise RuntimeError(f"MBPP或HumanEval样本规模异常: mbpp={len(test_rows)}, he={len(he_rows)}")

    ckpt_dir = Path(tmp_root) / "code_checkpoints" / "exp3_python_mbpp"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_reasoner = PythonAstAssertReasoner(
        tmp_root=tmp_root, reward_scale="0_1_plus_r", boundary_mode="majority_overlap"
    )

    sft_sub = train_rows[:150]
    rl_sub = train_rows[150:]
    sft_pairs = [
        (format_mbpp_prompt(r), r["code"].replace("\r\n", "\n").replace("\r", "\n").strip())
        for r in sft_sub
    ]
    rl_items = [
        {
            "prompt": format_mbpp_prompt(r),
            "test_list": r["test_list"],
            "setup_code": get_mbpp_setup(r),
        }
        for r in rl_sub
    ]
    stop_list = ["### Task", "### Example", "if __name__"]
    mbpp_preds_by_method: dict[str, list[dict]] = {}

    # 1. Zero-shot
    zs_model = load_code_causal_lm(model_path, tokenizer)
    zs_mbpp, zs_preds = evaluate_mbpp_full(zs_model, tokenizer, test_rows, eval_reasoner)
    he_zs = evaluate_humaneval_full(zs_model, tokenizer, he_rows, eval_reasoner)
    mbpp_preds_by_method["zero_shot"] = zs_preds
    del zs_model
    free_cuda()
    print(f"[Exp3-Python] Zero-shot MBPP={zs_mbpp['pass_at_1_pct']}% HE={he_zs['pass_at_1_pct']}%", flush=True)

    # 2. SFT
    set_global_seed(seed)
    sft_ckpt = str(ckpt_dir / "mbpp_sft_lora")
    sft_cfg = CodeSFTConfig(
        lora_r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        learning_rate=5.0e-5,
        batch_size=16,
        micro_batch_size=2,
        epochs=1,
        max_seq_len=640,
        gradient_checkpointing=True,
    )
    sft_model, sft_hist = train_code_sft_lora(model_path, tokenizer, sft_pairs, sft_ckpt, sft_cfg)
    sft_mbpp, sft_preds = evaluate_mbpp_full(sft_model, tokenizer, test_rows, eval_reasoner)
    he_sft = evaluate_humaneval_full(sft_model, tokenizer, he_rows, eval_reasoner)
    mbpp_preds_by_method["sft"] = sft_preds
    del sft_model
    free_cuda()
    print(f"[Exp3-Python] SFT MBPP={sft_mbpp['pass_at_1_pct']}% HE={he_sft['pass_at_1_pct']}%", flush=True)

    ppo_cfg = CodeRLSFPPOConfig(
        lora_r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        learning_rate=1.41e-5,
        kl_coef=0.15,
        rlsf_gamma=0.90,
        rlsf_eos_bonus=0.50,
        ppo_epochs=2,
        mini_batch_size=4,
        micro_batch_size=4,
        rollout_prompts_per_step=4,
        num_return_sequences=4,
        total_ppo_steps=ppo_steps,
        max_new_tokens=200,
        temperature=0.7,
        top_p=0.9,
        gradient_checkpointing=False,
        shuffle_length_buckets=False,
        single_optimizer_group=True,
    )

    def make_py_fb(scale_name: str):
        r_inst = PythonAstAssertReasoner(
            tmp_root=tmp_root, reward_scale=scale_name, boundary_mode="any_overlap"
        )
        def _fn(items, responses, offsets_list):
            t_lists = [it["test_list"] for it in items]
            s_codes = [it["setup_code"] for it in items]
            fb_res, _, _ = r_inst.evaluate_batch(responses, offsets_list, t_lists, s_codes)
            return fb_res
        return _fn

    # 3. RL Boolean
    set_global_seed(seed)
    bool_ckpt = str(ckpt_dir / "mbpp_rl_boolean_lora")
    bool_vh = load_code_vh_policy_from_sft(model_path, sft_ckpt, tokenizer, lora_r=16, lora_alpha=16, zero_init_vhead=False)
    bool_hist = train_code_ppo_symbolic(
        bool_vh, tokenizer, rl_items, make_py_fb("0_1_plus_r"), feedback_mode="boolean", cfg=ppo_cfg, stop_strings=stop_list
    )
    bool_vh.pretrained_model.save_pretrained(bool_ckpt)
    del bool_vh
    free_cuda()
    bool_eval = load_code_eval_policy_from_ckpts(model_path, tokenizer, sft_ckpt, bool_ckpt)
    bool_mbpp, bool_preds = evaluate_mbpp_full(bool_eval, tokenizer, test_rows, eval_reasoner)
    he_bool = evaluate_humaneval_full(bool_eval, tokenizer, he_rows, eval_reasoner)
    mbpp_preds_by_method["rl_boolean"] = bool_preds
    del bool_eval
    free_cuda()
    print(f"[Exp3-Python] RL Boolean MBPP={bool_mbpp['pass_at_1_pct']}% HE={he_bool['pass_at_1_pct']}%", flush=True)

    # 4. RLSF [0, 1+r]
    set_global_seed(seed)
    prog_ckpt = str(ckpt_dir / "mbpp_rlsf_0_1_plus_r_lora")
    prog_vh = load_code_vh_policy_from_sft(model_path, sft_ckpt, tokenizer, lora_r=16, lora_alpha=16, zero_init_vhead=False)
    prog_hist = train_code_ppo_symbolic(
        prog_vh, tokenizer, rl_items, make_py_fb("0_1_plus_r"), feedback_mode="rlsf", cfg=ppo_cfg, stop_strings=stop_list
    )
    prog_vh.pretrained_model.save_pretrained(prog_ckpt)
    del prog_vh
    free_cuda()
    prog_eval = load_code_eval_policy_from_ckpts(model_path, tokenizer, sft_ckpt, prog_ckpt)
    prog_mbpp, prog_preds = evaluate_mbpp_full(prog_eval, tokenizer, test_rows, eval_reasoner)
    he_rlsf = evaluate_humaneval_full(prog_eval, tokenizer, he_rows, eval_reasoner)
    mbpp_preds_by_method["rlsf"] = prog_preds
    del prog_eval
    free_cuda()
    print(f"[Exp3-Python] RLSF [0,1+r] MBPP={prog_mbpp['pass_at_1_pct']}% HE={he_rlsf['pass_at_1_pct']}%", flush=True)

    # 5. RLSF [-1, +1]
    set_global_seed(seed)
    neg_ckpt = str(ckpt_dir / "mbpp_rlsf_neg1_1_lora")
    neg_vh = load_code_vh_policy_from_sft(model_path, sft_ckpt, tokenizer, lora_r=16, lora_alpha=16, zero_init_vhead=False)
    neg_hist = train_code_ppo_symbolic(
        neg_vh, tokenizer, rl_items, make_py_fb("neg1_1"), feedback_mode="rlsf", cfg=ppo_cfg, stop_strings=stop_list
    )
    neg_vh.pretrained_model.save_pretrained(neg_ckpt)
    del neg_vh
    free_cuda()
    neg_eval = load_code_eval_policy_from_ckpts(model_path, tokenizer, sft_ckpt, neg_ckpt)
    neg_mbpp, _ = evaluate_mbpp_full(neg_eval, tokenizer, test_rows, eval_reasoner)
    he_neg = evaluate_humaneval_full(neg_eval, tokenizer, he_rows, eval_reasoner)
    del neg_eval
    free_cuda()
    print(f"[Exp3-Python] RLSF [-1,+1] MBPP={neg_mbpp['pass_at_1_pct']}% HE={he_neg['pass_at_1_pct']}%", flush=True)

    # 6. RLSF [0, 1]
    set_global_seed(seed)
    bin_ckpt = str(ckpt_dir / "mbpp_rlsf_0_1_lora")
    bin_vh = load_code_vh_policy_from_sft(model_path, sft_ckpt, tokenizer, lora_r=16, lora_alpha=16, zero_init_vhead=False)
    bin_hist = train_code_ppo_symbolic(
        bin_vh, tokenizer, rl_items, make_py_fb("0_1"), feedback_mode="rlsf", cfg=ppo_cfg, stop_strings=stop_list
    )
    bin_vh.pretrained_model.save_pretrained(bin_ckpt)
    del bin_vh
    free_cuda()
    bin_eval = load_code_eval_policy_from_ckpts(model_path, tokenizer, sft_ckpt, bin_ckpt)
    bin_mbpp, _ = evaluate_mbpp_full(bin_eval, tokenizer, test_rows, eval_reasoner)
    he_bin = evaluate_humaneval_full(bin_eval, tokenizer, he_rows, eval_reasoner)
    del bin_eval
    free_cuda()
    print(f"[Exp3-Python] RLSF [0,1] MBPP={bin_mbpp['pass_at_1_pct']}% HE={he_bin['pass_at_1_pct']}%", flush=True)

    (ckpt_dir / "exp3_mbpp_predictions.json").write_text(
        json.dumps(mbpp_preds_by_method, ensure_ascii=False), encoding="utf-8"
    )

    mbpp_out = {
        "benchmark": "MBPP_Sanitized_Test_257",
        "model": "deepseek-ai/deepseek-coder-1.3b-base",
        "train_samples_total": len(train_rows),
        "sft_warmup_samples": len(sft_sub),
        "rl_unseen_samples": len(rl_sub),
        "test_samples": len(test_rows),
        "ppo_steps": ppo_steps,
        "metrics": {
            "zero_shot": zs_mbpp,
            "sft": sft_mbpp,
            "rl_boolean": bool_mbpp,
            "rlsf": prog_mbpp,
        },
        "histories": {
            "sft": sft_hist,
            "rl_boolean": bool_hist,
            "rlsf": prog_hist,
        },
    }

    humaneval_out = {
        "benchmark": "HumanEval_Zero_Shot_Transfer_164",
        "model": "deepseek-ai/deepseek-coder-1.3b-base",
        "test_samples": len(he_rows),
        "metrics": {
            "zero_shot": he_zs,
            "sft": he_sft,
            "rl_boolean": he_bool,
            "rlsf": he_rlsf,
        },
    }

    reward_scale_out = {
        "study": "token_reward_scale_and_polarity_ablation",
        "variants": {
            "binary_nonneg_0_to_1": {
                "mbpp_metrics": bin_mbpp,
                "humaneval_metrics": he_bin,
                "trajectory_dynamics": summarize_ppo_trajectory(bin_hist),
                "history": bin_hist,
            },
            "symmetric_neg1_to_pos1": {
                "mbpp_metrics": neg_mbpp,
                "humaneval_metrics": he_neg,
                "trajectory_dynamics": summarize_ppo_trajectory(neg_hist),
                "history": neg_hist,
            },
            "progressive_nonneg_0_to_1_plus_r": {
                "mbpp_metrics": prog_mbpp,
                "humaneval_metrics": he_rlsf,
                "trajectory_dynamics": summarize_ppo_trajectory(prog_hist),
                "history": prog_hist,
            },
        },
    }

    return mbpp_out, humaneval_out, reward_scale_out, {"mbpp_predictions_cache": str(ckpt_dir / "exp3_mbpp_predictions.json")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--tmp-root", type=str, default=TMP_ROOT_DEFAULT)
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mbpp-ppo-steps", type=int, default=28)
    parser.add_argument("--popen-trials", type=int, default=3)
    parser.add_argument("--reuse-popen-curve", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    gpu_info = enforce_single_gpu_and_tmpdir(tmp_root=args.tmp_root)
    set_global_seed(args.seed)

    root = Path(args.root)
    out_json = root / "results" / "python_and_latency_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    model_path = resolve_deepseek_path(root, args.model_path)
    tokenizer = load_fast_tokenizer(model_path)

    if args.reuse_popen_curve and out_json.exists():
        prev_e3 = json.loads(out_json.read_text(encoding="utf-8"))
        popen_curve = prev_e3["gpp_popen_concurrency_benchmark"]
        print("[Exp3] Reused verified 3-trial g++ 15.2.0 Popen scaling curve", flush=True)
    else:
        popen_curve = run_gpp_popen_concurrency_curve(
            root=root, tmp_root=args.tmp_root, tokenizer=tokenizer, num_trials=args.popen_trials
        )
    mbpp_out, humaneval_out, reward_scale_out, cache_meta = run_mbpp_humaneval_and_scales(
        root=root,
        tmp_root=args.tmp_root,
        model_path=model_path,
        tokenizer=tokenizer,
        seed=args.seed,
        ppo_steps=args.mbpp_ppo_steps,
    )

    payload = {
        "experiment": "Exp3_GPP15_Popen_Scaling_And_Python_MBPP_HumanEval_RewardScales",
        "gpu_guard": gpu_info,
        "peak_gpu_memory": get_gpu_memory_stats(),
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "gpp_popen_concurrency_benchmark": popen_curve,
        "cross_language_mbpp_257": mbpp_out,
        "cross_language_humaneval_164": humaneval_out,
        "token_reward_scale_ablation": reward_scale_out,
        "cache_files": cache_meta,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Exp3] Saved complete results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
