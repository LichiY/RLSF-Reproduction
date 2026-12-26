import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

from code_eval_utils import (
    ParallelCppReasoner,
    CodeRLSFPPOConfig,
    CodeSFTConfig,
    TMP_ROOT_DEFAULT,
    build_spoc_disjoint_splits,
    enforce_single_gpu_and_tmpdir,
    evaluate_spoc_full_testp,
    free_cuda,
    get_gpu_memory_stats,
    load_code_causal_lm,
    load_code_eval_policy_from_ckpts,
    load_fast_tokenizer,
    load_spoc_testcases_strict,
    load_code_vh_policy_from_sft,
    set_global_seed,
    train_code_ppo_symbolic,
    train_code_sft_lora,
)

CANDIDATE_SECOND_MODELS = [
    "google/codegemma-2b",
    "stabilityai/stable-code-instruct-3b",
    "stabilityai/stable-code-3b",
    "Qwen/Qwen2.5-Coder-3B",
    "Qwen/Qwen2.5-Coder-3B-Instruct",
    "Qwen/Qwen2.5-Coder-1.5B",
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
]


def discover_second_code_model(root: Path, explicit_id: str, explicit_path: str) -> tuple[str, str]:
    if explicit_path:
        if not Path(explicit_path).exists():
            raise FileNotFoundError(f"指定的第二代码模型路径不存在: {explicit_path}")
        model_id = explicit_id if explicit_id else Path(explicit_path).name
        return model_id, explicit_path

    candidates_found: dict[str, str] = {}
    audit_path = root / "results" / "environment_and_datasets.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        models = audit.get("models", {})
        if isinstance(models, dict):
            for k, v in models.items():
                p = v.get("path") or v.get("snapshot_path") if isinstance(v, dict) else v
                if p and Path(str(p)).exists():
                    candidates_found[str(k)] = str(p)

    manifest_path = root / "experiments" / "model_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for k, v in manifest.items():
            p = v.get("snapshot_path") if isinstance(v, dict) else v
            if p and Path(str(p)).exists() and k not in candidates_found:
                candidates_found[str(k)] = str(p)

    models_dir = root / "models"
    if models_dir.exists():
        for cfg_file in models_dir.rglob("config.json"):
            m_dir = cfg_file.parent
            candidates_found[m_dir.name] = str(m_dir)

    for pref in CANDIDATE_SECOND_MODELS:
        for k, p in candidates_found.items():
            if pref.lower() in k.lower() or Path(pref).name.lower() in k.lower():
                return k, p

    for k, p in candidates_found.items():
        low = k.lower()
        if "deepseek-coder-1.3b-base" in low:
            continue
        if any(tag in low for tag in ("codegemma", "stable-code", "qwen2.5-coder", "starcoder", "codellama")):
            return k, p

    raise FileNotFoundError(f"未在环境配置或models目录中发现第二个开源代码基座模型，当前可见: {list(candidates_found.keys())}")


def get_paper_reference_if_applicable(model_id: str) -> dict:
    low = model_id.lower()
    if "codegemma" in low or "code-gemma" in low:
        return {
            "paper_model": "code-gemma-2b",
            "zero_shot": {"comp_acc_pct": 0.0, "fcorr_acc_pct": 0.0, "pass_at_1_pct": 0.0},
            "sft": {"comp_acc_pct": 11.31, "fcorr_acc_pct": 9.87, "pass_at_1_pct": 9.00},
            "rl_boolean_compiler": {"comp_acc_pct": 54.89, "fcorr_acc_pct": 24.71, "pass_at_1_pct": 12.77},
            "rlsf": {"comp_acc_pct": 63.95, "fcorr_acc_pct": 41.30, "pass_at_1_pct": 28.80},
        }
    if "stable-code" in low:
        return {
            "paper_model": "stable-code-instruct-3b",
            "zero_shot": {"comp_acc_pct": 0.0, "fcorr_acc_pct": 0.0, "pass_at_1_pct": 0.0},
            "sft": {"comp_acc_pct": 12.04, "fcorr_acc_pct": 10.78, "pass_at_1_pct": 9.96},
            "rl_boolean_compiler": {"comp_acc_pct": 48.43, "fcorr_acc_pct": 10.91, "pass_at_1_pct": 9.22},
            "rlsf": {"comp_acc_pct": 54.27, "fcorr_acc_pct": 18.44, "pass_at_1_pct": 16.09},
        }
    return {"note": "new_cross_backbone_extension_beyond_paper_table1"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--tmp-root", type=str, default=TMP_ROOT_DEFAULT)
    parser.add_argument("--model-id", type=str, default="")
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sft-probs", type=int, default=240)
    parser.add_argument("--rl-samples", type=int, default=1600)
    parser.add_argument("--ppo-steps", type=int, default=48)
    parser.add_argument("--eval-batch-size", type=int, default=40)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    t_all = time.perf_counter()
    gpu_info = enforce_single_gpu_and_tmpdir(tmp_root=args.tmp_root)
    set_global_seed(args.seed)

    root = Path(args.root)
    spoc_dir = root / "data" / "spoc"
    out_json = root / "results" / "spoc_codegemma_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    model_id, model_path = discover_second_code_model(root, args.model_id, args.model_path)
    safe_tag = model_id.replace("/", "__")
    ckpt_dir = Path(args.tmp_root) / "code_checkpoints" / f"exp2_spoc_{safe_tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stage_cache_path = ckpt_dir / "exp2_stage_progress.json"
    preds_cache_path = ckpt_dir / "exp2_full1778_predictions.json"

    stage_data = json.loads(stage_cache_path.read_text(encoding="utf-8")) if stage_cache_path.exists() else {}
    preds_data = json.loads(preds_cache_path.read_text(encoding="utf-8")) if preds_cache_path.exists() else {}

    tokenizer = load_fast_tokenizer(model_path)
    is_larger_2b_3b = any(t in model_id.lower() for t in ("2b", "3b", "codegemma", "stable-code"))
    eff_eval_bsz = min(args.eval_batch_size, 28) if is_larger_2b_3b else args.eval_batch_size
    use_gc = is_larger_2b_3b

    sft_rows, rl_rows, test_rows = build_spoc_disjoint_splits(
        spoc_dir=spoc_dir,
        seed=args.seed,
        sft_prob_count=args.sft_probs,
        rl_max_samples=args.rl_samples,
    )
    print(
        f"[Exp2-SPoC-SecondModel] model_id={model_id} path={model_path} gc={use_gc} testp_full={len(test_rows)}",
        flush=True,
    )

    rl_suites = [
        load_spoc_testcases_strict(r["testcase_file"], spoc_dir, r["probid"], max_cases=12)
        for r in rl_rows
    ]
    test_suites = [
        load_spoc_testcases_strict(r["testcase_file"], spoc_dir, r["probid"], max_cases=None)
        for r in test_rows
    ]

    reasoner = ParallelCppReasoner(
        tmp_root=args.tmp_root,
        reward_scale="0_1_plus_r",
        boundary_mode="majority_overlap",
        compile_timeout_sec=8.0,
        run_timeout_sec=0.30,
        max_workers=args.workers,
        opt_flag="-O2",
    )
    stop_list = ["###Pseudo-code", "###Explanation", "Output a C++"]

    def save_progress() -> None:
        stage_cache_path.write_text(json.dumps(stage_data, indent=2, ensure_ascii=False), encoding="utf-8")
        preds_cache_path.write_text(json.dumps(preds_data, ensure_ascii=False), encoding="utf-8")

    # 1. Zero-shot
    if "zero_shot" not in stage_data:
        t0 = time.perf_counter()
        zs_model = load_code_causal_lm(model_path, tokenizer)
        zs_metrics, zs_preds = evaluate_spoc_full_testp(
            zs_model,
            tokenizer,
            test_rows,
            test_suites,
            reasoner,
            batch_size=eff_eval_bsz,
            max_new_tokens=640,
            stop_strings=None,
        )
        del zs_model
        free_cuda()
        stage_data["zero_shot"] = {"metrics": zs_metrics, "wall_sec": round(time.perf_counter() - t0, 2)}
        preds_data["zero_shot"] = zs_preds
        save_progress()
    print(f"[Exp2-SPoC-SecondModel] Zero-shot: {stage_data['zero_shot']['metrics']['comp_acc_pct']}% / {stage_data['zero_shot']['metrics']['fcorr_acc_pct']}% / {stage_data['zero_shot']['metrics']['pass_at_1_pct']}%", flush=True)

    # 2. SFT
    sft_ckpt = str(ckpt_dir / "sft_lora")
    if "sft" not in stage_data:
        set_global_seed(args.seed)
        t0 = time.perf_counter()
        sft_pairs = [(r["prompt"], r["gold_code"]) for r in sft_rows]
        sft_cfg = CodeSFTConfig(
            lora_r=16,
            lora_alpha=16,
            lora_dropout=0.05,
            learning_rate=7.5e-5,
            batch_size=16,
            micro_batch_size=2 if use_gc else 4,
            epochs=2,
            max_seq_len=1280,
            gradient_checkpointing=use_gc,
        )
        sft_model, sft_hist = train_code_sft_lora(model_path, tokenizer, sft_pairs, sft_ckpt, sft_cfg)
        sft_train_sec = round(time.perf_counter() - t0, 2)
        sft_metrics, sft_preds = evaluate_spoc_full_testp(
            sft_model,
            tokenizer,
            test_rows,
            test_suites,
            reasoner,
            batch_size=eff_eval_bsz,
            max_new_tokens=640,
            stop_strings=stop_list,
        )
        del sft_model
        free_cuda()
        stage_data["sft"] = {
            "metrics": sft_metrics,
            "train_sec": sft_train_sec,
            "history": sft_hist,
        }
        preds_data["sft"] = sft_preds
        save_progress()
    print(f"[Exp2-SPoC-SecondModel] SFT: {stage_data['sft']['metrics']['comp_acc_pct']}% / {stage_data['sft']['metrics']['fcorr_acc_pct']}% / {stage_data['sft']['metrics']['pass_at_1_pct']}%", flush=True)

    rl_items = [{"prompt": r["prompt"], "testcases": tc} for r, tc in zip(rl_rows, rl_suites)]
    ppo_cfg = CodeRLSFPPOConfig(
        lora_r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        learning_rate=1.5e-5,
        vhead_learning_rate=8.0e-4,
        kl_coef=0.08,
        rlsf_gamma=0.92,
        rlsf_eos_bonus=0.65,
        ppo_epochs=2,
        mini_batch_size=8,
        micro_batch_size=2,
        rollout_prompts_per_step=6,
        num_return_sequences=4,
        total_ppo_steps=args.ppo_steps,
        max_new_tokens=272,
        temperature=0.7,
        top_p=0.9,
        gradient_checkpointing=use_gc,
    )

    def spoc_compiler_fb(items, responses, offsets_list):
        suites = [it["testcases"] for it in items]
        fb_res, _, _ = reasoner.evaluate_batch(
            responses, offsets_list, suites, parallel_popen=True, boolean_mode="compiler"
        )
        return fb_res

    # 3. SFT + RL Boolean Compiler
    bc_ckpt = str(ckpt_dir / "rl_boolean_compiler_lora")
    if "rl_boolean_compiler" not in stage_data:
        set_global_seed(args.seed)
        t0 = time.perf_counter()
        bc_vh = load_code_vh_policy_from_sft(
            model_path, sft_ckpt, tokenizer, lora_r=16, lora_alpha=16, gradient_checkpointing=use_gc
        )
        bc_hist = train_code_ppo_symbolic(
            bc_vh, tokenizer, rl_items, spoc_compiler_fb, feedback_mode="boolean", cfg=ppo_cfg, stop_strings=stop_list
        )
        bc_train_sec = round(time.perf_counter() - t0, 2)
        bc_vh.pretrained_model.save_pretrained(bc_ckpt)
        del bc_vh
        free_cuda()

        bc_eval_m = load_code_eval_policy_from_ckpts(model_path, tokenizer, sft_ckpt, bc_ckpt)
        bc_metrics, bc_preds = evaluate_spoc_full_testp(
            bc_eval_m,
            tokenizer,
            test_rows,
            test_suites,
            reasoner,
            batch_size=eff_eval_bsz,
            max_new_tokens=640,
            stop_strings=stop_list,
        )
        del bc_eval_m
        free_cuda()
        stage_data["rl_boolean_compiler"] = {
            "metrics": bc_metrics,
            "train_sec": bc_train_sec,
            "history": bc_hist,
        }
        preds_data["rl_boolean_compiler"] = bc_preds
        save_progress()
    print(f"[Exp2-SPoC-SecondModel] RL Boolean Compiler: {stage_data['rl_boolean_compiler']['metrics']['comp_acc_pct']}% / {stage_data['rl_boolean_compiler']['metrics']['fcorr_acc_pct']}% / {stage_data['rl_boolean_compiler']['metrics']['pass_at_1_pct']}%", flush=True)

    # 4. SFT + RLSF
    rlsf_ckpt = str(ckpt_dir / "rlsf_lora")
    if "rlsf" not in stage_data:
        set_global_seed(args.seed)
        t0 = time.perf_counter()
        rlsf_vh = load_code_vh_policy_from_sft(
            model_path, sft_ckpt, tokenizer, lora_r=16, lora_alpha=16, gradient_checkpointing=use_gc
        )
        rlsf_hist = train_code_ppo_symbolic(
            rlsf_vh, tokenizer, rl_items, spoc_compiler_fb, feedback_mode="rlsf", cfg=ppo_cfg, stop_strings=stop_list
        )
        rlsf_train_sec = round(time.perf_counter() - t0, 2)
        rlsf_vh.pretrained_model.save_pretrained(rlsf_ckpt)
        del rlsf_vh
        free_cuda()

        rlsf_eval_m = load_code_eval_policy_from_ckpts(model_path, tokenizer, sft_ckpt, rlsf_ckpt)
        rlsf_metrics, rlsf_preds = evaluate_spoc_full_testp(
            rlsf_eval_m,
            tokenizer,
            test_rows,
            test_suites,
            reasoner,
            batch_size=eff_eval_bsz,
            max_new_tokens=640,
            stop_strings=stop_list,
        )
        del rlsf_eval_m
        free_cuda()
        stage_data["rlsf"] = {
            "metrics": rlsf_metrics,
            "train_sec": rlsf_train_sec,
            "history": rlsf_hist,
        }
        preds_data["rlsf"] = rlsf_preds
        save_progress()
    print(f"[Exp2-SPoC-SecondModel] RLSF: {stage_data['rlsf']['metrics']['comp_acc_pct']}% / {stage_data['rlsf']['metrics']['fcorr_acc_pct']}% / {stage_data['rlsf']['metrics']['pass_at_1_pct']}%", flush=True)

    payload = {
        "experiment": "Exp2_SPoC_Second_Code_Backbone_Full_TESTP_1778",
        "gpu_guard": gpu_info,
        "peak_gpu_memory": get_gpu_memory_stats(),
        "model": model_id,
        "model_path": model_path,
        "checkpoint_dir": str(ckpt_dir),
        "predictions_cache_path": str(preds_cache_path),
        "protocol": {
            "seed": args.seed,
            "sft_disjoint_problems": args.sft_probs,
            "sft_training_pairs": len(sft_rows),
            "rl_unseen_samples": len(rl_rows),
            "testp_full_samples": len(test_rows),
            "testp_unseen_problems": 158,
            "sft_epochs": 2,
            "ppo_steps": args.ppo_steps,
            "rollouts_per_step": ppo_cfg.rollout_prompts_per_step * ppo_cfg.num_return_sequences,
            "total_rl_rollouts": args.ppo_steps * ppo_cfg.rollout_prompts_per_step * ppo_cfg.num_return_sequences,
            "bpe_boundary_mode": "majority_overlap",
            "reward_scale": "0_1_plus_r",
        },
        "metrics": {
            "zero_shot": stage_data["zero_shot"]["metrics"],
            "sft": stage_data["sft"]["metrics"],
            "rl_boolean_compiler": stage_data["rl_boolean_compiler"]["metrics"],
            "rlsf": stage_data["rlsf"]["metrics"],
            "paper_reference": get_paper_reference_if_applicable(model_id),
        },
        "timing_sec": {
            "zero_shot_eval_sec": stage_data["zero_shot"]["wall_sec"],
            "sft_train_sec": stage_data["sft"]["train_sec"],
            "rl_boolean_compiler_train_sec": stage_data["rl_boolean_compiler"]["train_sec"],
            "rlsf_train_sec": stage_data["rlsf"]["train_sec"],
            "total_wall_sec": round(time.perf_counter() - t_all, 2),
        },
        "histories": {
            "sft": stage_data["sft"]["history"],
            "rl_boolean_compiler": stage_data["rl_boolean_compiler"]["history"],
            "rlsf": stage_data["rlsf"]["history"],
        },
    }

    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Exp2-SPoC-SecondModel] Saved final results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
