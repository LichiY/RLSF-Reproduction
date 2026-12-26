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


def resolve_deepseek_path(root: Path, explicit_path: str) -> str:
    if explicit_path:
        if not Path(explicit_path).exists():
            raise FileNotFoundError(f"指定的deepseek模型路径不存在: {explicit_path}")
        return explicit_path
    audit_path = root / "results" / "environment_and_datasets.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        models = audit.get("models", {})
        if isinstance(models, dict):
            for k, v in models.items():
                if "deepseek-coder-1.3b-base" in k:
                    p = v["path"] if isinstance(v, dict) and "path" in v else (v.get("snapshot_path") if isinstance(v, dict) else v)
                    if p and Path(str(p)).exists():
                        return str(p)
    manifest_path = root / "experiments" / "model_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry = manifest.get("deepseek-ai/deepseek-coder-1.3b-base", {})
        snap = entry.get("snapshot_path", "")
        if snap and Path(snap).exists():
            return snap
    raise FileNotFoundError("无法从环境审计或model_manifest解析deepseek-coder-1.3b-base路径")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--tmp-root", type=str, default=TMP_ROOT_DEFAULT)
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sft-probs", type=int, default=240)
    parser.add_argument("--rl-samples", type=int, default=1600)
    parser.add_argument("--ppo-steps", type=int, default=48)
    parser.add_argument("--eval-batch-size", type=int, default=48)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    t_all = time.perf_counter()
    gpu_info = enforce_single_gpu_and_tmpdir(tmp_root=args.tmp_root)
    set_global_seed(args.seed)

    root = Path(args.root)
    spoc_dir = root / "data" / "spoc"
    out_json = root / "results" / "spoc_deepseek_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    ckpt_dir = Path(args.tmp_root) / "code_checkpoints" / "exp1_spoc_deepseek"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stage_cache_path = ckpt_dir / "exp1_stage_progress.json"
    preds_cache_path = ckpt_dir / "exp1_full1778_predictions.json"

    stage_data = json.loads(stage_cache_path.read_text(encoding="utf-8")) if stage_cache_path.exists() else {}
    preds_data = json.loads(preds_cache_path.read_text(encoding="utf-8")) if preds_cache_path.exists() else {}

    model_path = resolve_deepseek_path(root, args.model_path)
    tokenizer = load_fast_tokenizer(model_path)

    sft_rows, rl_rows, test_rows = build_spoc_disjoint_splits(
        spoc_dir=spoc_dir,
        seed=args.seed,
        sft_prob_count=args.sft_probs,
        rl_max_samples=args.rl_samples,
    )
    print(
        f"[Exp1-SPoC-DeepSeek] model={model_path} sft={len(sft_rows)} rl_unseen={len(rl_rows)} testp_full={len(test_rows)}",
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

    # 1. Zero-shot全量1778评测
    if "zero_shot" not in stage_data:
        t0 = time.perf_counter()
        zs_model = load_code_causal_lm(model_path, tokenizer)
        zs_metrics, zs_preds = evaluate_spoc_full_testp(
            zs_model,
            tokenizer,
            test_rows,
            test_suites,
            reasoner,
            batch_size=args.eval_batch_size,
            max_new_tokens=640,
            stop_strings=None,
        )
        del zs_model
        free_cuda()
        stage_data["zero_shot"] = {"metrics": zs_metrics, "wall_sec": round(time.perf_counter() - t0, 2)}
        preds_data["zero_shot"] = zs_preds
        save_progress()
    print(f"[Exp1-SPoC-DeepSeek] Zero-shot: {stage_data['zero_shot']['metrics']['comp_acc_pct']}% / {stage_data['zero_shot']['metrics']['fcorr_acc_pct']}% / {stage_data['zero_shot']['metrics']['pass_at_1_pct']}%", flush=True)

    # 2. SFT监督微调与全量1778评测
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
            micro_batch_size=4,
            epochs=2,
            max_seq_len=1280,
            gradient_checkpointing=True,
        )
        sft_model, sft_hist = train_code_sft_lora(model_path, tokenizer, sft_pairs, sft_ckpt, sft_cfg)
        sft_train_sec = round(time.perf_counter() - t0, 2)
        sft_metrics, sft_preds = evaluate_spoc_full_testp(
            sft_model,
            tokenizer,
            test_rows,
            test_suites,
            reasoner,
            batch_size=args.eval_batch_size,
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
    print(f"[Exp1-SPoC-DeepSeek] SFT: {stage_data['sft']['metrics']['comp_acc_pct']}% / {stage_data['sft']['metrics']['fcorr_acc_pct']}% / {stage_data['sft']['metrics']['pass_at_1_pct']}%", flush=True)

    rl_items = [{"prompt": r["prompt"], "testcases": tc} for r, tc in zip(rl_rows, rl_suites)]
    ppo_cfg = CodeRLSFPPOConfig(
        lora_r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        learning_rate=1.6e-5,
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
        gradient_checkpointing=True,
    )

    def make_fb_fn(bool_mode: str):
        def _fn(items, responses, offsets_list):
            suites = [it["testcases"] for it in items]
            fb_res, _, _ = reasoner.evaluate_batch(
                responses, offsets_list, suites, parallel_popen=True, boolean_mode=bool_mode
            )
            return fb_res
        return _fn

    # 3. SFT + RL Boolean Success (全测试通过标量奖励)
    bs_ckpt = str(ckpt_dir / "rl_boolean_success_lora")
    if "rl_boolean_success" not in stage_data:
        set_global_seed(args.seed)
        t0 = time.perf_counter()
        bs_vh = load_code_vh_policy_from_sft(model_path, sft_ckpt, tokenizer, lora_r=16, lora_alpha=16, gradient_checkpointing=True)
        bs_hist = train_code_ppo_symbolic(
            bs_vh, tokenizer, rl_items, make_fb_fn("success"), feedback_mode="boolean", cfg=ppo_cfg, stop_strings=stop_list
        )
        bs_train_sec = round(time.perf_counter() - t0, 2)
        bs_vh.pretrained_model.save_pretrained(bs_ckpt)
        bs_vh.v_head.cpu()
        del bs_vh
        free_cuda()

        bs_eval_m = load_code_eval_policy_from_ckpts(model_path, tokenizer, sft_ckpt, bs_ckpt)
        bs_metrics, bs_preds = evaluate_spoc_full_testp(
            bs_eval_m,
            tokenizer,
            test_rows,
            test_suites,
            reasoner,
            batch_size=args.eval_batch_size,
            max_new_tokens=640,
            stop_strings=stop_list,
        )
        del bs_eval_m
        free_cuda()
        stage_data["rl_boolean_success"] = {
            "metrics": bs_metrics,
            "train_sec": bs_train_sec,
            "history": bs_hist,
        }
        preds_data["rl_boolean_success"] = bs_preds
        save_progress()
    print(f"[Exp1-SPoC-DeepSeek] RL Boolean Success: {stage_data['rl_boolean_success']['metrics']['comp_acc_pct']}% / {stage_data['rl_boolean_success']['metrics']['fcorr_acc_pct']}% / {stage_data['rl_boolean_success']['metrics']['pass_at_1_pct']}%", flush=True)

    # 4. SFT + RL Boolean Compiler (编译通过二值标量奖励)
    bc_ckpt = str(ckpt_dir / "rl_boolean_compiler_lora")
    bc_vhead_pt = ckpt_dir / "rl_boolean_compiler_vhead.pt"
    if "rl_boolean_compiler" not in stage_data:
        set_global_seed(args.seed)
        t0 = time.perf_counter()
        bc_vh = load_code_vh_policy_from_sft(model_path, sft_ckpt, tokenizer, lora_r=16, lora_alpha=16, gradient_checkpointing=True)
        bc_hist = train_code_ppo_symbolic(
            bc_vh, tokenizer, rl_items, make_fb_fn("compiler"), feedback_mode="boolean", cfg=ppo_cfg, stop_strings=stop_list
        )
        bc_train_sec = round(time.perf_counter() - t0, 2)
        bc_vh.pretrained_model.save_pretrained(bc_ckpt)
        import torch as _torch
        _torch.save(bc_vh.v_head.state_dict(), bc_vhead_pt)
        del bc_vh
        free_cuda()

        bc_eval_m = load_code_eval_policy_from_ckpts(model_path, tokenizer, sft_ckpt, bc_ckpt)
        bc_metrics, bc_preds = evaluate_spoc_full_testp(
            bc_eval_m,
            tokenizer,
            test_rows,
            test_suites,
            reasoner,
            batch_size=args.eval_batch_size,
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
    print(f"[Exp1-SPoC-DeepSeek] RL Boolean Compiler: {stage_data['rl_boolean_compiler']['metrics']['comp_acc_pct']}% / {stage_data['rl_boolean_compiler']['metrics']['fcorr_acc_pct']}% / {stage_data['rl_boolean_compiler']['metrics']['pass_at_1_pct']}%", flush=True)

    # 5. SFT + RLSF (词元级符号反馈向量奖励)
    rlsf_ckpt = str(ckpt_dir / "rlsf_lora")
    rlsf_vhead_pt = ckpt_dir / "rlsf_vhead.pt"
    if "rlsf" not in stage_data:
        set_global_seed(args.seed)
        t0 = time.perf_counter()
        rlsf_vh = load_code_vh_policy_from_sft(model_path, sft_ckpt, tokenizer, lora_r=16, lora_alpha=16, gradient_checkpointing=True)
        rlsf_hist = train_code_ppo_symbolic(
            rlsf_vh, tokenizer, rl_items, make_fb_fn("compiler"), feedback_mode="rlsf", cfg=ppo_cfg, stop_strings=stop_list
        )
        rlsf_train_sec = round(time.perf_counter() - t0, 2)
        rlsf_vh.pretrained_model.save_pretrained(rlsf_ckpt)
        import torch as _torch
        _torch.save(rlsf_vh.v_head.state_dict(), rlsf_vhead_pt)
        del rlsf_vh
        free_cuda()

        rlsf_eval_m = load_code_eval_policy_from_ckpts(model_path, tokenizer, sft_ckpt, rlsf_ckpt)
        rlsf_metrics, rlsf_preds = evaluate_spoc_full_testp(
            rlsf_eval_m,
            tokenizer,
            test_rows,
            test_suites,
            reasoner,
            batch_size=args.eval_batch_size,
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
    print(f"[Exp1-SPoC-DeepSeek] RLSF: {stage_data['rlsf']['metrics']['comp_acc_pct']}% / {stage_data['rlsf']['metrics']['fcorr_acc_pct']}% / {stage_data['rlsf']['metrics']['pass_at_1_pct']}%", flush=True)

    payload = {
        "experiment": "Exp1_SPoC_Full_TESTP_1778_Five_Configs",
        "gpu_guard": gpu_info,
        "peak_gpu_memory": get_gpu_memory_stats(),
        "model": "deepseek-ai/deepseek-coder-1.3b-base",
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
            "total_testp_testcases": sum(len(ts) for ts in test_suites),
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
            "rl_boolean_success": stage_data["rl_boolean_success"]["metrics"],
            "rl_boolean_compiler": stage_data["rl_boolean_compiler"]["metrics"],
            "rlsf": stage_data["rlsf"]["metrics"],
            "paper_table1_table4_reference": {
                "zero_shot": {"comp_acc_pct": 0.0, "fcorr_acc_pct": 0.0, "pass_at_1_pct": 0.0},
                "sft": {"comp_acc_pct": 2.19, "fcorr_acc_pct": 1.90, "pass_at_1_pct": 1.63},
                "rl_boolean_success": {"comp_acc_pct": 19.12, "fcorr_acc_pct": 6.92, "pass_at_1_pct": 3.43},
                "rl_boolean_compiler": {"comp_acc_pct": 19.97, "fcorr_acc_pct": 8.07, "pass_at_1_pct": 3.88},
                "rlsf": {"comp_acc_pct": 38.92, "fcorr_acc_pct": 25.89, "pass_at_1_pct": 14.51},
            },
        },
        "timing_sec": {
            "zero_shot_eval_sec": stage_data["zero_shot"]["wall_sec"],
            "sft_train_sec": stage_data["sft"]["train_sec"],
            "rl_boolean_success_train_sec": stage_data["rl_boolean_success"]["train_sec"],
            "rl_boolean_compiler_train_sec": stage_data["rl_boolean_compiler"]["train_sec"],
            "rlsf_train_sec": stage_data["rlsf"]["train_sec"],
            "total_wall_sec": round(time.perf_counter() - t_all, 2),
        },
        "histories": {
            "sft": stage_data["sft"]["history"],
            "rl_boolean_success": stage_data["rl_boolean_success"]["history"],
            "rl_boolean_compiler": stage_data["rl_boolean_compiler"]["history"],
            "rlsf": stage_data["rlsf"]["history"],
        },
    }

    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Exp1-SPoC-DeepSeek] Saved final results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
