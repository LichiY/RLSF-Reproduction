import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from math_chem_utils import (
    PPOTrainConfig,
    enforce_single_gpu_runtime,
    extract_token_credit_and_attention_trace,
    free_gpu_memory,
    generate_responses_batched,
    load_fast_tokenizer,
    load_merged_bf16_for_fast_eval,
    load_sft_model_for_eval,
    read_gpu_mem_gb,
    set_reproducible_seed,
    tokenize_with_char_offsets,
)
from run_game24 import evaluate_game24_tot_configurable
from run_llasmol_chemistry import CHEM_TAXONOMY_KEYS, ExpandedChemistryReasoner
from game24_tot import build_propose_prompt
from symbolic_reasoners import Game24SymbolicReasoner


def build_chemistry_error_table(task_summary: dict, pred_detail: dict) -> dict:
    # 整理MG与FS与RS四组方法在9类互斥结果标签上的精确分子分母及对比案例
    methods_table: dict[str, dict] = {}
    for m_name in ["zero_shot", "sft", "rl_boolean", "rlsf"]:
        m_met = task_summary["metrics"][m_name]
        n_tot = int(m_met["num_samples"])
        em_cnt = int(m_met["em_count"])
        err_tot = n_tot - em_cnt
        tax_cnts = m_met["taxonomy_counts"]

        breakdown: dict[str, dict] = {}
        for k in CHEM_TAXONOMY_KEYS:
            c_val = int(tax_cnts.get(k, 0))
            breakdown[k] = {
                "count": c_val,
                "pct_of_total_samples": round((c_val * 100.0) / max(1, n_tot), 2),
                "pct_of_non_em_failures": 0.0
                if k == "exact_match" or err_tot == 0
                else round((c_val * 100.0) / err_tot, 2),
            }
        methods_table[m_name] = {
            "num_samples": n_tot,
            "exact_match_count": em_cnt,
            "total_failure_count": err_tot,
            "valid_count": int(m_met["valid_count"]),
            "mean_smiles_tokens_valid": m_met["length_and_complexity"]["mean_smiles_tokens_valid"],
            "taxonomy": breakdown,
        }

    sft_list = pred_detail["sft"]
    bool_list = pred_detail["rl_boolean"]
    rlsf_list = pred_detail["rlsf"]
    selected_cases: list[dict] = []

    # 优先挑选RLSF精确命中或高FTS且修复了SFT语法化合价错误或RL Boolean短分子投机的真实案例
    scored_candidates: list[tuple[float, dict]] = []
    for s_rec, b_rec, r_rec in zip(sft_list, bool_list, rlsf_list):
        if r_rec["valid"] != 1:
            continue
        score = 0.0
        if r_rec["exact_match"] == 1 and b_rec["exact_match"] == 0:
            score += 50.0
        if s_rec["valid"] == 0:
            score += 20.0
        if b_rec["valid"] == 1 and r_rec["smiles_token_len"] >= b_rec["smiles_token_len"] + 6:
            score += 15.0
        score += (r_rec["fts"] - max(s_rec["fts"], b_rec["fts"])) * 25.0
        if score > 5.0:
            scored_candidates.append(
                (
                    score,
                    {
                        "sample_id": r_rec["sample_id"],
                        "prompt": r_rec["raw_prompt"],
                        "gold_smiles": r_rec["gold_primary"],
                        "gold_mean_tokens": r_rec["gold_mean_smiles_tokens"],
                        "sft": {
                            "pred_response": s_rec["pred_response"],
                            "pred_smiles": s_rec["pred_smiles"],
                            "valid": s_rec["valid"],
                            "exact_match": s_rec["exact_match"],
                            "fts": round(s_rec["fts"], 4),
                            "smiles_tokens": s_rec["smiles_token_len"],
                            "category": s_rec["taxonomy_category"],
                        },
                        "rl_boolean": {
                            "pred_response": b_rec["pred_response"],
                            "pred_smiles": b_rec["pred_smiles"],
                            "valid": b_rec["valid"],
                            "exact_match": b_rec["exact_match"],
                            "fts": round(b_rec["fts"], 4),
                            "smiles_tokens": b_rec["smiles_token_len"],
                            "heavy_atoms": b_rec["heavy_atoms"],
                            "category": b_rec["taxonomy_category"],
                        },
                        "rlsf": {
                            "pred_response": r_rec["pred_response"],
                            "pred_smiles": r_rec["pred_smiles"],
                            "valid": r_rec["valid"],
                            "exact_match": r_rec["exact_match"],
                            "fts": round(r_rec["fts"], 4),
                            "smiles_tokens": r_rec["smiles_token_len"],
                            "heavy_atoms": r_rec["heavy_atoms"],
                            "category": r_rec["taxonomy_category"],
                        },
                    },
                )
            )

    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    selected_cases = [c for _, c in scored_candidates[:3]]
    return {
        "methods_error_taxonomy": methods_table,
        "representative_real_cases": selected_cases,
    }


def build_game24_error_table(suite_cache: dict) -> dict:
    # 整理24点任务在标准集与高难集上的题目级与步骤行级错误分类比例
    puz_keys = [
        "solved",
        "equation_arithmetic_error",
        "left_number_reuse_or_omission",
        "tot_beam_pruning_loss",
        "format_or_empty_failure",
    ]
    step_keys = [
        "valid_step",
        "equation_arithmetic_error",
        "left_number_reuse_or_omission",
        "format_error",
        "missing_left_numbers",
        "invalid_left_token",
        "format_or_empty_failure",
    ]

    def _summarize_eval_block(ev: dict) -> dict:
        n_puz = int(ev["num_puzzles"])
        solved = int(ev["solved_count"])
        unsolved = n_puz - solved
        p_cnts = ev["puzzle_level_taxonomy_counts"]
        s_cnts = ev["step_level_taxonomy_counts"]
        tot_steps = sum(int(v) for v in s_cnts.values())

        p_out: dict[str, dict] = {}
        for k in puz_keys:
            c = int(p_cnts.get(k, 0))
            p_out[k] = {
                "count": c,
                "pct_of_puzzles": round((c * 100.0) / max(1, n_puz), 2),
                "pct_of_unsolved": 0.0
                if k == "solved" or unsolved == 0
                else round((c * 100.0) / unsolved, 2),
            }

        s_out: dict[str, dict] = {}
        for k in step_keys:
            c = int(s_cnts.get(k, 0))
            s_out[k] = {
                "count": c,
                "pct_of_all_proposed_steps": round((c * 100.0) / max(1, tot_steps), 2),
            }

        return {
            "num_puzzles": n_puz,
            "solved_count": solved,
            "unsolved_count": unsolved,
            "total_proposed_step_records": tot_steps,
            "puzzle_level_taxonomy": p_out,
            "step_level_taxonomy": s_out,
        }

    configs = {
        "zero_shot_tot": suite_cache["zero_shot"],
        "sft_tot": suite_cache["sft"],
        "rl_boolean_tot": suite_cache["rl_boolean"],
        "rlsf_any_overlap_tot": suite_cache["rlsf_any_overlap"],
        "rlsf_majority_overlap_tot": suite_cache["rlsf_majority_overlap"],
    }

    std_out: dict[str, dict] = {}
    hard_out: dict[str, dict] = {}
    for c_name, block in configs.items():
        std_out[c_name] = _summarize_eval_block(block["std_tot_pure"])
        hard_out[c_name] = _summarize_eval_block(block["hard_tot_pure"])

    return {
        "model_name": suite_cache["model_name"],
        "standard_test_901_1000": std_out,
        "hard_ood_test_1001_1100": hard_out,
    }


def extract_paired_tot_search_trees(gemma_suite: dict) -> list[dict]:
    # 提取同一道24点题目上RL Boolean失败而RLSF成功求解的完整三层ToT搜索树对比轨迹
    m_path = gemma_suite["model_path"]
    use_4bit = bool(gemma_suite["use_4bit_qlora"])
    sft_ckpt = gemma_suite["sft_adapter_dir"]
    bool_ckpt = gemma_suite["rl_boolean"]["adapter_dir"]
    rlsf_ckpt = gemma_suite["rlsf_majority_overlap"]["adapter_dir"]

    target_pairs: list[tuple[str, str, dict, dict]] = []
    for split_label, key_name in [("standard_901_1000", "std_tot_pure"), ("hard_1001_1100", "hard_tot_pure")]:
        b_details = {d["puzzle"]: d for d in gemma_suite["rl_boolean"][key_name]["details"]}
        r_details = {d["puzzle"]: d for d in gemma_suite["rlsf_majority_overlap"][key_name]["details"]}
        for puz, r_d in r_details.items():
            b_d = b_details.get(puz)
            if r_d["solved"] and b_d is not None and not b_d["solved"]:
                target_pairs.append((split_label, puz, b_d, r_d))
                break

    if not target_pairs:
        for split_label, key_name in [("standard_901_1000", "std_tot_pure")]:
            r_details = {d["puzzle"]: d for d in gemma_suite["rlsf_majority_overlap"][key_name]["details"]}
            b_details = {d["puzzle"]: d for d in gemma_suite["rl_boolean"][key_name]["details"]}
            for puz, r_d in r_details.items():
                if r_d["solved"] and puz in b_details:
                    target_pairs.append((split_label, puz, b_details[puz], r_d))
                    break

    puzzles_to_capture = [puz for _, puz, _, _ in target_pairs]
    if not puzzles_to_capture:
        raise RuntimeError("未找到可用于提取ToT搜索树的已解24点样本")

    tokenizer = load_fast_tokenizer(m_path)
    bool_m = load_merged_bf16_for_fast_eval(
        m_path, tokenizer, sft_adapter_dir=sft_ckpt, rl_adapter_dir=bool_ckpt, rl_was_4bit_continued=use_4bit
    )
    bool_eval = evaluate_game24_tot_configurable(
        bool_m, tokenizer, puzzles_to_capture, beam_width=5, propose_batch_size=16, symbolic_filter=False,
        capture_tree_puzzles=set(puzzles_to_capture),
    )
    del bool_m
    free_gpu_memory()

    rlsf_m = load_merged_bf16_for_fast_eval(
        m_path, tokenizer, sft_adapter_dir=sft_ckpt, rl_adapter_dir=rlsf_ckpt, rl_was_4bit_continued=use_4bit
    )
    rlsf_eval = evaluate_game24_tot_configurable(
        rlsf_m, tokenizer, puzzles_to_capture, beam_width=5, propose_batch_size=16, symbolic_filter=False,
        capture_tree_puzzles=set(puzzles_to_capture),
    )
    del rlsf_m
    free_gpu_memory()

    trees_out: list[dict] = []
    for split_label, puz, b_d, r_d in target_pairs:
        trees_out.append(
            {
                "split": split_label,
                "model": gemma_suite["model_name"],
                "puzzle": puz,
                "rl_boolean_outcome": {
                    "solved": b_d["solved"],
                    "failure_category": b_d["failure_category"],
                    "expression": b_d["expression"],
                    "tree_nodes": bool_eval["captured_trees"].get(puz, []),
                },
                "rlsf_majority_outcome": {
                    "solved": r_d["solved"],
                    "winning_expression": r_d["expression"],
                    "winning_steps": r_d.get("winning_steps", []),
                    "tree_nodes": rlsf_eval["captured_trees"].get(puz, []),
                },
            }
        )
    return trees_out


def extract_smiles_and_game24_token_traces(
    chem_ckpt_root: Path,
    galactica_path: str,
    gemma_suite: dict,
) -> dict:
    # 提取真实化学SMILES样本与24点提议样本的BPE词元符号奖励R_t与优势值A_t及末层注意力矩阵
    gal_tok = load_fast_tokenizer(galactica_path)
    chem_traces: list[dict] = []

    for t_name in ["forward_synthesis", "retrosynthesis", "molecule_generation"]:
        t_dir = chem_ckpt_root / t_name
        pred_data = json.loads((t_dir / "test_predictions_detail.json").read_text(encoding="utf-8"))
        reasoner = ExpandedChemistryReasoner(t_name)

        sft_recs = pred_data["sft"]
        bool_recs = pred_data["rl_boolean"]
        rlsf_recs = pred_data["rlsf"]

        best_pair = None
        best_rank = -1.0
        target_cats = (
            "valence_exceeded",
            "unclosed_ring",
            "paren_or_bracket_mismatch",
            "fs_or_rs_element_non_conservation",
        )
        for sr, br, rr in zip(sft_recs, bool_recs, rlsf_recs):
            if rr["valid"] != 1 or not (12 <= rr["resp_token_len"] <= 60):
                continue
            for src_label, cand_err in (("rl_boolean", br), ("sft", sr)):
                if cand_err["taxonomy_category"] not in target_cats:
                    continue
                if not (14 <= cand_err["resp_token_len"] <= 58):
                    continue
                _, cand_offs = tokenize_with_char_offsets(gal_tok, cand_err["pred_response"], 132)
                cand_fb = reasoner.score_response(cand_err["raw_prompt"], cand_err["pred_response"], cand_offs)
                interior_rews = cand_fb.token_rewards[:-1]
                has_local_contrast = any(v > 0.0 for v in interior_rews) and any(v == 0.0 for v in interior_rews)
                if not has_local_contrast:
                    continue
                rk = 100.0 if rr["exact_match"] == 1 else (rr["fts"] * 40.0)
                if cand_err["taxonomy_category"] == "valence_exceeded":
                    rk += 30.0
                elif cand_err["taxonomy_category"] == "fs_or_rs_element_non_conservation":
                    rk += 25.0
                elif cand_err["taxonomy_category"] == "unclosed_ring":
                    rk += 20.0
                rk -= abs(cand_err["resp_token_len"] - 32) * 0.4
                if rk > best_rank:
                    best_rank = rk
                    best_pair = (src_label, cand_err, rr)

        if best_pair is None:
            continue
        err_source_model, err_rec, fix_rec = best_pair

        sft_ckpt = str(t_dir / "sft_lora")
        rlsf_ckpt = str(t_dir / "rlsf_lora")
        vhead_pt = str(t_dir / "rlsf_vhead.pt")
        chem_ppo_cfg = PPOTrainConfig(
            kl_coef=0.08,
            gamma=0.99,
            rlsf_gamma=0.90,
            rlsf_eos_bonus=0.65,
            rlsf_length_norm=True,
            max_new_tokens=128,
        )

        prompt_full = f"{err_rec['raw_prompt']}\nAnswer: "
        _, err_offs = tokenize_with_char_offsets(gal_tok, err_rec["pred_response"], 132)
        err_fb = reasoner.score_response(err_rec["raw_prompt"], err_rec["pred_response"], err_offs)
        err_trace = extract_token_credit_and_attention_trace(
            base_model_path=galactica_path,
            sft_adapter_dir=sft_ckpt,
            rl_adapter_dir=rlsf_ckpt,
            v_head_weights_path=vhead_pt,
            tokenizer=gal_tok,
            prompt_text=prompt_full,
            response_text=err_rec["pred_response"],
            fb_result=err_fb,
            ppo_cfg=chem_ppo_cfg,
            use_4bit=False,
        )

        _, fix_offs = tokenize_with_char_offsets(gal_tok, fix_rec["pred_response"], 132)
        fix_fb = reasoner.score_response(fix_rec["raw_prompt"], fix_rec["pred_response"], fix_offs)
        fix_trace = extract_token_credit_and_attention_trace(
            base_model_path=galactica_path,
            sft_adapter_dir=sft_ckpt,
            rl_adapter_dir=rlsf_ckpt,
            v_head_weights_path=vhead_pt,
            tokenizer=gal_tok,
            prompt_text=prompt_full,
            response_text=fix_rec["pred_response"],
            fb_result=fix_fb,
            ppo_cfg=chem_ppo_cfg,
            use_4bit=False,
        )

        chem_traces.append(
            {
                "task": t_name,
                "sample_id": err_rec["sample_id"],
                "gold_smiles": err_rec["gold_primary"],
                "erroneous_source_method": err_source_model,
                "erroneous_category": err_rec["taxonomy_category"],
                "rlsf_repaired_exact_match": int(fix_rec["exact_match"]),
                "rlsf_repaired_fts": round(float(fix_rec["fts"]), 4),
                "erroneous_molecule_trace": err_trace,
                "rlsf_repaired_molecule_trace": fix_trace,
            }
        )

    # 提取24点真实模型生成的局部错误提议轨迹与RLSF修复后轨迹
    g_path = gemma_suite["model_path"]
    g_tok = load_fast_tokenizer(g_path)
    g_sft = gemma_suite["sft_adapter_dir"]
    g_bool = gemma_suite["rl_boolean"]["adapter_dir"]
    g_rlsf = gemma_suite["rlsf_majority_overlap"]["adapter_dir"]
    g_vh = gemma_suite["rlsf_majority_overlap"]["v_head_path"]
    g_use_4bit = bool(gemma_suite["use_4bit_qlora"])

    test_puzzles = [d["puzzle"] for d in gemma_suite["rlsf_majority_overlap"]["std_tot_pure"]["details"][:24]]
    test_prompts = [build_propose_prompt(p) for p in test_puzzles]

    bool_m = load_sft_model_for_eval(g_path, g_sft, g_tok, use_4bit=g_use_4bit, rl_adapter_dir=g_bool)
    bool_outs = generate_responses_batched(
        bool_m, g_tok, test_prompts, max_new_tokens=96, do_sample=False, stop_strings=["Input:", "\n\n"]
    )
    del bool_m
    free_gpu_memory()

    rlsf_m = load_sft_model_for_eval(g_path, g_sft, g_tok, use_4bit=g_use_4bit, rl_adapter_dir=g_rlsf)
    rlsf_outs = generate_responses_batched(
        rlsf_m, g_tok, test_prompts, max_new_tokens=96, do_sample=False, stop_strings=["Input:", "\n\n"]
    )
    del rlsf_m
    free_gpu_memory()

    g24_reasoner = Game24SymbolicReasoner(reward_scale="0_1_plus_r", boundary_mode="majority_overlap")
    chosen_puz = test_puzzles[0]
    chosen_err_out = bool_outs[0]
    chosen_fix_out = rlsf_outs[0]

    for puz, b_out, r_out in zip(test_puzzles, bool_outs, rlsf_outs):
        _, b_offs = tokenize_with_char_offsets(g_tok, b_out, 108)
        _, r_offs = tokenize_with_char_offsets(g_tok, r_out, 108)
        b_fb = g24_reasoner.score_propose_response(puz, b_out, b_offs)
        r_fb = g24_reasoner.score_propose_response(puz, r_out, r_offs)
        has_mixed_b = any(x > 0 for x in b_fb.token_rewards[:-1]) and any(x == 0 for x in b_fb.token_rewards[:-1])
        if has_mixed_b and r_fb.pass_rate >= b_fb.pass_rate:
            chosen_puz = puz
            chosen_err_out = b_out
            chosen_fix_out = r_out
            break

    g24_ppo_cfg = PPOTrainConfig(
        kl_coef=0.12,
        gamma=0.99,
        rlsf_gamma=0.90,
        rlsf_eos_bonus=0.50,
        rlsf_length_norm=False,
        max_new_tokens=108,
    )
    g_prompt = build_propose_prompt(chosen_puz)
    _, ge_offs = tokenize_with_char_offsets(g_tok, chosen_err_out, 108)
    ge_fb = g24_reasoner.score_propose_response(chosen_puz, chosen_err_out, ge_offs)
    ge_trace = extract_token_credit_and_attention_trace(
        base_model_path=g_path,
        sft_adapter_dir=g_sft,
        rl_adapter_dir=g_rlsf,
        v_head_weights_path=g_vh,
        tokenizer=g_tok,
        prompt_text=g_prompt,
        response_text=chosen_err_out,
        fb_result=ge_fb,
        ppo_cfg=g24_ppo_cfg,
        use_4bit=g_use_4bit,
    )

    _, gf_offs = tokenize_with_char_offsets(g_tok, chosen_fix_out, 108)
    gf_fb = g24_reasoner.score_propose_response(chosen_puz, chosen_fix_out, gf_offs)
    gf_trace = extract_token_credit_and_attention_trace(
        base_model_path=g_path,
        sft_adapter_dir=g_sft,
        rl_adapter_dir=g_rlsf,
        v_head_weights_path=g_vh,
        tokenizer=g_tok,
        prompt_text=g_prompt,
        response_text=chosen_fix_out,
        fb_result=gf_fb,
        ppo_cfg=g24_ppo_cfg,
        use_4bit=g_use_4bit,
    )

    return {
        "smiles_token_credit_and_attention": chem_traces,
        "game24_token_credit_and_attention": {
            "puzzle": chosen_puz,
            "partial_error_propose_trace": ge_trace,
            "rlsf_aligned_propose_trace": gf_trace,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--tmpdir", type=str, default="./tmp")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    gpu_guard = enforce_single_gpu_runtime(args.tmpdir)
    set_reproducible_seed(args.seed)

    root = Path(args.root)
    g24_ckpt_root = root / "experiments" / "checkpoints" / "game24"
    chem_ckpt_root = root / "experiments" / "checkpoints" / "chemistry"

    gemma_suite = json.loads((g24_ckpt_root / "gemma_2b_it" / "suite_completed_cache.json").read_text(encoding="utf-8"))
    second_suite = json.loads(
        (g24_ckpt_root / "second_open_llm" / "suite_completed_cache.json").read_text(encoding="utf-8")
    )

    exp3_json = json.loads(
        (root / "results" / "llasmol_chemistry_results.json").read_text(encoding="utf-8")
    )
    galactica_path = exp3_json["molecule_generation"]["model_path"]

    chem_error_taxonomy: dict[str, dict] = {}
    for t_name in ["molecule_generation", "forward_synthesis", "retrosynthesis"]:
        pred_detail = json.loads((chem_ckpt_root / t_name / "test_predictions_detail.json").read_text(encoding="utf-8"))
        chem_error_taxonomy[t_name] = build_chemistry_error_table(exp3_json[t_name], pred_detail)

    game24_error_taxonomy = {
        "gemma_2b_it": build_game24_error_table(gemma_suite),
        "second_open_llm": build_game24_error_table(second_suite),
    }

    tot_search_trees = extract_paired_tot_search_trees(gemma_suite)
    token_traces = extract_smiles_and_game24_token_traces(chem_ckpt_root, galactica_path, gemma_suite)

    total_wall = round(time.perf_counter() - t0, 2)
    payload = {
        "experiment": "math_and_chemistry_error_taxonomy_and_traces",
        "gpu_guard": gpu_guard,
        "peak_gpu_memory": read_gpu_mem_gb(),
        "total_wall_sec": total_wall,
        "chemistry_error_taxonomy_and_cases": chem_error_taxonomy,
        "game24_error_taxonomy": game24_error_taxonomy,
        "game24_tot_paired_search_trees": tot_search_trees,
        "token_level_credit_and_attention_traces": token_traces,
    }

    out_path = root / "results" / "math_chem_diagnostics.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Exp4-Taxonomy&Traces] Completed in {total_wall}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
