import argparse
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from code_eval_utils import (
    ParallelCppReasoner,
    TMP_ROOT_DEFAULT,
    enforce_single_gpu_and_tmpdir,
    free_cuda,
    get_gpu_memory_stats,
    load_code_eval_policy_from_ckpts,
    load_fast_tokenizer,
    load_jsonl,
    load_spoc_testcases_strict,
    set_global_seed,
    summarize_error_taxonomy,
    tokenize_response_with_offsets,
)


def select_cpp_case_studies(
    test_rows: list[dict],
    preds_blob: dict,
) -> dict:
    # 从全量1778条真实TESTP预测中筛选对比鲜明的三方法成功修复案例与RLSF残余边界失败案例
    sft_list = preds_blob["sft"]
    bool_list = preds_blob["rl_boolean_compiler"]
    bool_succ_list = preds_blob["rl_boolean_success"]
    rlsf_list = preds_blob["rlsf"]

    comparative_wins = []
    residual_failures = []

    for idx, row in enumerate(test_rows):
        n_lines = int(row.get("num_lines", 20))
        if not (6 <= n_lines <= 26):
            continue
        s_item = sft_list[idx]
        b_item = bool_list[idx]
        bs_item = bool_succ_list[idx]
        r_item = rlsf_list[idx]

        if r_item["pass_all"] and (not s_item["compiled"]) and (not b_item["pass_all"]):
            priority = 0 if (b_item["compiled"] and not b_item["pass_all"]) else 1
            comparative_wins.append(
                (
                    priority,
                    n_lines,
                    {
                        "testp_index": idx,
                        "probid": str(row["probid"]),
                        "subid": str(row["subid"]),
                        "num_lines": n_lines,
                        "pseudocode": row["pseudocode"],
                        "gold_code": row["gold_code"],
                        "sft": {
                            "compiled": s_item["compiled"],
                            "pass_all": s_item["pass_all"],
                            "passed_cases": s_item["passed_cases"],
                            "total_cases": s_item["total_cases"],
                            "error_category": s_item["error_category"],
                            "diagnostic_msg": s_item["diagnostic_msg"],
                            "err_lines": s_item["err_lines"],
                            "stderr_excerpt": s_item["stderr_excerpt"],
                            "generated_code": s_item["generated_code"],
                        },
                        "rl_boolean_success": {
                            "compiled": bs_item["compiled"],
                            "pass_all": bs_item["pass_all"],
                            "passed_cases": bs_item["passed_cases"],
                            "total_cases": bs_item["total_cases"],
                            "error_category": bs_item["error_category"],
                            "diagnostic_msg": bs_item["diagnostic_msg"],
                            "generated_code": bs_item["generated_code"],
                        },
                        "rl_boolean_compiler": {
                            "compiled": b_item["compiled"],
                            "pass_all": b_item["pass_all"],
                            "passed_cases": b_item["passed_cases"],
                            "total_cases": b_item["total_cases"],
                            "error_category": b_item["error_category"],
                            "diagnostic_msg": b_item["diagnostic_msg"],
                            "err_lines": b_item["err_lines"],
                            "first_failure_detail": b_item["first_failure_detail"],
                            "generated_code": b_item["generated_code"],
                        },
                        "rlsf": {
                            "compiled": r_item["compiled"],
                            "pass_all": r_item["pass_all"],
                            "passed_cases": r_item["passed_cases"],
                            "total_cases": r_item["total_cases"],
                            "error_category": r_item["error_category"],
                            "diagnostic_msg": r_item["diagnostic_msg"],
                            "generated_code": r_item["generated_code"],
                        },
                    },
                )
            )

        if (not r_item["pass_all"]) and r_item["compiled"] and r_item["passed_cases"] > 0:
            residual_failures.append(
                (
                    n_lines,
                    {
                        "testp_index": idx,
                        "probid": str(row["probid"]),
                        "subid": str(row["subid"]),
                        "num_lines": n_lines,
                        "pseudocode": row["pseudocode"],
                        "gold_code": row["gold_code"],
                        "rlsf_failure": {
                            "compiled": r_item["compiled"],
                            "passed_cases": r_item["passed_cases"],
                            "total_cases": r_item["total_cases"],
                            "error_category": r_item["error_category"],
                            "diagnostic_msg": r_item["diagnostic_msg"],
                            "first_failure_detail": r_item["first_failure_detail"],
                            "generated_code": r_item["generated_code"],
                        },
                    },
                )
            )

    if len(comparative_wins) < 3:
        for idx, row in enumerate(test_rows):
            s_item = sft_list[idx]
            b_item = bool_list[idx]
            bs_item = bool_succ_list[idx]
            r_item = rlsf_list[idx]
            if r_item["pass_all"] and (not s_item["pass_all"] or not b_item["pass_all"]):
                if any(c[2]["testp_index"] == idx for c in comparative_wins):
                    continue
                comparative_wins.append(
                    (
                        2,
                        int(row.get("num_lines", 20)),
                        {
                            "testp_index": idx,
                            "probid": str(row["probid"]),
                            "subid": str(row["subid"]),
                            "num_lines": int(row.get("num_lines", 20)),
                            "pseudocode": row["pseudocode"],
                            "gold_code": row["gold_code"],
                            "sft": s_item,
                            "rl_boolean_success": bs_item,
                            "rl_boolean_compiler": b_item,
                            "rlsf": r_item,
                        },
                    )
                )
                if len(comparative_wins) >= 5:
                    break

    comparative_wins.sort(key=lambda x: (x[0], x[1]))
    residual_failures.sort(key=lambda x: x[0])

    seen_probs: set[str] = set()
    picked_wins = []
    for _, _, item in comparative_wins:
        if item["probid"] not in seen_probs:
            seen_probs.add(item["probid"])
            picked_wins.append(item)
        if len(picked_wins) >= 4:
            break
    if len(picked_wins) < 3:
        picked_wins = [x[2] for x in comparative_wins[:3]]

    if len(picked_wins) < 3:
        raise RuntimeError(f"未能从全量TESTP中选出至少3个真实对比案例，当前数量: {len(picked_wins)}")

    return {
        "comparative_three_method_cases": picked_wins[:3],
        "additional_comparative_cases": picked_wins[3:],
        "rlsf_residual_boundary_cases": [x[1] for x in residual_failures[:2]],
    }


def char_offset_to_line_no(text: str, start_char: int) -> int:
    if start_char <= 0:
        return 1
    return text[: min(len(text), start_char)].count("\n") + 1


@torch.no_grad()
def extract_single_token_credit_and_attention_trace(
    rlsf_policy: torch.nn.Module,
    ref_policy: torch.nn.Module,
    vhead_state: dict,
    tokenizer,
    reasoner: ParallelCppReasoner,
    row: dict,
    test_suite: list[dict],
    response_code: str,
    trace_label: str,
    kl_coef: float = 0.08,
    rlsf_gamma: float = 0.92,
    rlsf_eos_bonus: float = 0.65,
    bool_gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> dict:
    # 在真实样本上提取BPE词元序列与R_t符号奖励与GAE优势值A_t及末层注意力权重矩阵
    prompt_text = row["prompt"]
    p_ids = tokenizer(prompt_text, add_special_tokens=True, truncation=True, max_length=768)["input_ids"]
    r_ids, r_offs = tokenize_response_with_offsets(tokenizer, response_code, max_resp_tokens=320)

    fb_list, exec_list, _ = reasoner.evaluate_batch(
        [response_code], [r_offs], [test_suite], parallel_popen=False, boolean_mode="compiler"
    )
    fb = fb_list[0]
    ex = exec_list[0]

    lp = len(p_ids)
    lr = len(r_ids)
    full_ids = torch.tensor([p_ids + r_ids], dtype=torch.long, device="cuda:0")
    attn_mask = torch.ones_like(full_ids)

    pol_out = rlsf_policy(
        input_ids=full_ids,
        attention_mask=attn_mask,
        output_attentions=True,
        output_hidden_states=True,
        use_cache=False,
    )
    ref_out = ref_policy(
        input_ids=full_ids,
        attention_mask=attn_mask,
        output_attentions=False,
        output_hidden_states=False,
        use_cache=False,
    )

    if not pol_out.attentions or pol_out.attentions[-1] is None:
        raise RuntimeError("eager注意力模式下未能提取末层注意力张量")

    target_ids = full_ids[0, lp : lp + lr]
    pol_slice = pol_out.logits[0, lp - 1 : lp - 1 + lr, :].float()
    ref_slice = ref_out.logits[0, lp - 1 : lp - 1 + lr, :].float()

    pol_lp = -F.cross_entropy(pol_slice, target_ids, reduction="none")
    ref_lp = -F.cross_entropy(ref_slice, target_ids, reduction="none")
    kl_t = pol_lp - ref_lp

    last_h = pol_out.hidden_states[-1][0, lp - 1 : lp - 1 + lr, :].float()
    hidden_dim = last_h.size(-1)
    v_linear = torch.nn.Linear(hidden_dim, 1, device="cuda:0", dtype=torch.float32)
    if "summary.weight" in vhead_state:
        v_linear.weight.data.copy_(vhead_state["summary.weight"].to("cuda:0", dtype=torch.float32))
        v_linear.bias.data.copy_(vhead_state["summary.bias"].to("cuda:0", dtype=torch.float32))
    else:
        torch.nn.init.zeros_(v_linear.weight)
        torch.nn.init.zeros_(v_linear.bias)
    values_t = v_linear(last_h).squeeze(-1)

    tok_r_t = torch.tensor(fb.token_rewards, dtype=torch.float32, device="cuda:0")
    ext_rlsf = (1.0 - rlsf_gamma) * tok_r_t
    ext_rlsf[-1] = ext_rlsf[-1] + rlsf_eos_bonus * tok_r_t[-1]
    tot_rlsf = ext_rlsf - kl_coef * kl_t

    adv_rlsf = torch.zeros(lr, dtype=torch.float32, device="cuda:0")
    last_gae = 0.0
    for t in range(lr - 1, -1, -1):
        nxt_v = float(values_t[t + 1].item()) if (t + 1) < lr else 0.0
        delta = float(tot_rlsf[t].item()) + rlsf_gamma * nxt_v - float(values_t[t].item())
        last_gae = delta + rlsf_gamma * gae_lambda * last_gae
        adv_rlsf[t] = last_gae

    ext_bool = torch.zeros(lr, dtype=torch.float32, device="cuda:0")
    ext_bool[-1] = float(fb.scalar_boolean_reward)
    tot_bool = ext_bool - kl_coef * kl_t
    adv_bool = torch.zeros(lr, dtype=torch.float32, device="cuda:0")
    last_b = 0.0
    for t in range(lr - 1, -1, -1):
        nxt_v = float(values_t[t + 1].item()) if (t + 1) < lr else 0.0
        delta = float(tot_bool[t].item()) + bool_gamma * nxt_v - float(values_t[t].item())
        last_b = delta + bool_gamma * gae_lambda * last_b
        adv_bool[t] = last_b

    adv_rlsf_z = (adv_rlsf - adv_rlsf.mean()) / (adv_rlsf.std().clamp(min=1e-6))
    adv_bool_z = (adv_bool - adv_bool.mean()) / (adv_bool.std().clamp(min=1e-6))

    # 末层全头平均注意力矩阵：提取响应词元对响应前缀词元与提示词元的注意力权重分布
    last_attn_avg = pol_out.attentions[-1][0].float().mean(dim=0)
    resp_to_resp_attn = last_attn_avg[lp : lp + lr, lp : lp + lr]
    resp_to_prompt_mass = last_attn_avg[lp : lp + lr, :lp].sum(dim=-1)
    incoming_from_future = resp_to_resp_attn.sum(dim=0)

    n_chars = len(response_code)
    char_err = [False] * n_chars
    for s, e in fb.error_spans:
        for c in range(max(0, s), min(n_chars, e)):
            char_err[c] = True

    bpe_raw_tokens = tokenizer.convert_ids_to_tokens(r_ids)
    tokens_table = []
    for idx, (tid, bpe_tok, (cs, ce)) in enumerate(zip(r_ids, bpe_raw_tokens, r_offs)):
        if ce > cs:
            piece = response_code[cs:ce]
            err_c = sum(1 for c in range(cs, min(ce, n_chars)) if char_err[c])
            is_boundary = 0 < err_c < (ce - cs)
            is_err_tok = (err_c * 2) > (ce - cs)
            line_no = char_offset_to_line_no(response_code, cs)
        else:
            piece = "<EOS>"
            is_boundary = False
            is_err_tok = not fb.is_valid
            line_no = max(1, len(response_code.splitlines()))

        tokens_table.append(
            {
                "t": idx,
                "token_id": int(tid),
                "bpe_token": str(bpe_tok),
                "surface_piece": piece,
                "char_span": [cs, ce],
                "cpp_line": line_no,
                "is_error_token": bool(is_err_tok),
                "is_bpe_boundary_crossing": bool(is_boundary),
                "R_t": round(float(fb.token_rewards[idx]), 4),
                "ext_reward_t": round(float(ext_rlsf[idx].item()), 5),
                "V_t": round(float(values_t[idx].item()), 5),
                "kl_t": round(float(kl_t[idx].item()), 5),
                "A_t_rlsf_raw": round(float(adv_rlsf[idx].item()), 5),
                "A_t_rlsf_norm": round(float(adv_rlsf_z[idx].item()), 4),
                "A_t_boolean_raw": round(float(adv_bool[idx].item()), 5),
                "A_t_boolean_norm": round(float(adv_bool_z[idx].item()), 4),
                "attn_to_prompt_sum": round(float(resp_to_prompt_mass[idx].item()), 4),
                "attn_received_in_response": round(float(incoming_from_future[idx].item()), 4),
            }
        )

    # 提取包含报错词元或核心逻辑的紧凑子窗口供热力图清晰排版
    err_indices = [x["t"] for x in tokens_table if x["is_error_token"] and x["surface_piece"] != "<EOS>"]
    if err_indices:
        center = err_indices[0]
        w_start = max(0, center - 12)
        w_end = min(lr, w_start + 32)
    else:
        w_start = 0
        w_end = min(lr, 32)

    sub_attn = resp_to_resp_attn[w_start:w_end, w_start:w_end].detach().cpu().tolist()
    sub_attn_rounded = [[round(float(v), 4) for v in row_v] for row_v in sub_attn]

    return {
        "trace_label": trace_label,
        "probid": str(row["probid"]),
        "subid": str(row["subid"]),
        "pseudocode": row["pseudocode"],
        "evaluated_cpp_code": response_code,
        "compiled": fb.is_valid,
        "pass_all": fb.is_correct,
        "passed_cases": fb.passed_cases,
        "total_cases": fb.total_cases,
        "error_category": fb.error_category,
        "diagnostic_msg": fb.diagnostic_msg,
        "compiler_error_lines": ex["err_lines"],
        "stderr_excerpt": ex["stderr_excerpt"],
        "num_response_tokens": lr,
        "boundary_crossing_tokens": fb.boundary_crossing_tokens,
        "tokens": tokens_table,
        "heatmap_focus_window": {
            "token_start": w_start,
            "token_end": w_end,
            "window_tokens": tokens_table[w_start:w_end],
            "last_layer_resp_to_resp_attention_matrix": sub_attn_rounded,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--tmp-root", type=str, default=TMP_ROOT_DEFAULT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_all = time.perf_counter()
    gpu_info = enforce_single_gpu_and_tmpdir(tmp_root=args.tmp_root)
    set_global_seed(args.seed)

    root = Path(args.root)
    results_dir = root / "results"
    spoc_dir = root / "data" / "spoc"
    test_rows = load_jsonl(spoc_dir / "testp_full.jsonl")

    exp1_json_path = results_dir / "spoc_deepseek_results.json"
    exp2_json_path = results_dir / "spoc_codegemma_results.json"
    exp3_json_path = results_dir / "python_and_latency_results.json"
    out_exp4_json = results_dir / "code_diagnostics.json"
    out_master_json = results_dir / "code_summary.json"

    if not exp1_json_path.exists():
        raise FileNotFoundError(f"缺少第一组实验输出文件: {exp1_json_path}")

    exp1_data = json.loads(exp1_json_path.read_text(encoding="utf-8"))
    exp1_preds_path = Path(exp1_data["predictions_cache_path"])
    exp1_preds = json.loads(exp1_preds_path.read_text(encoding="utf-8"))

    spoc_deepseek_taxonomy = {}
    for cfg_key in ("zero_shot", "sft", "rl_boolean_success", "rl_boolean_compiler", "rlsf"):
        spoc_deepseek_taxonomy[cfg_key] = summarize_error_taxonomy(exp1_preds[cfg_key], len(test_rows))

    spoc_second_model_taxonomy = {}
    exp2_data = None
    if exp2_json_path.exists():
        exp2_data = json.loads(exp2_json_path.read_text(encoding="utf-8"))
        exp2_preds_path = Path(exp2_data["predictions_cache_path"])
        if exp2_preds_path.exists():
            exp2_preds = json.loads(exp2_preds_path.read_text(encoding="utf-8"))
            for cfg_key in ("zero_shot", "sft", "rl_boolean_compiler", "rlsf"):
                if cfg_key in exp2_preds:
                    spoc_second_model_taxonomy[cfg_key] = summarize_error_taxonomy(
                        exp2_preds[cfg_key], len(test_rows)
                    )

    mbpp_taxonomy = {}
    exp3_data = None
    if exp3_json_path.exists():
        exp3_data = json.loads(exp3_json_path.read_text(encoding="utf-8"))
        for cfg_key, m_obj in exp3_data["cross_language_mbpp_257"]["metrics"].items():
            mbpp_taxonomy[cfg_key] = m_obj["error_taxonomy"]

    case_studies = select_cpp_case_studies(test_rows, exp1_preds)

    # 加载RLSF训练后策略与SFT参考策略并开启eager注意力机制提取真实词元轨迹
    model_path = exp1_data["model_path"]
    ckpt_dir = Path(exp1_data["checkpoint_dir"])
    sft_ckpt = str(ckpt_dir / "sft_lora")
    rlsf_ckpt = str(ckpt_dir / "rlsf_lora")
    vhead_pt = ckpt_dir / "rlsf_vhead.pt"
    vhead_state = torch.load(vhead_pt, map_location="cpu") if vhead_pt.exists() else {}

    tokenizer = load_fast_tokenizer(model_path)
    rlsf_policy = load_code_eval_policy_from_ckpts(
        model_path, tokenizer, sft_ckpt, rlsf_ckpt, attn_implementation="eager"
    )
    ref_policy = load_code_eval_policy_from_ckpts(
        model_path, tokenizer, sft_ckpt, "", attn_implementation="eager"
    )
    reasoner = ParallelCppReasoner(
        tmp_root=args.tmp_root,
        reward_scale="0_1_plus_r",
        boundary_mode="majority_overlap",
        compile_timeout_sec=8.0,
        run_timeout_sec=0.30,
        max_workers=8,
        opt_flag="-O2",
    )

    # 轨迹样本1：选取对比案例1中SFT产生的真实局部报错代码，由RLSF模型与编译器联合打分展示局部负优势定位
    case0 = case_studies["comparative_three_method_cases"][0]
    idx0 = int(case0["testp_index"])
    row0 = test_rows[idx0]
    suite0 = load_spoc_testcases_strict(row0["testcase_file"], spoc_dir, row0["probid"], max_cases=None)

    trace_err = extract_single_token_credit_and_attention_trace(
        rlsf_policy=rlsf_policy,
        ref_policy=ref_policy,
        vhead_state=vhead_state,
        tokenizer=tokenizer,
        reasoner=reasoner,
        row=row0,
        test_suite=suite0,
        response_code=case0["sft"]["generated_code"],
        trace_label="localized_compiler_error_trajectory",
    )

    # 轨迹样本2：同一道题上RLSF生成的全通过正确C++代码轨迹，对比R_t=2.0与正优势分布
    trace_pass = extract_single_token_credit_and_attention_trace(
        rlsf_policy=rlsf_policy,
        ref_policy=ref_policy,
        vhead_state=vhead_state,
        tokenizer=tokenizer,
        reasoner=reasoner,
        row=row0,
        test_suite=suite0,
        response_code=case0["rlsf"]["generated_code"],
        trace_label="repaired_full_pass_trajectory_same_problem",
    )

    # 轨迹样本3：选取另一道含部分测试通过或未声明标识符错误的真实样本轨迹
    traces = [trace_err, trace_pass]
    if case_studies["rlsf_residual_boundary_cases"]:
        res_case = case_studies["rlsf_residual_boundary_cases"][0]
        r_idx = int(res_case["testp_index"])
        r_row = test_rows[r_idx]
        r_suite = load_spoc_testcases_strict(r_row["testcase_file"], spoc_dir, r_row["probid"], max_cases=None)
        trace_partial = extract_single_token_credit_and_attention_trace(
            rlsf_policy=rlsf_policy,
            ref_policy=ref_policy,
            vhead_state=vhead_state,
            tokenizer=tokenizer,
            reasoner=reasoner,
            row=r_row,
            test_suite=r_suite,
            response_code=res_case["rlsf_failure"]["generated_code"],
            trace_label="compiled_partial_testcase_pass_trajectory",
        )
        traces.append(trace_partial)

    del rlsf_policy
    del ref_policy
    free_cuda()

    exp4_payload = {
        "experiment": "Exp4_Code_Error_Taxonomy_CaseStudies_And_Token_Attention_Traces",
        "gpu_guard": gpu_info,
        "peak_gpu_memory": get_gpu_memory_stats(),
        "wall_sec": round(time.perf_counter() - t_all, 2),
        "spoc_testp_1778_error_taxonomy_deepseek_1_3b": spoc_deepseek_taxonomy,
        "spoc_testp_1778_error_taxonomy_second_model": {
            "model": exp2_data["model"] if exp2_data else "",
            "taxonomy": spoc_second_model_taxonomy,
        },
        "mbpp_257_error_taxonomy_deepseek_1_3b": mbpp_taxonomy,
        "cpp_case_studies": case_studies,
        "token_credit_and_attention_traces": traces,
    }
    out_exp4_json.write_text(json.dumps(exp4_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    master_summary = {
        "gpu_device": gpu_info["device_name"],
        "cuda_visible_devices": "0",
        "tmpdir": args.tmp_root,
        "result_files": {
            "exp1_spoc_deepseek_full1778": str(exp1_json_path),
            "exp2_spoc_second_model_full1778": str(exp2_json_path) if exp2_data else "",
            "exp3_popen_and_python_ext": str(exp3_json_path) if exp3_data else "",
            "exp4_errors_and_traces": str(out_exp4_json),
        },
        "exp1_headline_spoc_deepseek_1778": exp1_data["metrics"],
        "exp2_headline_spoc_second_model_1778": exp2_data["metrics"] if exp2_data else {},
        "exp2_second_model_name": exp2_data["model"] if exp2_data else "",
        "exp3_headline_gpp_popen_scaling": exp3_data["gpp_popen_concurrency_benchmark"] if exp3_data else {},
        "exp3_headline_mbpp_257": exp3_data["cross_language_mbpp_257"]["metrics"] if exp3_data else {},
        "exp3_headline_humaneval_164": exp3_data["cross_language_humaneval_164"]["metrics"] if exp3_data else {},
        "exp3_headline_reward_scales": {
            k: v["mbpp_metrics"]
            for k, v in (exp3_data["token_reward_scale_ablation"]["variants"].items() if exp3_data else [])
        },
        "exp4_headline_error_taxonomy_deepseek_1778": spoc_deepseek_taxonomy,
    }
    out_master_json.write_text(json.dumps(master_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Exp4] Saved error taxonomy & traces to {out_exp4_json} and master summary to {out_master_json}", flush=True)


if __name__ == "__main__":
    main()
