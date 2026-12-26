import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import re
import sys
import time
from typing import Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from math_chem_utils import (
    PPOTrainConfig,
    SFTTrainConfig,
    enforce_single_gpu_runtime,
    free_gpu_memory,
    generate_responses_batched,
    load_causal_lm,
    load_fast_tokenizer,
    load_jsonl_records,
    load_merged_bf16_for_fast_eval,
    load_policy_with_value_head_and_ref,
    load_sft_model_for_eval,
    read_gpu_mem_gb,
    set_reproducible_seed,
    train_ppo_symbolic_memopt,
    train_sft_lora_memopt,
)
from game24_tot import (
    COT_PROMPT,
    STANDARD_IO_PROMPT,
    VALUE_PROMPT,
    build_game24_training_data,
    build_propose_prompt,
)
from symbolic_reasoners import (
    Game24SymbolicReasoner,
    eval_sympy_rational,
    parse_rational_str,
    verify_game24_equation,
)

BINARY_OP_LHS_RE = re.compile(
    r"^\s*(-?\d+(?:/\d+)?(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:/\d+)?(?:\.\d+)?)\s*$"
)
STEP_LINE_RE = re.compile(r"^([^=\n]+)=([^(\n]+)(?:\(\s*left:\s*([^)\n]*)\))?")


def parse_binary_lhs(lhs_text: str) -> Optional[tuple[Fraction, str, Fraction]]:
    # 解析包含整数或分数或负数的二元算术左端表达式避免分数斜杠被误切分
    cleaned = lhs_text.replace("×", "*").replace("÷", "/").strip()
    m = BINARY_OP_LHS_RE.match(cleaned)
    if m is None:
        return None
    f1 = parse_rational_str(m.group(1))
    op = m.group(2)
    f2 = parse_rational_str(m.group(3))
    if f1 is None or f2 is None:
        return None
    return f1, op, f2


def audit_single_tot_step(current_numbers_str: str, raw_line: str) -> dict:
    # 使用SymPy有理数求值与多重集守恒规则审计单步ToT候选推导并返回详细诊断标签
    stripped = raw_line.strip()
    if not stripped:
        return {"valid_format": False, "valid_symbolic": False, "category": "empty_line", "next_nums": None}

    m = STEP_LINE_RE.match(stripped)
    if m is None or "left:" not in stripped or ")" not in stripped:
        return {"valid_format": False, "valid_symbolic": False, "category": "format_error", "next_nums": None}

    lhs_text = m.group(1).strip()
    rhs_text = m.group(2).strip()
    left_text = (m.group(3) or "").strip()

    left_toks = left_text.split()
    if not left_toks:
        return {"valid_format": False, "valid_symbolic": False, "category": "missing_left_numbers", "next_nums": None}
    left_fracs: list[Fraction] = []
    for t in left_toks:
        fr = parse_rational_str(t)
        if fr is None:
            return {"valid_format": False, "valid_symbolic": False, "category": "invalid_left_token", "next_nums": None}
        left_fracs.append(fr)
    next_nums_str = " ".join(left_toks)

    avail_fracs: list[Fraction] = []
    for t in current_numbers_str.strip().split():
        fr = parse_rational_str(t)
        if fr is not None:
            avail_fracs.append(fr)
    avail_counter = Counter(avail_fracs)

    op_parsed = parse_binary_lhs(lhs_text)
    if op_parsed is None:
        return {
            "valid_format": True,
            "valid_symbolic": False,
            "category": "equation_arithmetic_error",
            "next_nums": next_nums_str,
        }

    f1, op, f2 = op_parsed
    used_counter: Counter = Counter()
    used_counter[f1] += 1
    used_counter[f2] += 1
    for k, cnt in used_counter.items():
        if cnt > avail_counter[k]:
            return {
                "valid_format": True,
                "valid_symbolic": False,
                "category": "left_number_reuse_or_omission",
                "next_nums": next_nums_str,
            }

    val, status = eval_sympy_rational(f"({f1}) {op} ({f2})")
    rhs_fr = parse_rational_str(rhs_text)
    if status != "ok" or val is None or rhs_fr is None or abs(float(val) - float(rhs_fr)) > 1e-2:
        return {
            "valid_format": True,
            "valid_symbolic": False,
            "category": "equation_arithmetic_error",
            "next_nums": next_nums_str,
        }

    expected_rem: list[Fraction] = []
    rem_counter = avail_counter.copy()
    for k, cnt in used_counter.items():
        rem_counter[k] -= cnt
    for k, cnt in rem_counter.items():
        for _ in range(max(0, cnt)):
            expected_rem.append(k)
    expected_rem.append(val)

    if len(left_fracs) != len(expected_rem):
        return {
            "valid_format": True,
            "valid_symbolic": False,
            "category": "left_number_reuse_or_omission",
            "next_nums": next_nums_str,
        }

    unmatched = list(expected_rem)
    for lf in left_fracs:
        hit_idx = next((idx for idx, ef in enumerate(unmatched) if abs(float(ef) - float(lf)) <= 1e-2), None)
        if hit_idx is None:
            return {
                "valid_format": True,
                "valid_symbolic": False,
                "category": "left_number_reuse_or_omission",
                "next_nums": next_nums_str,
            }
        unmatched.pop(hit_idx)

    return {
        "valid_format": True,
        "valid_symbolic": True,
        "category": "valid_step",
        "next_nums": next_nums_str,
    }


def reconstruct_expression_robust(puzzle_str: str, step_lines: list[str]) -> Optional[str]:
    # 将3步有理数算术推导精确还原为带括号终局表达式并接受SymPy检验
    pool: list[tuple[Fraction, str]] = []
    for x in puzzle_str.strip().split():
        fr = parse_rational_str(x)
        if fr is None:
            return None
        pool.append((fr, x))

    for line in step_lines:
        if "=" not in line:
            return None
        lhs = line.split("=")[0].strip()
        rhs_part = line.split("=")[1].split("(")[0].strip()
        rhs_fr = parse_rational_str(rhs_part)
        if rhs_fr is None:
            return None

        op_parsed = parse_binary_lhs(lhs)
        if op_parsed is None:
            return None
        f1, op, f2 = op_parsed
        val, status = eval_sympy_rational(f"({f1}) {op} ({f2})")
        if status != "ok" or val is None or abs(float(val) - float(rhs_fr)) > 1e-2:
            return None

        idx1 = next((k for k, (v, _) in enumerate(pool) if abs(float(v) - float(f1)) <= 1e-2), None)
        if idx1 is None:
            return None
        _, expr1 = pool.pop(idx1)

        idx2 = next((k for k, (v, _) in enumerate(pool) if abs(float(v) - float(f2)) <= 1e-2), None)
        if idx2 is None:
            return None
        _, expr2 = pool.pop(idx2)

        pool.append((val, f"({expr1} {op} {expr2})"))

    if len(pool) == 1 and pool[0][0] == Fraction(24, 1):
        return f"{pool[0][1]} = 24"
    return None


@torch.no_grad()
def score_tot_states_cached(
    model: torch.nn.Module,
    tokenizer,
    states_list: list[str],
    batch_size: int = 32,
    value_cache: Optional[dict[str, float]] = None,
) -> list[float]:
    if not states_list:
        return []
    if value_cache is None:
        value_cache = {}

    missing = sorted({s for s in states_list if s not in value_cache})
    if missing:
        prompts = [VALUE_PROMPT.format(input=s) for s in missing]
        stop_list = ["\nsure", "\nimpossible", "\nlikely", "sure\n", "impossible\n", "likely\n", "\n\n", "Input:"]
        for start in range(0, len(prompts), batch_size):
            sub_p = prompts[start : start + batch_size]
            sub_s = missing[start : start + batch_size]
            outs = generate_responses_batched(
                model=model,
                tokenizer=tokenizer,
                prompts=sub_p,
                max_new_tokens=48,
                do_sample=False,
                stop_strings=stop_list,
            )
            for text, st in zip(outs, sub_s):
                low = text.lower()
                if st.strip() == "24":
                    sc = 100.0
                elif "sure" in low:
                    sc = 20.0
                elif "impossible" in low:
                    sc = 0.001
                elif "likely" in low:
                    sc = 1.0
                else:
                    sc = 0.5
                value_cache[st] = sc

    return [value_cache[s] for s in states_list]


@torch.no_grad()
def evaluate_game24_tot_configurable(
    model: torch.nn.Module,
    tokenizer,
    test_puzzles: list[str],
    beam_width: int = 5,
    propose_batch_size: int = 32,
    symbolic_filter: bool = False,
    capture_tree_puzzles: Optional[set[str]] = None,
    shared_value_cache: Optional[dict[str, float]] = None,
    shared_propose_cache: Optional[dict[str, str]] = None,
) -> dict:
    # 执行三步ToT宽度优先束搜索并支持推理期多步SymPy符号过滤与搜索树轨迹捕获
    t0 = time.perf_counter()
    beams: list[list[tuple[str, list[str]]]] = [[(puz, [])] for puz in test_puzzles]
    local_value_cache: dict[str, float] = {} if shared_value_cache is None else shared_value_cache
    local_propose_cache: dict[str, str] = {} if shared_propose_cache is None else shared_propose_cache
    capture_set = capture_tree_puzzles or set()
    captured_trees: dict[str, list[dict]] = {p: [] for p in capture_set}

    step_error_counts: Counter = Counter()
    per_puzzle_step_errors: list[Counter] = [Counter() for _ in test_puzzles]
    per_puzzle_had_valid_step_pruned: list[bool] = [False for _ in test_puzzles]
    total_proposed_lines = 0
    filtered_out_symbolic_steps = 0
    sympy_filter_sec = 0.0
    visited_value_states: set[str] = set()

    for depth in range(3):
        flat_meta: list[tuple[int, str, list[str]]] = []
        for p_idx, node_list in enumerate(beams):
            for cur_nums, hist in node_list:
                flat_meta.append((p_idx, cur_nums, hist))

        missing_states = sorted({cur_nums for _, cur_nums, _ in flat_meta if cur_nums not in local_propose_cache})
        if missing_states:
            missing_prompts = [build_propose_prompt(st) for st in missing_states]
            for s in range(0, len(missing_prompts), propose_batch_size):
                sub_p = missing_prompts[s : s + propose_batch_size]
                sub_st = missing_states[s : s + propose_batch_size]
                outs = generate_responses_batched(
                    model=model,
                    tokenizer=tokenizer,
                    prompts=sub_p,
                    max_new_tokens=96,
                    do_sample=False,
                    stop_strings=["Input:", "\n\n"],
                )
                for st_key, out_txt in zip(sub_st, outs):
                    local_propose_cache[st_key] = out_txt

        flat_outputs = [local_propose_cache[cur_nums] for _, cur_nums, _ in flat_meta]

        per_puzzle_cands: list[list[tuple[str, list[str], dict]]] = [[] for _ in test_puzzles]
        seen_per_puzzle: list[set[str]] = [set() for _ in test_puzzles]

        for (p_idx, cur_nums, hist), out_text in zip(flat_meta, flat_outputs):
            puz_str = test_puzzles[p_idx]
            nonempty_lines = [ln.strip() for ln in out_text.splitlines() if ln.strip()]
            if not nonempty_lines:
                step_error_counts["format_or_empty_failure"] += 1
                per_puzzle_step_errors[p_idx]["format_or_empty_failure"] += 1

            for ln in nonempty_lines:
                total_proposed_lines += 1
                ts0 = time.perf_counter()
                audit = audit_single_tot_step(cur_nums, ln)
                sympy_filter_sec += time.perf_counter() - ts0

                cat = audit["category"]
                step_error_counts[cat] += 1
                per_puzzle_step_errors[p_idx][cat] += 1

                if not audit["valid_format"] or audit["next_nums"] is None:
                    continue
                next_nums = audit["next_nums"]
                expected_cnt = 4 - (depth + 1)
                if len(next_nums.split()) != expected_cnt:
                    step_error_counts["left_number_reuse_or_omission"] += 1
                    per_puzzle_step_errors[p_idx]["left_number_reuse_or_omission"] += 1
                    continue

                if symbolic_filter and not audit["valid_symbolic"]:
                    filtered_out_symbolic_steps += 1
                    if puz_str in captured_trees:
                        captured_trees[puz_str].append(
                            {
                                "depth": depth,
                                "parent_state": cur_nums,
                                "step_text": ln,
                                "next_state": next_nums,
                                "valid_symbolic": False,
                                "error_category": cat,
                                "value_score": None,
                                "kept_in_beam": False,
                                "filtered_by_sympy": True,
                            }
                        )
                    continue

                sig = " | ".join(hist + [ln])
                if sig not in seen_per_puzzle[p_idx]:
                    seen_per_puzzle[p_idx].add(sig)
                    per_puzzle_cands[p_idx].append((next_nums, hist + [ln], audit))

        if depth < 2:
            val_states: list[str] = []
            val_map: list[tuple[int, int]] = []
            for p_idx, cands in enumerate(per_puzzle_cands):
                for c_idx, (n_nums, _, _) in enumerate(cands):
                    val_states.append(n_nums)
                    visited_value_states.add(n_nums)
                    val_map.append((p_idx, c_idx))

            val_scores = score_tot_states_cached(
                model, tokenizer, val_states, batch_size=propose_batch_size, value_cache=local_value_cache
            )
            scored_buckets: list[list[tuple[float, str, list[str], dict]]] = [[] for _ in test_puzzles]
            for (p_idx, c_idx), sc in zip(val_map, val_scores):
                n_nums, n_hist, aud = per_puzzle_cands[p_idx][c_idx]
                scored_buckets[p_idx].append((sc, n_nums, n_hist, aud))

            new_beams: list[list[tuple[str, list[str]]]] = []
            for p_idx in range(len(test_puzzles)):
                puz_str = test_puzzles[p_idx]
                ranked = sorted(scored_buckets[p_idx], key=lambda x: x[0], reverse=True)
                kept = ranked[:beam_width]
                dropped = ranked[beam_width:]
                if any(item[3]["valid_symbolic"] for item in dropped):
                    per_puzzle_had_valid_step_pruned[p_idx] = True

                if puz_str in captured_trees:
                    for rank_i, (sc, n_nums, n_hist, aud) in enumerate(ranked):
                        captured_trees[puz_str].append(
                            {
                                "depth": depth,
                                "parent_state": " -> ".join(n_hist[:-1]) if len(n_hist) > 1 else puz_str,
                                "step_text": n_hist[-1],
                                "next_state": n_nums,
                                "valid_symbolic": bool(aud["valid_symbolic"]),
                                "error_category": aud["category"],
                                "value_score": sc,
                                "kept_in_beam": rank_i < beam_width,
                                "filtered_by_sympy": False,
                            }
                        )
                new_beams.append([(n_nums, n_hist) for _, n_nums, n_hist, _ in kept])
            beams = new_beams
        else:
            final_beams: list[list[tuple[str, list[str]]]] = []
            for p_idx, cands in enumerate(per_puzzle_cands):
                puz_str = test_puzzles[p_idx]
                if puz_str in captured_trees:
                    for n_nums, n_hist, aud in cands:
                        expr_chk = reconstruct_expression_robust(puz_str, n_hist)
                        win_chk = expr_chk is not None and verify_game24_equation(puz_str.strip().split(), expr_chk)
                        captured_trees[puz_str].append(
                            {
                                "depth": depth,
                                "parent_state": " -> ".join(n_hist[:-1]),
                                "step_text": n_hist[-1],
                                "next_state": n_nums,
                                "valid_symbolic": bool(aud["valid_symbolic"]),
                                "error_category": aud["category"],
                                "value_score": 100.0 if win_chk else 0.0,
                                "kept_in_beam": win_chk,
                                "filtered_by_sympy": False,
                                "reconstructed_expression": expr_chk or "",
                            }
                        )
                final_beams.append([(n_nums, n_hist) for n_nums, n_hist, _ in cands])
            beams = final_beams

    solved_count = 0
    puzzle_taxonomy: Counter = Counter()
    solved_details: list[dict] = []

    for p_idx, (puz, final_cands) in enumerate(zip(test_puzzles, beams)):
        puz_nums = puz.strip().split()
        winning_expr = None
        winning_steps: list[str] = []
        has_all_valid_3step_wrong_target = False

        for _, hist in final_cands:
            expr = reconstruct_expression_robust(puz, hist)
            if expr is not None and verify_game24_equation(puz_nums, expr):
                winning_expr = expr
                winning_steps = hist
                break
            cur_s = puz
            ok_chain = True
            for st_ln in hist:
                a_res = audit_single_tot_step(cur_s, st_ln)
                if not a_res["valid_symbolic"] or a_res["next_nums"] is None:
                    ok_chain = False
                    break
                cur_s = a_res["next_nums"]
            if ok_chain and len(hist) == 3:
                has_all_valid_3step_wrong_target = True

        is_ok = winning_expr is not None
        if is_ok:
            solved_count += 1
            p_cat = "solved"
        else:
            p_errs = per_puzzle_step_errors[p_idx]
            if has_all_valid_3step_wrong_target or per_puzzle_had_valid_step_pruned[p_idx]:
                p_cat = "tot_beam_pruning_loss"
            elif p_errs["equation_arithmetic_error"] >= p_errs["left_number_reuse_or_omission"] and p_errs["equation_arithmetic_error"] > 0:
                p_cat = "equation_arithmetic_error"
            elif p_errs["left_number_reuse_or_omission"] > 0:
                p_cat = "left_number_reuse_or_omission"
            else:
                p_cat = "format_or_empty_failure"
        puzzle_taxonomy[p_cat] += 1

        solved_details.append(
            {
                "puzzle": puz,
                "solved": is_ok,
                "expression": winning_expr if winning_expr else "",
                "winning_steps": winning_steps,
                "failure_category": p_cat,
                "num_terminal_candidates": len(final_cands),
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    n_puz = len(test_puzzles)
    return {
        "num_puzzles": n_puz,
        "solved_count": solved_count,
        "success_rate_pct": round((solved_count * 100.0) / max(1, n_puz), 2),
        "symbolic_filter_enabled": symbolic_filter,
        "wall_sec": elapsed,
        "sympy_filter_overhead_sec": round(sympy_filter_sec, 4),
        "total_proposed_lines": total_proposed_lines,
        "filtered_out_symbolic_steps": filtered_out_symbolic_steps,
        "new_unique_value_states_evaluated": len(visited_value_states),
        "puzzle_level_taxonomy_counts": dict(puzzle_taxonomy),
        "step_level_taxonomy_counts": dict(step_error_counts),
        "captured_trees": captured_trees,
        "details": solved_details,
    }


@torch.no_grad()
def evaluate_game24_io_cot(
    model: torch.nn.Module,
    tokenizer,
    test_puzzles: list[str],
    mode: str = "io",
    batch_size: int = 32,
) -> dict:
    t0 = time.perf_counter()
    prompts = [
        (STANDARD_IO_PROMPT.format(input=p) if mode == "io" else COT_PROMPT.format(input=p))
        for p in test_puzzles
    ]
    max_toks = 32 if mode == "io" else 128
    outputs: list[str] = []
    for s in range(0, len(prompts), batch_size):
        outs = generate_responses_batched(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts[s : s + batch_size],
            max_new_tokens=max_toks,
            do_sample=False,
            stop_strings=["Input:"],
        )
        outputs.extend(outs)

    solved = 0
    for puz, out in zip(test_puzzles, outputs):
        if verify_game24_equation(puz.strip().split(), out):
            solved += 1
    n_puz = len(test_puzzles)
    return {
        "mode": mode,
        "num_puzzles": n_puz,
        "solved_count": solved,
        "success_rate_pct": round((solved * 100.0) / max(1, n_puz), 2),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


def resolve_game24_models(root_dir: Path, audit_json_path: str, second_model_override: str) -> list[dict]:
    # 解析gemma-2b-it与infra-data部署的第二个通用开源模型路径及精度配置
    models_out: list[dict] = []
    gemma_path = ""
    second_path = second_model_override.strip()
    second_label = ""

    manifest_file = root_dir / "experiments" / "model_manifest.json"
    if manifest_file.exists():
        m_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        for k, v in m_data.items():
            if "gemma-2b-it" in k.lower():
                cand = v.get("snapshot_path", "")
                if cand and Path(cand).exists():
                    gemma_path = cand

    if audit_json_path and Path(audit_json_path).exists():
        aud = json.loads(Path(audit_json_path).read_text(encoding="utf-8"))
        aud_str = json.dumps(aud)
        models_block = aud.get("models") or aud.get("pretrained_models") or aud.get("model_paths") or {}
        if isinstance(models_block, dict):
            for k, v in models_block.items():
                p_val = v if isinstance(v, str) else (v.get("path") or v.get("snapshot_path") or "")
                if not p_val or not Path(p_val).exists():
                    continue
                low_k = k.lower()
                if "gemma-2b-it" in low_k and not gemma_path:
                    gemma_path = p_val
                elif not second_path and any(
                    kw in low_k for kw in ("llama-2-7b", "llama2-7b", "mistral-7b", "qwen2.5-7b", "qwen2-7b", "gemma-7b", "qwen2.5-3b")
                ):
                    if "coder" not in low_k and "code" not in low_k:
                        second_path = p_val
                        second_label = k
        elif isinstance(models_block, list):
            for entry in models_block:
                if not isinstance(entry, dict):
                    continue
                k = str(entry.get("name") or entry.get("model_id") or "")
                p_val = str(entry.get("path") or entry.get("snapshot_path") or "")
                if not p_val or not Path(p_val).exists():
                    continue
                low_k = k.lower()
                if "gemma-2b-it" in low_k and not gemma_path:
                    gemma_path = p_val
                elif not second_path and any(
                    kw in low_k for kw in ("llama-2-7b", "llama2-7b", "mistral-7b", "qwen2.5-7b", "qwen2-7b", "gemma-7b", "qwen2.5-3b")
                ):
                    if "coder" not in low_k and "code" not in low_k:
                        second_path = p_val
                        second_label = k
        _ = aud_str

    search_roots = [
        root_dir / "models",
        root_dir / "models" / ".hf_cache" / "hub",
        root_dir / "models" / ".hf_cache",
        root_dir / "experiments" / ".hf_cache",
    ]
    if not gemma_path:
        for sr in search_roots:
            if not sr.exists():
                continue
            for cfg_f in sr.rglob("config.json"):
                p_str = str(cfg_f.parent)
                if "gemma-2b-it" in p_str.lower():
                    gemma_path = p_str
                    break
            if gemma_path:
                break

    if not second_path:
        priority_keywords = [
            "llama-2-7b-chat",
            "llama2-7b-chat",
            "mistral-7b-instruct",
            "mistral-7b-v0",
            "mistral-7b",
            "qwen2.5-7b-instruct",
            "qwen2.5-7b",
            "qwen2.5-3b-instruct",
        ]
        found_candidates: list[Path] = []
        for sr in search_roots:
            if sr.exists():
                found_candidates.extend(cfg_f.parent for cfg_f in sr.rglob("config.json"))
        for kw in priority_keywords:
            hit = next(
                (
                    p
                    for p in found_candidates
                    if kw in str(p).lower() and "coder" not in str(p).lower() and "codegemma" not in str(p).lower()
                ),
                None,
            )
            if hit is not None:
                second_path = str(hit)
                second_label = hit.name
                break

    if not gemma_path or not Path(gemma_path).exists():
        raise RuntimeError(f"未找到gemma-2b-it有效模型路径: {gemma_path!r}")
    if not second_path or not Path(second_path).exists():
        raise RuntimeError(f"未找到第二个通用开源模型有效路径: {second_path!r}")

    if not second_label:
        p_obj = Path(second_path)
        second_label = p_obj.parent.parent.name if p_obj.parent.name == "snapshots" else p_obj.name
    second_label = second_label.replace("models--", "").replace("--", "/")

    is_second_large = any(sz in second_label.lower() or sz in second_path.lower() for sz in ("7b", "8b", "6b", "13b"))
    models_out.append(
        {
            "key": "gemma_2b_it",
            "display_name": "google/gemma-2b-it",
            "model_path": gemma_path,
            "use_4bit": False,
            "ppo_steps": 45,
            "rollout_prompts": 6,
            "propose_batch_size": 64,
        }
    )
    models_out.append(
        {
            "key": "second_open_llm",
            "display_name": second_label,
            "model_path": second_path,
            "use_4bit": bool(is_second_large),
            "ppo_steps": 36 if is_second_large else 45,
            "rollout_prompts": 4 if is_second_large else 6,
            "propose_batch_size": 48 if is_second_large else 64,
        }
    )
    return models_out


def run_single_model_game24_suite(
    m_spec: dict,
    train_puzzles: list[str],
    std_puzzles: list[str],
    hard_puzzles: list[str],
    ckpt_dir: Path,
    seed: int,
) -> dict:
    m_key = m_spec["key"]
    m_name = m_spec["display_name"]
    m_path = m_spec["model_path"]
    use_4bit = m_spec["use_4bit"]
    ppo_steps = m_spec["ppo_steps"]
    eval_bs = m_spec["propose_batch_size"]

    model_ckpt_root = ckpt_dir / m_key
    model_ckpt_root.mkdir(parents=True, exist_ok=True)
    stage_cache_file = model_ckpt_root / "suite_completed_cache.json"
    if stage_cache_file.exists():
        print(f"[Game24-{m_key}] Loaded completed suite cache from {stage_cache_file}", flush=True)
        return json.loads(stage_cache_file.read_text(encoding="utf-8"))

    t_model0 = time.perf_counter()
    tokenizer = load_fast_tokenizer(m_path)
    sft_pairs, rl_items = build_game24_training_data(train_puzzles, seed=seed)
    tree_targets_std = set(std_puzzles[:15])
    tree_targets_hard = set(hard_puzzles[:15])

    print(
        f"[Game24-{m_key}] Model={m_name} use_4bit={use_4bit} sft_pairs={len(sft_pairs)} rl_items={len(rl_items)}",
        flush=True,
    )

    # 1. Zero-shot IO, CoT, ToT 及 ToT加推理期符号过滤
    zs_cache = model_ckpt_root / "stage1_zeroshot.json"
    if zs_cache.exists():
        zs_res = json.loads(zs_cache.read_text(encoding="utf-8"))
    else:
        zs_model = load_merged_bf16_for_fast_eval(
            m_path, tokenizer, prefer_4bit_when_low_vram=use_4bit
        )
        zs_vc: dict[str, float] = {}
        zs_pc: dict[str, str] = {}
        zs_res = {
            "std_io": evaluate_game24_io_cot(zs_model, tokenizer, std_puzzles, mode="io", batch_size=eval_bs),
            "std_cot": evaluate_game24_io_cot(zs_model, tokenizer, std_puzzles, mode="cot", batch_size=eval_bs),
            "std_tot_pure": evaluate_game24_tot_configurable(
                zs_model, tokenizer, std_puzzles, propose_batch_size=eval_bs, symbolic_filter=False,
                shared_value_cache=zs_vc, shared_propose_cache=zs_pc,
            ),
            "std_tot_symfilter": evaluate_game24_tot_configurable(
                zs_model, tokenizer, std_puzzles, propose_batch_size=eval_bs, symbolic_filter=True,
                shared_value_cache=zs_vc, shared_propose_cache=zs_pc,
            ),
            "hard_io": evaluate_game24_io_cot(zs_model, tokenizer, hard_puzzles, mode="io", batch_size=eval_bs),
            "hard_cot": evaluate_game24_io_cot(zs_model, tokenizer, hard_puzzles, mode="cot", batch_size=eval_bs),
            "hard_tot_pure": evaluate_game24_tot_configurable(
                zs_model, tokenizer, hard_puzzles, propose_batch_size=eval_bs, symbolic_filter=False,
                shared_value_cache=zs_vc, shared_propose_cache=zs_pc,
            ),
            "hard_tot_symfilter": evaluate_game24_tot_configurable(
                zs_model, tokenizer, hard_puzzles, propose_batch_size=eval_bs, symbolic_filter=True,
                shared_value_cache=zs_vc, shared_propose_cache=zs_pc,
            ),
        }
        del zs_model
        free_gpu_memory()
        zs_cache.write_text(json.dumps(zs_res, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Game24-{m_key}] ZS std: IO={zs_res['std_io']['solved_count']}/100 "
        f"CoT={zs_res['std_cot']['solved_count']}/100 ToT={zs_res['std_tot_pure']['solved_count']}/100 "
        f"ToT+Sym={zs_res['std_tot_symfilter']['solved_count']}/100",
        flush=True,
    )

    # 2. SFT 微调与合并bfloat16高速评测
    sft_ckpt = str(model_ckpt_root / "sft_lora")
    sft_cache = model_ckpt_root / "stage2_sft.json"
    if sft_cache.exists() and Path(sft_ckpt).exists():
        sft_res = json.loads(sft_cache.read_text(encoding="utf-8"))
    else:
        set_reproducible_seed(seed)
        sft_cfg = SFTTrainConfig(
            lora_r=16,
            lora_alpha=16,
            lora_dropout=0.05,
            learning_rate=1.2e-4,
            batch_size=8,
            micro_batch_size=4,
            epochs=2,
            max_seq_len=320,
            use_4bit=use_4bit,
        )
        t_s0 = time.perf_counter()
        sft_trained_m, sft_hist = train_sft_lora_memopt(m_path, tokenizer, sft_pairs, sft_ckpt, sft_cfg)
        sft_train_sec = round(time.perf_counter() - t_s0, 2)
        del sft_trained_m
        free_gpu_memory()

        sft_eval_m = load_merged_bf16_for_fast_eval(
            m_path, tokenizer, sft_adapter_dir=sft_ckpt, prefer_4bit_when_low_vram=use_4bit
        )
        sft_vc: dict[str, float] = {}
        sft_pc: dict[str, str] = {}
        sft_res = {
            "train_sec": sft_train_sec,
            "history": sft_hist,
            "std_tot_pure": evaluate_game24_tot_configurable(
                sft_eval_m, tokenizer, std_puzzles, propose_batch_size=eval_bs, symbolic_filter=False,
                shared_value_cache=sft_vc, shared_propose_cache=sft_pc,
            ),
            "std_tot_symfilter": evaluate_game24_tot_configurable(
                sft_eval_m, tokenizer, std_puzzles, propose_batch_size=eval_bs, symbolic_filter=True,
                shared_value_cache=sft_vc, shared_propose_cache=sft_pc,
            ),
            "hard_tot_pure": evaluate_game24_tot_configurable(
                sft_eval_m, tokenizer, hard_puzzles, propose_batch_size=eval_bs, symbolic_filter=False,
                shared_value_cache=sft_vc, shared_propose_cache=sft_pc,
            ),
            "hard_tot_symfilter": evaluate_game24_tot_configurable(
                sft_eval_m, tokenizer, hard_puzzles, propose_batch_size=eval_bs, symbolic_filter=True,
                shared_value_cache=sft_vc, shared_propose_cache=sft_pc,
            ),
        }
        del sft_eval_m
        free_gpu_memory()
        sft_cache.write_text(json.dumps(sft_res, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Game24-{m_key}] SFT std={sft_res['std_tot_pure']['solved_count']}/100 "
        f"std+Sym={sft_res['std_tot_symfilter']['solved_count']}/100 "
        f"hard={sft_res['hard_tot_pure']['solved_count']}/100",
        flush=True,
    )

    ppo_cfg = PPOTrainConfig(
        lora_r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        learning_rate=1.5e-5,
        kl_coef=0.12,
        rlsf_gamma=0.90,
        rlsf_eos_bonus=0.50,
        rlsf_length_norm=False,
        ppo_epochs=2,
        mini_batch_size=8,
        micro_batch_size=4,
        rollout_prompts_per_step=int(m_spec["rollout_prompts"]),
        num_return_sequences=4,
        total_ppo_steps=ppo_steps,
        max_new_tokens=104,
        temperature=0.70,
        top_p=0.90,
        use_4bit=use_4bit,
    )

    def _run_rl_variant(variant_tag: str, fb_mode: str, boundary_mode: str, capture_trees: bool) -> dict:
        v_cache_file = model_ckpt_root / f"stage_{variant_tag}.json"
        v_ckpt = str(model_ckpt_root / f"{variant_tag}_lora")
        vh_path = str(model_ckpt_root / f"{variant_tag}_vhead.pt")
        if v_cache_file.exists() and Path(v_ckpt).exists():
            return json.loads(v_cache_file.read_text(encoding="utf-8"))

        set_reproducible_seed(seed)
        reasoner = Game24SymbolicReasoner(reward_scale="0_1_plus_r", boundary_mode=boundary_mode)
        lat_list: list[float] = []

        def _fb_fn(items, resps, offs):
            out_fb = []
            for it, rp, of in zip(items, resps, offs):
                ts = time.perf_counter()
                out_fb.append(reasoner.score_propose_response(it["current_numbers"], rp, of))
                lat_list.append(time.perf_counter() - ts)
            return out_fb

        t_r0 = time.perf_counter()
        vh_model, ref_snap = load_policy_with_value_head_and_ref(m_path, sft_ckpt, tokenizer, ppo_cfg)
        hist = train_ppo_symbolic_memopt(
            vh_model=vh_model,
            ref_lora_snapshot=ref_snap,
            tokenizer=tokenizer,
            train_items=rl_items,
            feedback_fn=_fb_fn,
            feedback_mode=fb_mode,
            cfg=ppo_cfg,
            stop_strings=["Input:", "\n\n"],
            log_tag=f"{m_key}-{variant_tag}",
        )
        train_sec = round(time.perf_counter() - t_r0, 2)
        Path(v_ckpt).mkdir(parents=True, exist_ok=True)
        vh_model.pretrained_model.save_pretrained(v_ckpt)
        torch.save(vh_model.v_head.state_dict(), vh_path)
        del vh_model
        free_gpu_memory()

        rl_eval_m = load_merged_bf16_for_fast_eval(
            base_model_path=m_path,
            tokenizer=tokenizer,
            sft_adapter_dir=sft_ckpt,
            rl_adapter_dir=v_ckpt,
            rl_was_4bit_continued=use_4bit,
        )
        is_primary_synergy_bench = variant_tag == "rlsf_majority_overlap"
        rl_vc: dict[str, float] = {}
        rl_pc: dict[str, str] = {}
        std_pure = evaluate_game24_tot_configurable(
            rl_eval_m,
            tokenizer,
            std_puzzles,
            propose_batch_size=eval_bs,
            symbolic_filter=False,
            capture_tree_puzzles=tree_targets_std if capture_trees else None,
            shared_value_cache=rl_vc,
            shared_propose_cache=rl_pc,
        )
        sym_vc: dict[str, float] = {} if is_primary_synergy_bench else rl_vc
        sym_pc: dict[str, str] = {} if is_primary_synergy_bench else rl_pc
        std_sym = evaluate_game24_tot_configurable(
            rl_eval_m,
            tokenizer,
            std_puzzles,
            propose_batch_size=eval_bs,
            symbolic_filter=True,
            shared_value_cache=sym_vc,
            shared_propose_cache=sym_pc,
        )
        if is_primary_synergy_bench:
            rl_vc.update(sym_vc)
            rl_pc.update(sym_pc)
        hard_pure = evaluate_game24_tot_configurable(
            rl_eval_m,
            tokenizer,
            hard_puzzles,
            propose_batch_size=eval_bs,
            symbolic_filter=False,
            capture_tree_puzzles=tree_targets_hard if capture_trees else None,
            shared_value_cache=rl_vc,
            shared_propose_cache=rl_pc,
        )
        hard_sym = evaluate_game24_tot_configurable(
            rl_eval_m,
            tokenizer,
            hard_puzzles,
            propose_batch_size=eval_bs,
            symbolic_filter=True,
            shared_value_cache=rl_vc,
            shared_propose_cache=rl_pc,
        )

        del rl_eval_m
        free_gpu_memory()

        res_obj = {
            "variant": variant_tag,
            "feedback_mode": fb_mode,
            "boundary_mode": boundary_mode,
            "adapter_dir": v_ckpt,
            "v_head_path": vh_path,
            "train_sec": train_sec,
            "sympy_rl_calls": len(lat_list),
            "sympy_rl_avg_latency_sec": round(sum(lat_list) / max(1, len(lat_list)), 6),
            "history": hist,
            "std_tot_pure": std_pure,
            "std_tot_symfilter": std_sym,
            "hard_tot_pure": hard_pure,
            "hard_tot_symfilter": hard_sym,
        }
        v_cache_file.write_text(json.dumps(res_obj, ensure_ascii=False), encoding="utf-8")
        print(
            f"[Game24-{m_key}] {variant_tag}: std={std_pure['solved_count']}/100 "
            f"std+Sym={std_sym['solved_count']}/100 hard={hard_pure['solved_count']}/100 "
            f"hard+Sym={hard_sym['solved_count']}/100 ({train_sec}s)",
            flush=True,
        )
        return res_obj

    rl_bool_res = _run_rl_variant("rl_boolean", "boolean", "majority_overlap", capture_trees=True)
    rlsf_any_res = _run_rl_variant("rlsf_any_overlap", "rlsf", "any_overlap", capture_trees=False)
    rlsf_maj_res = _run_rl_variant("rlsf_majority_overlap", "rlsf", "majority_overlap", capture_trees=True)

    suite_out = {
        "model_key": m_key,
        "model_name": m_name,
        "model_path": m_path,
        "use_4bit_qlora": use_4bit,
        "sft_adapter_dir": sft_ckpt,
        "ppo_steps": ppo_steps,
        "total_wall_sec": round(time.perf_counter() - t_model0, 2),
        "zero_shot": zs_res,
        "sft": sft_res,
        "rl_boolean": rl_bool_res,
        "rlsf_any_overlap": rlsf_any_res,
        "rlsf_majority_overlap": rlsf_maj_res,
    }
    stage_cache_file.write_text(json.dumps(suite_out, ensure_ascii=False), encoding="utf-8")
    return suite_out


def build_exp1_and_exp2_payloads(
    gpu_guard: dict,
    suites: list[dict],
    total_wall_sec: float,
) -> tuple[dict, dict]:
    exp1_models: dict[str, dict] = {}
    exp2_models: dict[str, dict] = {}

    for st in suites:
        mk = st["model_key"]
        zs = st["zero_shot"]
        sft = st["sft"]
        rb = st["rl_boolean"]
        ra = st["rlsf_any_overlap"]
        rm = st["rlsf_majority_overlap"]

        def _pack_metric(eval_d: dict) -> dict:
            return {
                "solved_count": eval_d["solved_count"],
                "num_puzzles": eval_d["num_puzzles"],
                "success_rate_pct": eval_d["success_rate_pct"],
                "wall_sec": eval_d["wall_sec"],
            }

        exp1_models[mk] = {
            "model_name": st["model_name"],
            "model_path": st["model_path"],
            "use_4bit_qlora": st["use_4bit_qlora"],
            "ppo_steps": st["ppo_steps"],
            "total_wall_sec": st["total_wall_sec"],
            "standard_test_901_1000": {
                "zero_shot_io": _pack_metric(zs["std_io"]),
                "zero_shot_cot": _pack_metric(zs["std_cot"]),
                "zero_shot_tot": _pack_metric(zs["std_tot_pure"]),
                "sft_tot": _pack_metric(sft["std_tot_pure"]),
                "rl_boolean_tot": _pack_metric(rb["std_tot_pure"]),
                "rlsf_any_overlap_tot": _pack_metric(ra["std_tot_pure"]),
                "rlsf_majority_overlap_tot": _pack_metric(rm["std_tot_pure"]),
            },
            "hard_ood_test_1001_1100": {
                "zero_shot_io": _pack_metric(zs["hard_io"]),
                "zero_shot_cot": _pack_metric(zs["hard_cot"]),
                "zero_shot_tot": _pack_metric(zs["hard_tot_pure"]),
                "sft_tot": _pack_metric(sft["hard_tot_pure"]),
                "rl_boolean_tot": _pack_metric(rb["hard_tot_pure"]),
                "rlsf_any_overlap_tot": _pack_metric(ra["hard_tot_pure"]),
                "rlsf_majority_overlap_tot": _pack_metric(rm["hard_tot_pure"]),
            },
            "bpe_boundary_dynamics": {
                "any_overlap_total_boundary_crossing_tokens": sum(
                    x["boundary_crossing_tokens"] for x in ra["history"]
                ),
                "majority_overlap_total_boundary_crossing_tokens": sum(
                    x["boundary_crossing_tokens"] for x in rm["history"]
                ),
                "majority_vs_any_std_gain_pct": round(
                    rm["std_tot_pure"]["success_rate_pct"] - ra["std_tot_pure"]["success_rate_pct"], 2
                ),
                "majority_vs_any_hard_gain_pct": round(
                    rm["hard_tot_pure"]["success_rate_pct"] - ra["hard_tot_pure"]["success_rate_pct"], 2
                ),
            },
            "checkpoints": {
                "sft_lora": st["sft_adapter_dir"],
                "rl_boolean_lora": rb["adapter_dir"],
                "rlsf_any_overlap_lora": ra["adapter_dir"],
                "rlsf_majority_overlap_lora": rm["adapter_dir"],
                "rlsf_majority_v_head": rm["v_head_path"],
            },
            "training_histories": {
                "sft": sft["history"],
                "rl_boolean": rb["history"],
                "rlsf_any_overlap": ra["history"],
                "rlsf_majority_overlap": rm["history"],
            },
        }

        def _pack_synergy(pure_d: dict, sym_d: dict) -> dict:
            return {
                "pure_model_scoring_top5": {
                    "solved_count": pure_d["solved_count"],
                    "num_puzzles": pure_d["num_puzzles"],
                    "success_rate_pct": pure_d["success_rate_pct"],
                    "search_wall_sec": pure_d["wall_sec"],
                    "total_proposed_lines": pure_d["total_proposed_lines"],
                    "unique_value_states": pure_d["new_unique_value_states_evaluated"],
                },
                "sympy_filtered_top5": {
                    "solved_count": sym_d["solved_count"],
                    "num_puzzles": sym_d["num_puzzles"],
                    "success_rate_pct": sym_d["success_rate_pct"],
                    "search_wall_sec": sym_d["wall_sec"],
                    "sympy_filter_overhead_sec": sym_d["sympy_filter_overhead_sec"],
                    "filtered_out_illegal_steps": sym_d["filtered_out_symbolic_steps"],
                    "unique_value_states": sym_d["new_unique_value_states_evaluated"],
                },
                "inference_filter_gain_solved": sym_d["solved_count"] - pure_d["solved_count"],
                "inference_filter_gain_pct": round(sym_d["success_rate_pct"] - pure_d["success_rate_pct"], 2),
            }

        exp2_models[mk] = {
            "model_name": st["model_name"],
            "standard_test_901_1000": {
                "zero_shot_tot": _pack_synergy(zs["std_tot_pure"], zs["std_tot_symfilter"]),
                "sft_tot": _pack_synergy(sft["std_tot_pure"], sft["std_tot_symfilter"]),
                "rl_boolean_tot": _pack_synergy(rb["std_tot_pure"], rb["std_tot_symfilter"]),
                "rlsf_any_overlap_tot": _pack_synergy(ra["std_tot_pure"], ra["std_tot_symfilter"]),
                "rlsf_majority_overlap_tot": _pack_synergy(rm["std_tot_pure"], rm["std_tot_symfilter"]),
                "joint_synergy_over_zeroshot_pure_pct": round(
                    rm["std_tot_symfilter"]["success_rate_pct"] - zs["std_tot_pure"]["success_rate_pct"], 2
                ),
            },
            "hard_ood_test_1001_1100": {
                "zero_shot_tot": _pack_synergy(zs["hard_tot_pure"], zs["hard_tot_symfilter"]),
                "sft_tot": _pack_synergy(sft["hard_tot_pure"], sft["hard_tot_symfilter"]),
                "rl_boolean_tot": _pack_synergy(rb["hard_tot_pure"], rb["hard_tot_symfilter"]),
                "rlsf_any_overlap_tot": _pack_synergy(ra["hard_tot_pure"], ra["hard_tot_symfilter"]),
                "rlsf_majority_overlap_tot": _pack_synergy(rm["hard_tot_pure"], rm["hard_tot_symfilter"]),
                "joint_synergy_over_zeroshot_pure_pct": round(
                    rm["hard_tot_symfilter"]["success_rate_pct"] - zs["hard_tot_pure"]["success_rate_pct"], 2
                ),
            },
        }

    exp1_payload = {
        "experiment": "game24_multimodel_and_bpe_attribution",
        "gpu_guard": gpu_guard,
        "peak_gpu_memory": read_gpu_mem_gb(),
        "train_split": "game24/train_800_900.jsonl (101 puzzles)",
        "standard_test_split": "game24/test_901_1000.jsonl (100 puzzles)",
        "hard_ood_test_split": "ext_hard24/test_1001_1100.jsonl (100 puzzles)",
        "paper_table3_reference": {
            "gpt_3_5": {"io_pct": 6.0, "cot_pct": 3.0, "tot_pct": 19.0},
            "gpt_4": {"io_pct": 7.3, "cot_pct": 4.0, "tot_pct": 69.0},
            "gemma_2b_it": {"io_pct": 1.0, "cot_pct": 3.0, "tot_pct": 2.0, "rl_boolean_pct": 1.0, "rlsf_pct": 17.0},
            "llama2_7b_chat": {"io_pct": 5.0, "cot_pct": 1.0, "tot_pct": 1.0, "rl_boolean_pct": 1.0, "rlsf_pct": 26.0},
        },
        "total_wall_sec": total_wall_sec,
        "models": exp1_models,
    }

    exp2_payload = {
        "experiment": "tot_training_and_inference_symbolic_filtering",
        "paper_section_verified": "Section 7 Future Work: combining RLSF fine-tuning with multi-step symbolic feedback during inference",
        "gpu_guard": gpu_guard,
        "tot_beam_width": 5,
        "models": exp2_models,
    }
    return exp1_payload, exp2_payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument(
        "--env-json",
        "--audit-json",
        dest="env_json",
        type=str,
        default="./results/environment_and_datasets.json",
    )
    parser.add_argument("--second-model-path", type=str, default="")
    parser.add_argument("--tmpdir", type=str, default="./tmp")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_all = time.perf_counter()
    gpu_guard = enforce_single_gpu_runtime(args.tmpdir)
    set_reproducible_seed(args.seed)

    root = Path(args.root)
    train_rows = load_jsonl_records(root / "data" / "game24" / "train_800_900.jsonl")
    std_rows = load_jsonl_records(root / "data" / "game24" / "test_901_1000.jsonl")
    hard_rows = load_jsonl_records(root / "data" / "ext_hard24" / "test_1001_1100.jsonl")
    if len(train_rows) != 101 or len(std_rows) != 100 or len(hard_rows) != 100:
        raise RuntimeError(
            f"24点数据划分条数异常: train={len(train_rows)} std={len(std_rows)} hard={len(hard_rows)}"
        )

    train_puzzles = [r["puzzle"] for r in train_rows]
    std_puzzles = [r["puzzle"] for r in std_rows]
    hard_puzzles = [r["puzzle"] for r in hard_rows]

    model_specs = resolve_game24_models(root, args.env_json, args.second_model_path)
    ckpt_dir = root / "experiments" / "checkpoints" / "game24"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    suites: list[dict] = []
    for spec in model_specs:
        suites.append(
            run_single_model_game24_suite(
                m_spec=spec,
                train_puzzles=train_puzzles,
                std_puzzles=std_puzzles,
                hard_puzzles=hard_puzzles,
                ckpt_dir=ckpt_dir,
                seed=args.seed,
            )
        )

    total_wall = round(time.perf_counter() - t_all, 2)
    exp1_payload, exp2_payload = build_exp1_and_exp2_payloads(gpu_guard, suites, total_wall)

    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out1 = res_dir / "game24_results.json"
    out2 = res_dir / "tot_symbolic_filtering_results.json"
    out1.write_text(json.dumps(exp1_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    out2.write_text(json.dumps(exp2_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Game24-Exp1&2] Saved {out1} and {out2} in {total_wall}s", flush=True)


if __name__ == "__main__":
    main()
