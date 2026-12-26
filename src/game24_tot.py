from fractions import Fraction
import random
from typing import Optional
import torch

from rlsf_trainer import generate_batch_responses
from symbolic_reasoners import eval_sympy_rational, parse_rational_str, verify_game24_equation


STANDARD_IO_PROMPT = """Use numbers and basic arithmetic operations (+ - * /) to obtain 24.
Input: 4 4 6 8
Answer: (4 + 8) * (6 - 4) = 24
Input: 2 9 10 12
Answer: 2 * 12 * (10 - 9) = 24
Input: 4 9 10 13
Answer: (13 - 9) * (10 - 4) = 24
Input: 1 4 8 8
Answer: (8 / 4 + 1) * 8 = 24
Input: 5 5 5 9
Answer: 5 + 5 + 5 + 9 = 24
Input: {input}
Answer:"""

COT_PROMPT = """Use numbers and basic arithmetic operations (+ - * /) to obtain 24. Each step, you are only allowed to choose two of the remaining numbers to obtain a new number.
Input: 4 4 6 8
Steps:
4 + 8 = 12 (left: 4 6 12)
6 - 4 = 2 (left: 2 12)
2 * 12 = 24 (left: 24)
Answer: (6 - 4) * (4 + 8) = 24
Input: 2 9 10 12
Steps:
12 * 2 = 24 (left: 9 10 24)
10 - 9 = 1 (left: 1 24)
24 * 1 = 24 (left: 24)
Answer: (12 * 2) * (10 - 9) = 24
Input: 4 9 10 13
Steps:
13 - 10 = 3 (left: 3 4 9)
9 - 3 = 6 (left: 4 6)
4 * 6 = 24 (left: 24)
Answer: 4 * (9 - (13 - 10)) = 24
Input: 1 4 8 8
Steps:
8 / 4 = 2 (left: 1 2 8)
1 + 2 = 3 (left: 3 8)
3 * 8 = 24 (left: 24)
Answer: (1 + 8 / 4) * 8 = 24
Input: 5 5 5 9
Steps:
5 + 5 = 10 (left: 5 9 10)
10 + 5 = 15 (left: 9 15)
15 + 9 = 24 (left: 24)
Answer: ((5 + 5) + 5) + 9 = 24
Input: {input}
Steps:
"""

PROPOSE_PROMPT_4 = """Input: 2 8 8 14
Possible next steps:
2 + 8 = 10 (left: 8 10 14)
8 / 2 = 4 (left: 4 8 14)
14 + 2 = 16 (left: 8 8 16)
2 * 8 = 16 (left: 8 14 16)
8 - 2 = 6 (left: 6 8 14)
14 - 8 = 6 (left: 2 6 8)
14 / 2 = 7 (left: 7 8 8)
14 - 2 = 12 (left: 8 8 12)
Input: {input}
Possible next steps:
"""

VALUE_PROMPT = """Evaluate if given numbers can reach 24 (sure/likely/impossible)
10 14
10 + 14 = 24
sure
11 12
11 + 12 = 23
12 - 11 = 1
11 * 12 = 132
11 / 12 = 0.91
impossible
4 4 10
4 + 4 + 10 = 8 + 10 = 18
4 * 10 - 4 = 40 - 4 = 36
(10 - 4) * 4 = 6 * 4 = 24
sure
4 9 11
9 + 11 + 4 = 20 + 4 = 24
sure
5 7 8
5 + 7 + 8 = 12 + 8 = 20
(8 - 5) * 7 = 3 * 7 = 21
I cannot obtain 24 now, but numbers are within a reasonable range
likely
10 10 11
10 + 10 + 11 = 31
(11 - 10) * 10 = 10
10 10 10 are all too big
impossible
1 3 3
1 * 3 * 3 = 9
(1 + 3) * 3 = 12
1 3 3 are all too small
impossible
{input}
"""


def format_frac(fr: Fraction) -> str:
    if fr.denominator == 1:
        return str(fr.numerator)
    return f"{fr.numerator}/{fr.denominator}"


def solve_game24_exact(nums: list[int]) -> Optional[tuple[list[str], list[str], str]]:
    # 使用精确有理数搜索给定4个数字的一条真实可行3步推导轨迹供训练采样构建SFT参照
    items = [(Fraction(x, 1), str(x)) for x in nums]

    def dfs(curr: list[tuple[Fraction, str]], step_lines: list[str], states: list[str]):
        if len(curr) == 1:
            if curr[0][0] == Fraction(24, 1):
                return step_lines, states, f"{curr[0][1]} = 24"
            return None

        state_str = " ".join(sorted((format_frac(v) for v, _ in curr), key=lambda s: float(Fraction(s))))
        n = len(curr)
        for i in range(n):
            for j in range(i + 1, n):
                (v1, e1), (v2, e2) = curr[i], curr[j]
                rem = [curr[k] for k in range(n) if k != i and k != j]
                candidates = [
                    (v1 + v2, f"({e1} + {e2})", f"{format_frac(v1)} + {format_frac(v2)}"),
                    (v1 * v2, f"({e1} * {e2})", f"{format_frac(v1)} * {format_frac(v2)}"),
                    (v1 - v2, f"({e1} - {e2})", f"{format_frac(v1)} - {format_frac(v2)}"),
                    (v2 - v1, f"({e2} - {e1})", f"{format_frac(v2)} - {format_frac(v1)}"),
                ]
                if v2 != 0:
                    candidates.append((v1 / v2, f"({e1} / {e2})", f"{format_frac(v1)} / {format_frac(v2)}"))
                if v1 != 0:
                    candidates.append((v2 / v1, f"({e2} / {e1})", f"{format_frac(v2)} / {format_frac(v1)}"))

                seen_vals = set()
                for nv, ne, step_lhs in candidates:
                    if nv < 0 or nv in seen_vals:
                        continue
                    seen_vals.add(nv)
                    next_curr = rem + [(nv, ne)]
                    left_sorted = " ".join(
                        sorted((format_frac(v) for v, _ in next_curr), key=lambda s: float(Fraction(s)))
                    )
                    line = f"{step_lhs} = {format_frac(nv)} (left: {left_sorted})"
                    res = dfs(next_curr, step_lines + [line], states + [state_str])
                    if res is not None:
                        return res
        return None

    return dfs(items, [], [])


def build_propose_prompt(numbers_str: str) -> str:
    # 统一采用原版ToT与论文图4的1样本提议提示模板以严格对齐实验变量
    return PROPOSE_PROMPT_4.format(input=numbers_str)


def build_game24_training_data(puzzles: list[str], seed: int = 42) -> tuple[list[tuple[str, str]], list[dict]]:
    # 从第800至900局训练题目构建覆盖多数字对与四则运算的无偏ToT提议样本与RL提示集
    rng = random.Random(seed)
    sft_pairs: list[tuple[str, str]] = []
    rl_items: list[dict] = []

    for puz in puzzles:
        nums = [int(x) for x in puz.strip().split()]
        sol = solve_game24_exact(nums)
        if sol is None:
            continue
        _, states, _ = sol

        for st_nums in states:
            prompt = build_propose_prompt(st_nums)
            cur_vals = [Fraction(x) for x in st_nums.split()]
            all_legal_lines: list[str] = []

            for i in range(len(cur_vals)):
                for j in range(i + 1, len(cur_vals)):
                    a, b = cur_vals[i], cur_vals[j]
                    rem = [cur_vals[k] for k in range(len(cur_vals)) if k != i and k != j]
                    ops = [(a + b, f"{format_frac(a)} + {format_frac(b)}"), (a * b, f"{format_frac(a)} * {format_frac(b)}")]
                    if a >= b:
                        ops.append((a - b, f"{format_frac(a)} - {format_frac(b)}"))
                    else:
                        ops.append((b - a, f"{format_frac(b)} - {format_frac(a)}"))
                    if b != 0 and (a % b == 0 or len(cur_vals) <= 3):
                        ops.append((a / b, f"{format_frac(a)} / {format_frac(b)}"))
                    if a != 0 and a != b and (b % a == 0 or len(cur_vals) <= 3):
                        ops.append((b / a, f"{format_frac(b)} / {format_frac(a)}"))

                    for val, lhs in ops:
                        left_s = " ".join(
                            sorted((format_frac(v) for v in rem + [val]), key=lambda s: float(Fraction(s)))
                        )
                        cand_line = f"{lhs} = {format_frac(val)} (left: {left_s})"
                        if cand_line not in all_legal_lines:
                            all_legal_lines.append(cand_line)

            rng.shuffle(all_legal_lines)
            k_pick = min(len(all_legal_lines), 6 if len(cur_vals) >= 3 else 4)
            target_block = "\n".join(all_legal_lines[:k_pick])
            sft_pairs.append((prompt, target_block))
            rl_items.append({"prompt": prompt, "current_numbers": st_nums, "puzzle": puz})

    return sft_pairs, rl_items


def parse_left_numbers_from_step(step_line: str) -> Optional[str]:
    if "left:" not in step_line or ")" not in step_line:
        return None
    seg = step_line.split("left:")[-1].split(")")[0].strip()
    toks = seg.split()
    if not toks:
        return None
    for t in toks:
        if parse_rational_str(t) is None:
            return None
    return " ".join(toks)


def reconstruct_expression_from_steps(puzzle_str: str, step_lines: list[str]) -> Optional[str]:
    # 将3步二元算术推导还原为完整带括号四则表达式以接受SymPy终局核验
    pool: list[tuple[Fraction, str]] = [(Fraction(int(x), 1), x) for x in puzzle_str.strip().split()]
    for line in step_lines:
        lhs = line.split("=")[0].strip()
        rhs_part = line.split("=")[1].split("(")[0].strip() if "=" in line else ""
        rhs_fr = parse_rational_str(rhs_part)
        if rhs_fr is None:
            return None

        op_match = None
        for op in ["+", "-", "*", "/"]:
            parts = lhs.split(op)
            if len(parts) == 2:
                f1 = parse_rational_str(parts[0].strip())
                f2 = parse_rational_str(parts[1].strip())
                if f1 is not None and f2 is not None:
                    op_match = (f1, op, f2)
                    break
        if op_match is None:
            return None

        f1, op, f2 = op_match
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
def score_states_with_value_prompt(
    model: torch.nn.Module,
    tokenizer,
    states_list: list[str],
    batch_size: int = 32,
    value_cache: Optional[dict[str, float]] = None,
) -> list[float]:
    # 使用ToT价值提示词批量评估候选剩余数字集合到达24点的可能性得分并支持同模型状态缓存
    if not states_list:
        return []
    if value_cache is None:
        value_cache = {}

    missing = sorted({s for s in states_list if s not in value_cache})
    if missing:
        prompts = [VALUE_PROMPT.format(input=s) for s in missing]
        for start in range(0, len(prompts), batch_size):
            sub_p = prompts[start : start + batch_size]
            sub_s = missing[start : start + batch_size]
            outs = generate_batch_responses(
                model=model,
                tokenizer=tokenizer,
                prompts=sub_p,
                max_new_tokens=56,
                do_sample=False,
                stop_strings=["\n\n", "Input:", "sure\n", "impossible\n", "likely\n"],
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
def evaluate_game24_tot_bfs(
    model: torch.nn.Module,
    tokenizer,
    test_puzzles: list[str],
    beam_width: int = 5,
    propose_batch_size: int = 32,
) -> dict:
    # 按论文附录C.1执行宽度为5的三步BFS树搜索并统计终局SymPy验证成功率
    beams: list[list[tuple[str, list[str]]]] = [[(puz, [])] for puz in test_puzzles]
    local_value_cache: dict[str, float] = {}

    for depth in range(3):
        flat_prompts: list[str] = []
        flat_meta: list[tuple[int, str, list[str]]] = []
        for p_idx, node_list in enumerate(beams):
            for cur_nums, hist in node_list:
                flat_prompts.append(build_propose_prompt(cur_nums))
                flat_meta.append((p_idx, cur_nums, hist))

        flat_outputs: list[str] = []
        for s in range(0, len(flat_prompts), propose_batch_size):
            sub = flat_prompts[s : s + propose_batch_size]
            outs = generate_batch_responses(
                model=model,
                tokenizer=tokenizer,
                prompts=sub,
                max_new_tokens=112,
                do_sample=False,
                stop_strings=["Input:", "\n\n"],
            )
            flat_outputs.extend(outs)

        per_puzzle_cands: list[list[tuple[str, list[str]]]] = [[] for _ in test_puzzles]
        seen_per_puzzle: list[set[str]] = [set() for _ in test_puzzles]

        for (p_idx, _, hist), out_text in zip(flat_meta, flat_outputs):
            for raw_ln in out_text.splitlines():
                ln = raw_ln.strip()
                if not ln or "=" not in ln or "left:" not in ln:
                    continue
                next_nums = parse_left_numbers_from_step(ln)
                if next_nums is None:
                    continue
                expected_cnt = 4 - (depth + 1)
                if len(next_nums.split()) != expected_cnt:
                    continue
                sig = " | ".join(hist + [ln])
                if sig not in seen_per_puzzle[p_idx]:
                    seen_per_puzzle[p_idx].add(sig)
                    per_puzzle_cands[p_idx].append((next_nums, hist + [ln]))

        if depth < 2:
            val_states: list[str] = []
            val_map: list[tuple[int, int]] = []
            for p_idx, cands in enumerate(per_puzzle_cands):
                for c_idx, (n_nums, _) in enumerate(cands):
                    val_states.append(n_nums)
                    val_map.append((p_idx, c_idx))

            val_scores = score_states_with_value_prompt(
                model, tokenizer, val_states, batch_size=propose_batch_size, value_cache=local_value_cache
            )
            scored_buckets: list[list[tuple[float, str, list[str]]]] = [[] for _ in test_puzzles]
            for (p_idx, c_idx), sc in zip(val_map, val_scores):
                n_nums, n_hist = per_puzzle_cands[p_idx][c_idx]
                scored_buckets[p_idx].append((sc, n_nums, n_hist))

            new_beams: list[list[tuple[str, list[str]]]] = []
            for p_idx in range(len(test_puzzles)):
                ranked = sorted(scored_buckets[p_idx], key=lambda x: x[0], reverse=True)[:beam_width]
                new_beams.append([(n_nums, n_hist) for _, n_nums, n_hist in ranked])
            beams = new_beams
        else:
            beams = per_puzzle_cands

    solved_count = 0
    solved_details: list[dict] = []
    for puz, final_cands in zip(test_puzzles, beams):
        puz_nums = puz.strip().split()
        winning_expr = None
        for n_nums, hist in final_cands:
            expr = reconstruct_expression_from_steps(puz, hist)
            if expr is not None and verify_game24_equation(puz_nums, expr):
                winning_expr = expr
                break
        is_ok = winning_expr is not None
        if is_ok:
            solved_count += 1
        solved_details.append(
            {
                "puzzle": puz,
                "solved": is_ok,
                "expression": winning_expr if winning_expr else "",
                "num_terminal_candidates": len(final_cands),
            }
        )

    success_rate = round((solved_count / max(1, len(test_puzzles))) * 100.0, 2)
    return {
        "num_puzzles": len(test_puzzles),
        "solved_count": solved_count,
        "success_rate_pct": success_rate,
        "details": solved_details,
    }


@torch.no_grad()
def evaluate_game24_prompting_baseline(
    model: torch.nn.Module,
    tokenizer,
    test_puzzles: list[str],
    mode: str = "io",
    batch_size: int = 32,
) -> dict:
    # 评测标准5样本IO提示或CoT链式思维提示在测试集上的零样本表现
    prompts = [
        (STANDARD_IO_PROMPT.format(input=p) if mode == "io" else COT_PROMPT.format(input=p))
        for p in test_puzzles
    ]
    max_toks = 32 if mode == "io" else 128
    outputs: list[str] = []
    for s in range(0, len(prompts), batch_size):
        outs = generate_batch_responses(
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
    return {
        "mode": mode,
        "num_puzzles": len(test_puzzles),
        "solved_count": solved,
        "success_rate_pct": round((solved / max(1, len(test_puzzles))) * 100.0, 2),
    }
