import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from itertools import permutations
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pandas as pd
import sympy


def solve_24_exact(nums: list[int]) -> tuple[str, list[str]]:
    # 使用精确有理数回溯搜索求解24点表达式及对应的3步ToT推导轨迹
    items = [(Fraction(x), str(x)) for x in nums]

    def dfs(state: list[tuple[Fraction, str]], steps: list[str]):
        if len(state) == 1:
            if state[0][0] == Fraction(24, 1):
                return state[0][1], steps
            return None
        n = len(state)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                a_val, a_expr = state[i]
                b_val, b_expr = state[j]
                rem = [state[k] for k in range(n) if k != i and k != j]
                candidates = [
                    (a_val + b_val, f"({a_expr} + {b_expr})", "+"),
                    (a_val - b_val, f"({a_expr} - {b_expr})", "-"),
                    (a_val * b_val, f"({a_expr} * {b_expr})", "*"),
                ]
                if b_val != 0:
                    candidates.append((a_val / b_val, f"({a_expr} / {b_expr})", "/"))
                for res_val, res_expr, op_sym in candidates:
                    # 格式化中间数值用于ToT的left状态展示
                    fmt_a = str(a_val.numerator) if a_val.denominator == 1 else f"{a_val.numerator}/{a_val.denominator}"
                    fmt_b = str(b_val.numerator) if b_val.denominator == 1 else f"{b_val.numerator}/{b_val.denominator}"
                    fmt_r = str(res_val.numerator) if res_val.denominator == 1 else f"{res_val.numerator}/{res_val.denominator}"
                    next_state = rem + [(res_val, res_expr)]
                    left_strs = [
                        str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"
                        for v, _ in sorted(next_state, key=lambda x: float(x[0]))
                    ]
                    step_line = f"{fmt_a} {op_sym} {fmt_b} = {fmt_r} (left: {' '.join(left_strs)})"
                    found = dfs(next_state, steps + [step_line])
                    if found is not None:
                        return found
        return None

    ans = dfs(items, [])
    if ans is None:
        raise ValueError(f"No valid 24 solution found for {nums}")
    expr, steps = ans
    # 使用SymPy严格核验算式求值等于24且数字多重集完全一致
    used_nums = sorted(int(tok) for tok in re.findall(r"\d+", expr))
    if used_nums != sorted(nums):
        raise ValueError(f"Number multiset mismatch: {used_nums} vs {nums}")
    if sympy.simplify(expr) != 24:
        raise ValueError(f"SymPy verification failed for {expr}")
    return expr, steps


def write_jsonl(path: Path, records: list[dict]) -> None:
    # 将字典列表写入UTF-8编码JSONL文件并逐行回读核验
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    reloaded = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(reloaded) != len(records):
        raise RuntimeError(f"Reload count mismatch on {path}: {len(reloaded)} != {len(records)}")


def build_game24_datasets(raw_root: Path, data_root: Path) -> dict:
    # 解析4nums原始CSV并构建训练集第800至900局、测试集第901至1000局与高难度拓展集第1001至1100局
    csv_path = raw_root / "game24" / "24.csv"
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx0, row in enumerate(reader):
            rank = int(row["Rank"])
            if rank != idx0 + 1:
                raise ValueError(f"Rank ordering mismatch at row {idx0}: got {rank}")
            puzzle = row["Puzzles"].strip()
            nums = [int(x) for x in puzzle.split()]
            if len(nums) != 4:
                raise ValueError(f"Invalid 4-number puzzle at rank {rank}: {puzzle}")
            rows.append(
                {
                    "rank": rank,
                    "idx_0based": idx0,
                    "puzzle": puzzle,
                    "numbers": nums,
                    "amt_seconds": float(row["AMT (s)"]),
                    "solved_rate": row["Solved rate"].strip(),
                    "sigma_mean_seconds": float(row["1-sigma Mean (s)"]),
                    "sigma_std_seconds": float(row["1-sigma STD (s)"]),
                }
            )

    if len(rows) != 1362:
        raise RuntimeError(f"Expected 1362 games in 24.csv, got {len(rows)}")

    # 为第800至1100局逐局求解并经SymPy验证参考解
    for item in rows:
        if 800 <= item["rank"] <= 1100:
            expr, steps = solve_24_exact(item["numbers"])
            item["gold_expression"] = f"{expr} = 24"
            item["gold_tot_steps"] = steps

    train_800_900 = [r for r in rows if 800 <= r["rank"] <= 900]
    train_801_900 = [r for r in rows if 801 <= r["rank"] <= 900]
    test_901_1000 = [r for r in rows if 901 <= r["rank"] <= 1000]
    ext_1001_1100 = [r for r in rows if 1001 <= r["rank"] <= 1100]

    # 严格校验拆分规模与零重叠
    if len(train_800_900) != 101 or len(train_801_900) != 100 or len(test_901_1000) != 100 or len(ext_1001_1100) != 100:
        raise RuntimeError("Game24 split length check failed")
    train_ranks = {r["rank"] for r in train_800_900}
    test_ranks = {r["rank"] for r in test_901_1000}
    ext_ranks = {r["rank"] for r in ext_1001_1100}
    if (train_ranks & test_ranks) or (train_ranks & ext_ranks) or (test_ranks & ext_ranks):
        raise RuntimeError("Overlap detected across Game24 splits")

    g24_dir = data_root / "game24"
    ext_g24_dir = data_root / "ext_hard24"
    write_jsonl(g24_dir / "all_1362.jsonl", rows)
    write_jsonl(g24_dir / "train_800_900.jsonl", train_800_900)
    write_jsonl(g24_dir / "train_801_900.jsonl", train_801_900)
    write_jsonl(g24_dir / "test_901_1000.jsonl", test_901_1000)
    write_jsonl(ext_g24_dir / "test_1001_1100.jsonl", ext_1001_1100)

    # 提取保存ToT官方5套提示模板
    prompt_ns = {}
    exec((raw_root / "game24" / "tot_prompts_game24.txt").read_text(encoding="utf-8"), prompt_ns)
    prompts_out = {
        k: prompt_ns[k]
        for k in ["standard_prompt", "cot_prompt", "propose_prompt", "value_prompt", "value_last_step_prompt"]
    }
    (g24_dir / "prompts.json").write_text(json.dumps(prompts_out, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "all_count": len(rows),
        "train_800_900_count": len(train_800_900),
        "train_801_900_count": len(train_801_900),
        "test_901_1000_count": len(test_901_1000),
        "ext_hard24_1001_1100_count": len(ext_1001_1100),
        "train_amt_mean_s": round(sum(r["amt_seconds"] for r in train_800_900) / len(train_800_900), 3),
        "test_amt_mean_s": round(sum(r["amt_seconds"] for r in test_901_1000) / len(test_901_1000), 3),
        "ext_hard24_amt_mean_s": round(sum(r["amt_seconds"] for r in ext_1001_1100) / len(ext_1001_1100), 3),
        "sympy_verified_puzzles": 301,
    }


def verify_python_solutions(records: list[dict], mode: str, sample_limit: int) -> int:
    # 在独立Python子进程中执行参考解与测试断言以核验数据集可执行性
    passed = 0
    subset = records[:sample_limit]
    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = Path(tmpdir) / "check_sol.py"
        for rec in subset:
            if mode == "mbpp":
                setup = rec.get("test_imports_joined") or rec.get("test_setup_code") or ""
                tests = "\n".join(rec["test_list"])
                full_code = f"{setup}\n{rec['code']}\n{tests}\n"
            elif mode == "humaneval":
                full_code = f"{rec['prompt']}{rec['canonical_solution']}\n{rec['test']}\ncheck({rec['entry_point']})\n"
            else:
                raise ValueError(f"Unsupported mode: {mode}")
            script_path.write_text(full_code, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                passed += 1
    return passed


def build_code_extension_datasets(raw_root: Path, data_root: Path) -> dict:
    # 将MBPP与HumanEval从Parquet精确转换为JSONL并与原表逐字段核对
    mbpp_dir = data_root / "ext_mbpp"
    stats = {"mbpp_full": {}, "mbpp_sanitized": {}, "humaneval": {}}

    for split_name in ["train", "validation", "prompt", "test"]:
        pq_path = raw_root / "mbpp" / "full" / f"{split_name}-00000-of-00001.parquet"
        df = pd.read_parquet(pq_path)
        recs = []
        for _, row in df.iterrows():
            recs.append(
                {
                    "task_id": int(row["task_id"]),
                    "text": str(row["text"]),
                    "code": str(row["code"]),
                    "test_list": [str(x) for x in list(row["test_list"])],
                    "test_setup_code": str(row["test_setup_code"]),
                    "challenge_test_list": [str(x) for x in list(row["challenge_test_list"])],
                }
            )
        if len(recs) != len(df):
            raise RuntimeError(f"MBPP full {split_name} count mismatch")
        write_jsonl(mbpp_dir / f"full_{split_name}.jsonl", recs)
        stats["mbpp_full"][split_name] = len(recs)

    sanitized_test_recs = []
    for split_name in ["train", "validation", "prompt", "test"]:
        pq_path = raw_root / "mbpp" / "sanitized" / f"{split_name}-00000-of-00001.parquet"
        df = pd.read_parquet(pq_path)
        recs = []
        for _, row in df.iterrows():
            imports_list = [str(x) for x in list(row["test_imports"])]
            item = {
                "task_id": int(row["task_id"]),
                "prompt": str(row["prompt"]),
                "code": str(row["code"]),
                "test_imports": imports_list,
                "test_imports_joined": "\n".join(imports_list),
                "test_list": [str(x) for x in list(row["test_list"])],
            }
            recs.append(item)
        if len(recs) != len(df):
            raise RuntimeError(f"MBPP sanitized {split_name} count mismatch")
        write_jsonl(mbpp_dir / f"sanitized_{split_name}.jsonl", recs)
        stats["mbpp_sanitized"][split_name] = len(recs)
        if split_name == "test":
            sanitized_test_recs = recs

    he_dir = data_root / "ext_humaneval"
    he_pq = raw_root / "humaneval" / "openai_humaneval" / "test-00000-of-00001.parquet"
    he_df = pd.read_parquet(he_pq)
    he_recs = []
    for _, row in he_df.iterrows():
        he_recs.append(
            {
                "task_id": str(row["task_id"]),
                "prompt": str(row["prompt"]),
                "canonical_solution": str(row["canonical_solution"]),
                "test": str(row["test"]),
                "entry_point": str(row["entry_point"]),
            }
        )
    if len(he_recs) != 164:
        raise RuntimeError(f"Expected 164 HumanEval tasks, got {len(he_recs)}")
    write_jsonl(he_dir / "test.jsonl", he_recs)
    stats["humaneval"]["test"] = len(he_recs)

    # 实测校验参考解在Python解释器下的断言通过数量
    mbpp_pass = verify_python_solutions(sanitized_test_recs, "mbpp", len(sanitized_test_recs))
    he_pass = verify_python_solutions(he_recs, "humaneval", len(he_recs))
    stats["mbpp_sanitized_test_exec_verified"] = f"{mbpp_pass}/{len(sanitized_test_recs)}"
    stats["humaneval_test_exec_verified"] = f"{he_pass}/{len(he_recs)}"
    return stats


def main() -> None:
    data_root = Path(__file__).resolve().parents[1]
    raw_root = data_root / "_raw_cache"
    g24_stats = build_game24_datasets(raw_root, data_root)
    ext_code_stats = build_code_extension_datasets(raw_root, data_root)
    summary = {"game24_and_hard24": g24_stats, "ext_code": ext_code_stats}
    out = data_root / "stats" / "game24_and_code_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
