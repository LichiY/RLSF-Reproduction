from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import ast
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Callable, Optional

import numpy as np
from peft import LoraConfig, PeftModel, get_peft_model
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import AutoModelForCausalLMWithValueHead


TMP_ROOT_DEFAULT = "./tmp"

CPP_PREAMBLE_LINES = [
    "#include <iostream>",
    "#include <iomanip>",
    "#include <sstream>",
    "#include <cstdio>",
    "#include <cstdlib>",
    "#include <cmath>",
    "#include <cstring>",
    "#include <cctype>",
    "#include <climits>",
    "#include <cassert>",
    "#include <string>",
    "#include <vector>",
    "#include <deque>",
    "#include <queue>",
    "#include <stack>",
    "#include <set>",
    "#include <map>",
    "#include <unordered_set>",
    "#include <unordered_map>",
    "#include <bitset>",
    "#include <algorithm>",
    "using namespace std;",
]

PROG_CPP_ERR_RE = re.compile(r"prog\.cpp:(\d+):(?:\d+:)?\s*(?:fatal\s+)?error:\s*(.*)")
PROG_CPP_REQ_RE = re.compile(r"prog\.cpp:(\d+):(?:\d+:)?\s*required from here")
ANY_ERR_MSG_RE = re.compile(r"(?:fatal\s+)?error:\s*(.*)")

UNDECLARED_OR_TYPE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"was not declared in this scope",
        r"has not been declared",
        r"not declared",
        r"undeclared",
        r"does not name a type",
        r"unknown type name",
        r"invalid conversion",
        r"cannot convert",
        r"no match for",
        r"no matching function",
        r"invalid operands of types",
        r"incompatible types",
        r"non-class type",
        r"conflicting declaration",
        r"redeclaration of",
        r"redefinition of",
        r"ambiguous overload",
        r"is ambiguous",
        r"invalid types",
        r"invalid use of",
        r"cannot bind",
        r"discards qualifiers",
        r"wrong number of template arguments",
        r"template argument",
    ]
]


@dataclass
class TokenFeedbackRecord:
    token_rewards: list[float]
    scalar_boolean_reward: float
    is_valid: bool
    is_correct: bool
    exact_pass_rate: float
    passed_cases: int
    total_cases: int
    boundary_crossing_tokens: int
    error_spans: list[tuple[int, int]]
    error_category: str
    diagnostic_msg: str


@dataclass
class CodeSFTConfig:
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    learning_rate: float = 4.5e-5
    batch_size: int = 8
    micro_batch_size: int = 4
    epochs: int = 1
    max_seq_len: int = 1280
    grad_clip: float = 1.0
    gradient_checkpointing: bool = False


@dataclass
class CodeRLSFPPOConfig:
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    learning_rate: float = 1.5e-5
    vhead_learning_rate: float = 8.0e-4
    kl_coef: float = 0.08
    gamma: float = 0.99
    rlsf_gamma: float = 0.92
    rlsf_eos_bonus: float = 0.65
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    vf_coef: float = 0.5
    ppo_epochs: int = 2
    mini_batch_size: int = 8
    micro_batch_size: int = 2
    rollout_prompts_per_step: int = 6
    num_return_sequences: int = 4
    total_ppo_steps: int = 75
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    grad_clip: float = 1.0
    gradient_checkpointing: bool = False
    shuffle_length_buckets: bool = True
    single_optimizer_group: bool = False


def enforce_single_gpu_and_tmpdir(tmp_root: str = TMP_ROOT_DEFAULT, max_fraction: float = 0.96) -> dict:
    # 校验当前进程仅绑定单张可见CUDA显卡并将临时编译目录重定向至工作区沙箱
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() or "0"
    if not torch.cuda.is_available():
        raise RuntimeError("当前环境未检测到可用CUDA设备")
    device_count = torch.cuda.device_count()
    if device_count != 1:
        raise RuntimeError(f"可见CUDA设备数量必须等于1，当前数量为: {device_count}")

    os.makedirs(tmp_root, exist_ok=True)
    os.environ["TMPDIR"] = tmp_root
    os.environ["TEMP"] = tmp_root
    os.environ["TMP"] = tmp_root
    tempfile.tempdir = tmp_root

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    total_gb = total_b / (1024 ** 3)
    free_gb = free_b / (1024 ** 3)
    safe_live_frac = (free_b * 0.91) / max(1, total_b)
    frac = min(max(0.35, min(max_fraction, safe_live_frac)), 0.97)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    return {
        "cuda_visible_devices": visible,
        "device_name": props.name,
        "total_memory_gb": round(total_gb, 3),
        "free_memory_at_start_gb": round(free_gb, 3),
        "capped_memory_gb": round(total_gb * frac, 3),
        "memory_fraction": round(frac, 4),
        "tmpdir": tmp_root,
    }


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_gpu_memory_stats() -> dict:
    return {
        "allocated_gb": round(torch.cuda.memory_allocated(0) / (1024 ** 3), 3),
        "reserved_gb": round(torch.cuda.memory_reserved(0) / (1024 ** 3), 3),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3),
        "max_reserved_gb": round(torch.cuda.max_memory_reserved(0) / (1024 ** 3), 3),
    }


def free_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"未找到JSONL数据文件: {path}")
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        raise RuntimeError(f"JSONL数据文件为空: {path}")
    return rows


def resolve_spoc_testcase_path(raw_tc_path: str, spoc_dir: Path, probid: str) -> Path:
    # 自动适配跨服务器迁移后的SPoC测试用例路径并做严格存在性校验
    direct = Path(raw_tc_path)
    if direct.exists():
        return direct
    candidate = spoc_dir / "testcases" / str(probid) / f"{probid}_testcases.txt"
    if candidate.exists():
        return candidate
    if "/data/spoc/" in raw_tc_path:
        rel = raw_tc_path.split("/data/spoc/", 1)[1]
        mapped = spoc_dir / rel
        if mapped.exists():
            return mapped
    raise FileNotFoundError(f"未找到SPoC题目{probid}的测试用例文件: {raw_tc_path}")


def load_spoc_testcases_strict(
    raw_tc_path: str,
    spoc_dir: Path,
    probid: str,
    max_cases: Optional[int] = None,
) -> list[dict]:
    tc_path = resolve_spoc_testcase_path(raw_tc_path, spoc_dir, probid)
    raw = tc_path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    blocks = raw.split("###ENDOUTPUT###")
    cases: list[dict] = []
    for blk in blocks:
        if "###ENDINPUT###" not in blk:
            continue
        inp_part, out_part = blk.split("###ENDINPUT###", 1)
        cases.append({"input": inp_part.lstrip("\n"), "output": out_part.strip()})
        if max_cases is not None and len(cases) >= max_cases:
            break
    if not cases:
        raise RuntimeError(f"SPoC题目{probid}解析出0条测试用例: {tc_path}")
    return cases


def clean_code_with_offset(raw_text: str) -> tuple[str, int]:
    # 提取闭合或截断的Markdown代码块正文并保留精确字符起始偏移
    fence = re.search(
        r"```(?:cpp|c\+\+|cc|cxx|c|python|py)?[ \t]*\n(.*?)```",
        raw_text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence is not None:
        return fence.group(1), fence.start(1)
    open_fence = re.match(r"^\s*```(?:cpp|c\+\+|cc|cxx|c|python|py)?[ \t]*\n", raw_text, flags=re.IGNORECASE)
    if open_fence is not None:
        start = open_fence.end()
        return raw_text[start:], start
    return raw_text, 0


def resolve_reward_bounds(
    reward_scale: str,
    pass_rate: float,
    object_valid: bool = True,
) -> tuple[float, float]:
    if reward_scale == "0_1":
        return (1.0 if object_valid else 0.4), 0.0
    if reward_scale == "neg1_1":
        return (1.0 if object_valid else 0.2), -1.0
    if reward_scale == "0_1_plus_r":
        if object_valid:
            return 1.0 + float(pass_rate), 0.0
        return 0.4, 0.0
    if reward_scale == "paper_1_plus_r":
        if object_valid:
            return 1.0 + float(pass_rate), 0.0
        return 1.0, 0.0
    raise ValueError(f"不支持的reward_scale配置: {reward_scale}")


def project_char_errors_to_tokens(
    response_text: str,
    offsets: list[tuple[int, int]],
    error_spans: list[tuple[int, int]],
    pos_reward: float,
    neg_reward: float,
    eos_ok: bool,
    boundary_mode: str = "majority_overlap",
) -> tuple[list[float], int]:
    n_chars = len(response_text)
    char_err = [False] * n_chars
    for s, e in error_spans:
        cs = max(0, min(n_chars, s))
        ce = max(0, min(n_chars, e))
        for idx in range(cs, ce):
            char_err[idx] = True

    if boundary_mode == "segment_broadcast" and any(char_err):
        cursor = 0
        for seg in response_text.splitlines(keepends=True):
            seg_end = cursor + len(seg)
            if any(char_err[cursor:seg_end]):
                for idx in range(cursor, seg_end):
                    char_err[idx] = True
            cursor = seg_end

    rewards: list[float] = []
    boundary_crossing = 0
    total_tokens = len(offsets)

    for tok_idx, (ts, te) in enumerate(offsets):
        if te <= ts:
            is_last = tok_idx == total_tokens - 1
            if is_last:
                rewards.append(pos_reward if eos_ok else neg_reward)
            else:
                rewards.append(pos_reward if not any(char_err) else neg_reward)
            continue

        span_len = te - ts
        err_count = sum(1 for c in range(ts, min(te, n_chars)) if char_err[c])
        if 0 < err_count < span_len:
            boundary_crossing += 1

        if boundary_mode in ("any_overlap", "segment_broadcast"):
            tok_bad = err_count > 0
        elif boundary_mode == "majority_overlap":
            tok_bad = (err_count * 2) > span_len
        else:
            raise ValueError(f"不支持的boundary_mode配置: {boundary_mode}")

        rewards.append(neg_reward if tok_bad else pos_reward)

    if rewards and offsets[-1][1] > offsets[-1][0] and not eos_ok:
        rewards[-1] = neg_reward

    return rewards, boundary_crossing


def classify_cpp_compiler_error(stderr_text: str, note: str) -> tuple[str, str]:
    # 依据prog.cpp首条编译器错误诊断精确区分语法结构错误与未声明标识符或类型错误
    if note in ("empty_code", "compile_timeout"):
        return "syntax_error", note

    prog_msgs = [m.group(2).strip() for m in PROG_CPP_ERR_RE.finditer(stderr_text)]
    all_msgs = prog_msgs if prog_msgs else [m.group(1).strip() for m in ANY_ERR_MSG_RE.finditer(stderr_text)]
    first_msg = all_msgs[0] if all_msgs else stderr_text.strip().splitlines()[0] if stderr_text.strip() else "compile_error"

    for pat in UNDECLARED_OR_TYPE_PATTERNS:
        if pat.search(first_msg):
            return "undeclared_or_type_error", first_msg[:240]
    return "syntax_error", first_msg[:240]


class ParallelCppReasoner:
    # 基于g++编译器行级错误定位与测试套件并发执行的C++符号推理器
    def __init__(
        self,
        tmp_root: str = TMP_ROOT_DEFAULT,
        reward_scale: str = "0_1_plus_r",
        boundary_mode: str = "majority_overlap",
        compile_timeout_sec: float = 8.0,
        run_timeout_sec: float = 0.30,
        max_workers: int = 24,
        opt_flag: str = "-O2",
    ):
        self.tmp_root = tmp_root
        os.makedirs(self.tmp_root, exist_ok=True)
        self.reward_scale = reward_scale
        self.boundary_mode = boundary_mode
        self.compile_timeout_sec = compile_timeout_sec
        self.run_timeout_sec = run_timeout_sec
        self.max_workers = max_workers
        self.opt_flag = opt_flag
        self.header_text = "\n".join(CPP_PREAMBLE_LINES) + "\n"
        self.header_line_count = len(CPP_PREAMBLE_LINES)

    def compile_and_run_single(self, code_body: str, test_cases: list[dict]) -> dict:
        if not code_body.strip():
            return {
                "compiled": False,
                "pass_all": False,
                "passed_cases": 0,
                "total_cases": len(test_cases),
                "exact_pass_rate": 0.0,
                "err_lines": [1],
                "error_category": "syntax_error",
                "diagnostic_msg": "empty_code",
                "stderr_excerpt": "empty_code",
                "first_failure_detail": None,
            }

        body_line_cnt = max(1, len(code_body.splitlines()))
        with tempfile.TemporaryDirectory(prefix="rlsf_cpp_", dir=self.tmp_root) as tmpdir:
            src_path = os.path.join(tmpdir, "prog.cpp")
            bin_path = os.path.join(tmpdir, "prog.out")
            with open(src_path, "w", encoding="utf-8") as f:
                f.write(self.header_text + code_body + "\n")

            proc = subprocess.Popen(
                ["g++", "-std=c++17", self.opt_flag, "-w", src_path, "-o", bin_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            try:
                _, stderr_text = proc.communicate(timeout=self.compile_timeout_sec)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                return {
                    "compiled": False,
                    "pass_all": False,
                    "passed_cases": 0,
                    "total_cases": len(test_cases),
                    "exact_pass_rate": 0.0,
                    "err_lines": list(range(1, body_line_cnt + 1)),
                    "error_category": "syntax_error",
                    "diagnostic_msg": "compile_timeout",
                    "stderr_excerpt": "compile_timeout",
                    "first_failure_detail": None,
                }

            if proc.returncode != 0:
                err_lines: set[int] = set()
                for m in PROG_CPP_ERR_RE.finditer(stderr_text):
                    rel_ln = int(m.group(1)) - self.header_line_count
                    if 1 <= rel_ln <= body_line_cnt:
                        err_lines.add(rel_ln)
                    elif rel_ln > body_line_cnt:
                        err_lines.add(body_line_cnt)
                if not err_lines:
                    for m in PROG_CPP_REQ_RE.finditer(stderr_text):
                        rel_ln = int(m.group(1)) - self.header_line_count
                        if 1 <= rel_ln <= body_line_cnt:
                            err_lines.add(rel_ln)
                if not err_lines:
                    err_lines.add(body_line_cnt)

                err_cat, diag_msg = classify_cpp_compiler_error(stderr_text, "compile_error")
                return {
                    "compiled": False,
                    "pass_all": False,
                    "passed_cases": 0,
                    "total_cases": len(test_cases),
                    "exact_pass_rate": 0.0,
                    "err_lines": sorted(err_lines),
                    "error_category": err_cat,
                    "diagnostic_msg": diag_msg,
                    "stderr_excerpt": "\n".join(stderr_text.strip().splitlines()[:6])[:600],
                    "first_failure_detail": None,
                }

            if not test_cases:
                raise RuntimeError("C++评测收到空测试用例列表")

            passed = 0
            had_crash = False
            had_timeout = False
            consecutive_timeouts = 0
            first_fail = None

            for tc_idx, tc in enumerate(test_cases):
                if consecutive_timeouts >= 6:
                    # 同一二进制连续6个用例超时说明陷入死循环，剩余用例直接计为超时失败
                    had_timeout = True
                    break
                inp = str(tc.get("input", ""))
                expected = str(tc.get("output", "")).strip()
                run_p = subprocess.Popen(
                    [bin_path],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                try:
                    out_text, run_err = run_p.communicate(input=inp, timeout=self.run_timeout_sec)
                except subprocess.TimeoutExpired:
                    run_p.kill()
                    run_p.communicate()
                    had_timeout = True
                    consecutive_timeouts += 1
                    if first_fail is None:
                        first_fail = {
                            "tc_index": tc_idx,
                            "reason": "timeout",
                            "input": inp[:160],
                            "expected": expected[:160],
                            "actual": "<TIMEOUT>",
                        }
                    continue

                consecutive_timeouts = 0
                if run_p.returncode != 0:
                    had_crash = True
                    if first_fail is None:
                        first_fail = {
                            "tc_index": tc_idx,
                            "reason": f"exit_code_{run_p.returncode}",
                            "input": inp[:160],
                            "expected": expected[:160],
                            "actual": (run_err.strip() or out_text.strip())[:160],
                        }
                    continue

                norm_out = "\n".join(line.strip() for line in out_text.strip().splitlines())
                norm_exp = "\n".join(line.strip() for line in expected.splitlines())
                if norm_out == norm_exp:
                    passed += 1
                elif first_fail is None:
                    first_fail = {
                        "tc_index": tc_idx,
                        "reason": "wrong_output",
                        "input": inp[:160],
                        "expected": norm_exp[:160],
                        "actual": norm_out[:160],
                    }

            total_tc = len(test_cases)
            pass_all = passed == total_tc
            exact_rate = passed / total_tc
            if pass_all:
                err_cat = "passed_all_tests"
                diag_msg = "ok"
            elif had_crash or had_timeout:
                err_cat = "runtime_crash_or_timeout"
                diag_msg = "runtime_timeout" if had_timeout else "runtime_crash"
            else:
                err_cat = "wrong_output_or_boundary_mismatch"
                diag_msg = f"passed_{passed}_of_{total_tc}"

            return {
                "compiled": True,
                "pass_all": pass_all,
                "passed_cases": passed,
                "total_cases": total_tc,
                "exact_pass_rate": exact_rate,
                "err_lines": [],
                "error_category": err_cat,
                "diagnostic_msg": diag_msg,
                "stderr_excerpt": "",
                "first_failure_detail": first_fail,
            }

    def evaluate_batch(
        self,
        responses: list[str],
        offsets_list: list[list[tuple[int, int]]],
        test_suites: list[list[dict]],
        parallel_popen: bool = True,
        max_workers_override: Optional[int] = None,
        boolean_mode: str = "compiler",
    ) -> tuple[list[TokenFeedbackRecord], list[dict], float]:
        t0 = time.perf_counter()
        extracted = [clean_code_with_offset(r) for r in responses]
        bodies = [b for b, _ in extracted]

        eff_workers = max_workers_override if max_workers_override is not None else self.max_workers
        if parallel_popen and len(bodies) > 1 and eff_workers > 1:
            workers = min(eff_workers, len(bodies))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(self.compile_and_run_single, body, ts)
                    for body, ts in zip(bodies, test_suites)
                ]
                exec_results = [fut.result() for fut in futures]
        else:
            exec_results = [self.compile_and_run_single(body, ts) for body, ts in zip(bodies, test_suites)]

        fb_records: list[TokenFeedbackRecord] = []
        for resp_text, (body, body_offset), offsets, ex in zip(
            responses, extracted, offsets_list, exec_results
        ):
            error_spans: list[tuple[int, int]] = []
            compiled = bool(ex["compiled"]) and bool(body.strip())
            if not body.strip():
                error_spans.append((0, max(1, len(resp_text))))
            elif not compiled:
                err_set = set(ex["err_lines"])
                cursor = body_offset
                for idx, ln in enumerate(body.splitlines(keepends=True), start=1):
                    ln_end = cursor + len(ln)
                    if idx in err_set:
                        error_spans.append((cursor, ln_end))
                    cursor = ln_end
                if not error_spans:
                    error_spans.append((body_offset, body_offset + len(body)))

            exact_rate = float(ex["exact_pass_rate"]) if compiled else 0.0
            pass_all = bool(ex["pass_all"]) and compiled
            pos_r, neg_r = resolve_reward_bounds(self.reward_scale, exact_rate, object_valid=compiled)
            tok_r, b_cross = project_char_errors_to_tokens(
                response_text=resp_text,
                offsets=offsets,
                error_spans=error_spans,
                pos_reward=pos_r,
                neg_reward=neg_r,
                eos_ok=compiled,
                boundary_mode=self.boundary_mode,
            )

            if boolean_mode == "compiler":
                scalar_r = 1.0 if compiled else 0.0
            elif boolean_mode == "success":
                scalar_r = 1.0 if pass_all else 0.0
            else:
                raise ValueError(f"不支持的boolean_mode: {boolean_mode}")

            fb_records.append(
                TokenFeedbackRecord(
                    token_rewards=tok_r,
                    scalar_boolean_reward=scalar_r,
                    is_valid=compiled,
                    is_correct=pass_all,
                    exact_pass_rate=exact_rate,
                    passed_cases=int(ex["passed_cases"]),
                    total_cases=int(ex["total_cases"]),
                    boundary_crossing_tokens=b_cross,
                    error_spans=error_spans,
                    error_category=ex["error_category"],
                    diagnostic_msg=ex["diagnostic_msg"],
                )
            )

        return fb_records, exec_results, time.perf_counter() - t0


class PythonAstAssertReasoner:
    # 基于Python AST语法树与沙箱进程并发断言测试的词元级符号推理器
    def __init__(
        self,
        tmp_root: str = TMP_ROOT_DEFAULT,
        reward_scale: str = "0_1_plus_r",
        boundary_mode: str = "majority_overlap",
        run_timeout_sec: float = 2.0,
        max_workers: int = 20,
        python_executable: str = sys.executable,
    ):
        self.tmp_root = tmp_root
        os.makedirs(self.tmp_root, exist_ok=True)
        self.reward_scale = reward_scale
        self.boundary_mode = boundary_mode
        self.run_timeout_sec = run_timeout_sec
        self.max_workers = max_workers
        self.python_executable = python_executable

    def check_single_python(self, code_body: str, test_list: list[str], setup_code: str = "") -> dict:
        if not code_body.strip():
            return {
                "syntax_ok": False,
                "pass_all": False,
                "passed_cases": 0,
                "total_cases": len(test_list),
                "exact_pass_rate": 0.0,
                "err_lines": [1],
                "error_category": "syntax_error",
                "diagnostic_msg": "empty_code",
            }
        try:
            ast.parse(code_body)
        except SyntaxError as exc:
            ln = exc.lineno if exc.lineno is not None else max(1, len(code_body.splitlines()))
            return {
                "syntax_ok": False,
                "pass_all": False,
                "passed_cases": 0,
                "total_cases": len(test_list),
                "exact_pass_rate": 0.0,
                "err_lines": [ln],
                "error_category": "syntax_error",
                "diagnostic_msg": f"SyntaxError_line_{ln}: {exc.msg}",
            }

        if not test_list:
            raise RuntimeError("Python评测收到空断言列表")

        passed = 0
        runtime_err_lines: set[int] = set()
        had_name_or_type = False
        had_crash_or_timeout = False
        last_diag = ""
        prefix_lines = setup_code.strip() + "\n" if setup_code.strip() else ""
        prefix_cnt = len(prefix_lines.splitlines())
        body_cnt = len(code_body.splitlines())

        with tempfile.TemporaryDirectory(prefix="rlsf_py_", dir=self.tmp_root) as tmpdir:
            for idx, assertion in enumerate(test_list):
                script_path = os.path.join(tmpdir, f"t_{idx}.py")
                with open(script_path, "w", encoding="utf-8") as f:
                    f.write(f"{prefix_lines}{code_body}\n{assertion}\n")
                proc = subprocess.Popen(
                    [self.python_executable, "-I", script_path],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                try:
                    _, stderr_text = proc.communicate(timeout=self.run_timeout_sec)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.communicate()
                    had_crash_or_timeout = True
                    last_diag = "timeout"
                    continue

                if proc.returncode == 0:
                    passed += 1
                else:
                    for m in re.finditer(r'File ".*?", line (\d+)', stderr_text):
                        raw_ln = int(m.group(1)) - prefix_cnt
                        if 1 <= raw_ln <= body_cnt:
                            runtime_err_lines.add(raw_ln)
                    tail_line = stderr_text.strip().splitlines()[-1] if stderr_text.strip() else "AssertionError"
                    last_diag = tail_line[:200]
                    if any(k in tail_line for k in ("NameError", "TypeError", "AttributeError", "UnboundLocalError", "ImportError")):
                        had_name_or_type = True
                    elif "AssertionError" not in tail_line:
                        had_crash_or_timeout = True

        total_tc = len(test_list)
        pass_all = passed == total_tc
        exact_rate = passed / total_tc
        if pass_all:
            err_cat = "passed_all_tests"
            diag = "ok"
        elif had_name_or_type:
            err_cat = "undeclared_or_type_error"
            diag = last_diag
        elif had_crash_or_timeout:
            err_cat = "runtime_crash_or_timeout"
            diag = last_diag
        else:
            err_cat = "wrong_output_or_boundary_mismatch"
            diag = last_diag or f"passed_{passed}_of_{total_tc}"

        return {
            "syntax_ok": True,
            "pass_all": pass_all,
            "passed_cases": passed,
            "total_cases": total_tc,
            "exact_pass_rate": exact_rate,
            "err_lines": sorted(runtime_err_lines) if not pass_all else [],
            "error_category": err_cat,
            "diagnostic_msg": diag,
        }

    def evaluate_batch(
        self,
        responses: list[str],
        offsets_list: list[list[tuple[int, int]]],
        test_lists: list[list[str]],
        setup_codes: Optional[list[str]] = None,
    ) -> tuple[list[TokenFeedbackRecord], list[dict], float]:
        t0 = time.perf_counter()
        if setup_codes is None:
            setup_codes = [""] * len(responses)
        extracted = [clean_code_with_offset(r) for r in responses]
        bodies = [b for b, _ in extracted]

        workers = min(self.max_workers, max(1, len(bodies)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(self.check_single_python, b, tl, sc)
                for b, tl, sc in zip(bodies, test_lists, setup_codes)
            ]
            exec_results = [fut.result() for fut in futures]

        fb_records: list[TokenFeedbackRecord] = []
        for resp_text, (body, body_offset), offsets, ex in zip(
            responses, extracted, offsets_list, exec_results
        ):
            error_spans: list[tuple[int, int]] = []
            if not body.strip():
                error_spans.append((0, max(1, len(resp_text))))
            elif ex["err_lines"]:
                err_set = set(ex["err_lines"])
                cursor = body_offset
                for idx, ln in enumerate(body.splitlines(keepends=True), start=1):
                    ln_end = cursor + len(ln)
                    if idx in err_set:
                        error_spans.append((cursor, ln_end))
                    cursor = ln_end

            syntax_ok = bool(ex["syntax_ok"])
            exact_rate = float(ex["exact_pass_rate"]) if syntax_ok else 0.0
            pass_all = bool(ex["pass_all"])
            pos_r, neg_r = resolve_reward_bounds(self.reward_scale, exact_rate, object_valid=syntax_ok)
            tok_r, b_cross = project_char_errors_to_tokens(
                response_text=resp_text,
                offsets=offsets,
                error_spans=error_spans,
                pos_reward=pos_r,
                neg_reward=neg_r,
                eos_ok=syntax_ok and (exact_rate > 0.0),
                boundary_mode=self.boundary_mode,
            )
            fb_records.append(
                TokenFeedbackRecord(
                    token_rewards=tok_r,
                    scalar_boolean_reward=1.0 if syntax_ok else 0.0,
                    is_valid=syntax_ok,
                    is_correct=pass_all,
                    exact_pass_rate=exact_rate,
                    passed_cases=int(ex["passed_cases"]),
                    total_cases=int(ex["total_cases"]),
                    boundary_crossing_tokens=b_cross,
                    error_spans=error_spans,
                    error_category=ex["error_category"],
                    diagnostic_msg=ex["diagnostic_msg"],
                )
            )
        return fb_records, exec_results, time.perf_counter() - t0


def load_fast_tokenizer(model_path: str):
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    if not tok.is_fast:
        raise RuntimeError(f"分词器不支持Fast Offset Mapping: {model_path}")
    if tok.eos_token_id is None:
        tok.eos_token = "</s>"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_code_causal_lm(
    model_path: str,
    tokenizer,
    attn_implementation: Optional[str] = None,
) -> torch.nn.Module:
    kwargs = {
        "torch_dtype": torch.bfloat16,
        "device_map": {"": 0},
        "trust_remote_code": True,
    }
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if model.config.eos_token_id is None and tokenizer.eos_token_id is not None:
        model.config.eos_token_id = tokenizer.eos_token_id
    model.config.use_cache = True
    return model


def build_code_lora_config(r: int = 16, alpha: int = 16, dropout: float = 0.05) -> LoraConfig:
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )


@torch.no_grad()
def generate_code_batch(
    model: torch.nn.Module,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int = 256,
    do_sample: bool = False,
    temperature: float = 0.0,
    top_p: float = 1.0,
    num_return_sequences: int = 1,
    stop_strings: Optional[list[str]] = None,
) -> list[str]:
    gen_model = model.pretrained_model if isinstance(model, AutoModelForCausalLMWithValueHead) else model
    was_training = gen_model.training
    was_gc = getattr(gen_model, "is_gradient_checkpointing", False)
    if was_gc and hasattr(gen_model, "gradient_checkpointing_disable"):
        gen_model.gradient_checkpointing_disable()
    gen_model.eval()
    prev_cache = getattr(gen_model.config, "use_cache", True)
    gen_model.config.use_cache = True

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536)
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
        "use_cache": True,
    }
    if do_sample and temperature > 0.0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    else:
        gen_kwargs["do_sample"] = False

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
    gen_model.config.use_cache = prev_cache
    if was_gc and hasattr(gen_model, "gradient_checkpointing_enable"):
        gen_model.gradient_checkpointing_enable()
    if was_training:
        gen_model.train()
    return decoded


def tokenize_response_with_offsets(
    tokenizer,
    response_text: str,
    max_resp_tokens: int,
) -> tuple[list[int], list[tuple[int, int]]]:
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


def train_code_sft_lora(
    base_model_path: str,
    tokenizer,
    train_pairs: list[tuple[str, str]],
    save_adapter_dir: str,
    cfg: CodeSFTConfig,
) -> tuple[torch.nn.Module, list[dict]]:
    # 执行无截断完整程序的LoRA监督微调并支持微批次梯度累积适配24GB显存
    base_model = load_code_causal_lm(base_model_path, tokenizer)
    if cfg.gradient_checkpointing:
        base_model.config.use_cache = False
        base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    lora_cfg = build_code_lora_config(cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout)
    model = get_peft_model(base_model, lora_cfg)
    model.train()

    encoded_samples = []
    eos_id = tokenizer.eos_token_id
    for prompt_text, target_text in train_pairs:
        p_ids = tokenizer(prompt_text, add_special_tokens=True, truncation=False)["input_ids"]
        r_ids = tokenizer(target_text, add_special_tokens=False, truncation=False)["input_ids"]
        if not r_ids:
            continue
        if r_ids[-1] != eos_id:
            r_ids = r_ids + [eos_id]
        if len(p_ids) + len(r_ids) > cfg.max_seq_len:
            continue
        full_ids = p_ids + r_ids
        labels = [-100] * len(p_ids) + r_ids
        encoded_samples.append((full_ids, labels))

    if len(encoded_samples) < 20:
        raise RuntimeError(f"SFT有效完整样本数不足: {len(encoded_samples)}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.learning_rate, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(encoded_samples) / cfg.batch_size) * cfg.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=cfg.learning_rate * 0.1
    )

    pad_id = tokenizer.pad_token_id
    history: list[dict] = []
    step_idx = 0
    t_start = time.perf_counter()

    for epoch in range(cfg.epochs):
        perm = torch.randperm(len(encoded_samples)).tolist()
        for start in range(0, len(perm), cfg.batch_size):
            batch_indices = perm[start : start + cfg.batch_size]
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for m_start in range(0, len(batch_indices), cfg.micro_batch_size):
                sub_idx = batch_indices[m_start : m_start + cfg.micro_batch_size]
                max_len = max(len(encoded_samples[i][0]) for i in sub_idx)
                inp_b, msk_b, lbl_b = [], [], []
                for i in sub_idx:
                    ids, lbs = encoded_samples[i]
                    pad_len = max_len - len(ids)
                    inp_b.append(ids + [pad_id] * pad_len)
                    msk_b.append([1] * len(ids) + [0] * pad_len)
                    lbl_b.append(lbs + [-100] * pad_len)

                inp_t = torch.tensor(inp_b, dtype=torch.long, device="cuda:0")
                msk_t = torch.tensor(msk_b, dtype=torch.long, device="cuda:0")
                lbl_t = torch.tensor(lbl_b, dtype=torch.long, device="cuda:0")

                outputs = model(input_ids=inp_t, attention_mask=msk_t, labels=lbl_t, use_cache=False)
                weight = len(sub_idx) / len(batch_indices)
                scaled_loss = outputs.loss * weight
                scaled_loss.backward()
                accum_loss += float(outputs.loss.item()) * weight

            torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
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

    os.makedirs(save_adapter_dir, exist_ok=True)
    model.save_pretrained(save_adapter_dir)
    if cfg.gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_disable"):
        base_model.gradient_checkpointing_disable()
    merged_eval = model.merge_and_unload()
    merged_eval.config.use_cache = True
    merged_eval.eval()
    return merged_eval, history


def load_code_vh_policy_from_sft(
    base_model_path: str,
    sft_adapter_dir: Optional[str],
    tokenizer,
    lora_r: int = 16,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    gradient_checkpointing: bool = False,
    attn_implementation: Optional[str] = None,
    zero_init_vhead: bool = True,
) -> AutoModelForCausalLMWithValueHead:
    # 合并SFT适配器为冻结参考基座模型并支持零初始化线性价值头
    base = load_code_causal_lm(base_model_path, tokenizer, attn_implementation=attn_implementation)
    if sft_adapter_dir is not None:
        sft_peft = PeftModel.from_pretrained(base, sft_adapter_dir)
        base = sft_peft.merge_and_unload()
        if hasattr(base, "peft_config"):
            delattr(base, "peft_config")

    if gradient_checkpointing:
        base.config.use_cache = False
        base.gradient_checkpointing_enable()
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()

    rl_lora = build_code_lora_config(lora_r, lora_alpha, lora_dropout)
    peft_policy = get_peft_model(base, rl_lora)
    vh_model = AutoModelForCausalLMWithValueHead.from_pretrained(peft_policy)
    vh_model.to("cuda:0")
    vh_model.v_head.to(dtype=torch.float32, device="cuda:0")
    if zero_init_vhead and hasattr(vh_model.v_head, "summary"):
        torch.nn.init.zeros_(vh_model.v_head.summary.weight)
        if vh_model.v_head.summary.bias is not None:
            torch.nn.init.zeros_(vh_model.v_head.summary.bias)
    return vh_model


def load_code_eval_policy_from_ckpts(
    base_model_path: str,
    tokenizer,
    sft_adapter_dir: str,
    rl_adapter_dir: str = "",
    attn_implementation: Optional[str] = None,
) -> torch.nn.Module:
    base = load_code_causal_lm(base_model_path, tokenizer, attn_implementation=attn_implementation)
    sft_model = PeftModel.from_pretrained(base, sft_adapter_dir)
    merged = sft_model.merge_and_unload()
    if hasattr(merged, "peft_config"):
        delattr(merged, "peft_config")
    if not rl_adapter_dir:
        merged.config.use_cache = True
        merged.eval()
        return merged
    rl_peft = PeftModel.from_pretrained(merged, rl_adapter_dir)
    rl_merged = rl_peft.merge_and_unload()
    rl_merged.config.use_cache = True
    rl_merged.eval()
    return rl_merged


def forward_logprobs_and_values_micro(
    vh_model: AutoModelForCausalLMWithValueHead,
    full_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: list[int],
    resp_lens: list[int],
    max_resp_len: int,
    use_ref: bool = False,
    detach_value_hidden: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    # 使用融合交叉熵算子提取动作对数概率并隔离价值头梯度回传
    bsz = full_ids.size(0)
    logprobs_out = torch.zeros((bsz, max_resp_len), dtype=torch.float32, device=full_ids.device)
    values_out = (
        None
        if use_ref
        else torch.zeros((bsz, max_resp_len), dtype=torch.float32, device=full_ids.device)
    )

    if use_ref:
        with torch.no_grad():
            with vh_model.pretrained_model.disable_adapter():
                out = vh_model.pretrained_model(
                    input_ids=full_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
                logits = out.logits
        last_hidden = None
    else:
        captured_hidden: list[torch.Tensor] = []
        out_emb = vh_model.pretrained_model.get_output_embeddings()
        handle = None
        if out_emb is not None:
            def _pre_hook(_mod, args):
                captured_hidden.append(args[0])
            handle = out_emb.register_forward_pre_hook(_pre_hook)
        try:
            out = vh_model.pretrained_model(
                input_ids=full_ids,
                attention_mask=attention_mask,
                output_hidden_states=(out_emb is None),
                use_cache=False,
            )
        finally:
            if handle is not None:
                handle.remove()
        logits = out.logits
        last_hidden = captured_hidden[-1] if captured_hidden else out.hidden_states[-1]

    for i in range(bsz):
        lp = prompt_lens[i]
        lr = resp_lens[i]
        slice_logits = logits[i, lp - 1 : lp - 1 + lr, :].float()
        target_ids = full_ids[i, lp : lp + lr]
        logprobs_out[i, :lr] = -F.cross_entropy(slice_logits, target_ids, reduction="none")
        if values_out is not None and last_hidden is not None:
            h_slice = last_hidden[i, lp - 1 : lp - 1 + lr, :]
            if detach_value_hidden:
                h_slice = h_slice.detach()
            v_pred = vh_model.v_head(h_slice.float()).squeeze(-1)
            values_out[i, :lr] = v_pred

    return logprobs_out, values_out


@torch.no_grad()
def compute_logprobs_and_values_chunked(
    vh_model: AutoModelForCausalLMWithValueHead,
    full_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: list[int],
    resp_lens: list[int],
    max_resp_len: int,
    use_ref: bool = False,
    chunk_size: int = 4,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    bsz = full_ids.size(0)
    lp_all = torch.zeros((bsz, max_resp_len), dtype=torch.float32, device=full_ids.device)
    val_all = (
        None
        if use_ref
        else torch.zeros((bsz, max_resp_len), dtype=torch.float32, device=full_ids.device)
    )
    for start in range(0, bsz, chunk_size):
        end = min(bsz, start + chunk_size)
        sub_lp, sub_val = forward_logprobs_and_values_micro(
            vh_model=vh_model,
            full_ids=full_ids[start:end],
            attention_mask=attention_mask[start:end],
            prompt_lens=prompt_lens[start:end],
            resp_lens=resp_lens[start:end],
            max_resp_len=max_resp_len,
            use_ref=use_ref,
            detach_value_hidden=True,
        )
        lp_all[start:end] = sub_lp
        if val_all is not None and sub_val is not None:
            val_all[start:end] = sub_val
    return lp_all, val_all


def train_code_ppo_symbolic(
    vh_model: AutoModelForCausalLMWithValueHead,
    tokenizer,
    train_items: list[dict],
    feedback_fn: Callable[[list[dict], list[str], list[list[tuple[int, int]]]], list[TokenFeedbackRecord]],
    feedback_mode: str,
    cfg: CodeRLSFPPOConfig,
    stop_strings: Optional[list[str]] = None,
) -> list[dict]:
    # 执行支持双学习率Actor-Critic与微批次梯度累积的词元级向量PPO训练
    if feedback_mode not in ("boolean", "rlsf"):
        raise ValueError(f"feedback_mode必须为boolean或rlsf，当前为: {feedback_mode}")

    lora_params = [p for n, p in vh_model.named_parameters() if p.requires_grad and "v_head" not in n]
    vhead_params = [p for n, p in vh_model.named_parameters() if p.requires_grad and "v_head" in n]
    if not lora_params or not vhead_params:
        raise RuntimeError("PPO可训练LoRA参数或价值头参数为空")

    if cfg.single_optimizer_group:
        trainable_all = [p for p in vh_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_all, lr=cfg.learning_rate, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": cfg.learning_rate, "weight_decay": 0.01},
                {"params": vhead_params, "lr": cfg.vhead_learning_rate, "weight_decay": 0.0},
            ]
        )

    pad_id = tokenizer.pad_token_id
    history: list[dict] = []
    t_start = time.perf_counter()

    n_items = len(train_items)
    if n_items == 0:
        raise RuntimeError("PPO训练集为空")

    if cfg.shuffle_length_buckets:
        sorted_by_len = sorted(train_items, key=lambda x: len(x["prompt"]))
        bsz_p = cfg.rollout_prompts_per_step
        grouped_batches = [
            sorted_by_len[i : i + bsz_p]
            for i in range(0, len(sorted_by_len), bsz_p)
            if len(sorted_by_len[i : i + bsz_p]) == bsz_p
        ]
        if not grouped_batches:
            grouped_batches = [[train_items[j % n_items] for j in range(bsz_p)]]
        batch_rng = random.Random(1009 + n_items)
        batch_rng.shuffle(grouped_batches)
    else:
        bsz_p = cfg.rollout_prompts_per_step
        grouped_batches = []

    seq_cursor = 0
    for step in range(1, cfg.total_ppo_steps + 1):
        step_t0 = time.perf_counter()
        if cfg.shuffle_length_buckets:
            batch_items = grouped_batches[(step - 1) % len(grouped_batches)]
        else:
            batch_items = [train_items[(seq_cursor + k) % n_items] for k in range(bsz_p)]
            seq_cursor += bsz_p

        prompts = [it["prompt"] for it in batch_items]
        raw_responses = generate_code_batch(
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
            p_ids = tokenizer(it["prompt"], add_special_tokens=True, truncation=True, max_length=1024)["input_ids"]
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

        full_batch, attn_batch, resp_mask_batch = [], [], []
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
                ext_rewards[i, lr - 1] = float(fb.scalar_boolean_reward)
            else:
                tok_t = torch.tensor(fb.token_rewards, dtype=torch.float32, device="cuda:0")
                ext_rewards[i, :lr] = (1.0 - cfg.rlsf_gamma) * tok_t
                ext_rewards[i, lr - 1] += cfg.rlsf_eos_bonus * tok_t[-1]

        full_ids_t = torch.tensor(full_batch, dtype=torch.long, device="cuda:0")
        attn_mask_t = torch.tensor(attn_batch, dtype=torch.long, device="cuda:0")
        resp_mask_t = torch.tensor(resp_mask_batch, dtype=torch.float32, device="cuda:0")

        vh_model.eval()
        eval_chunk = 2 if cfg.gradient_checkpointing else 4
        old_logprobs, old_values = compute_logprobs_and_values_chunked(
            vh_model, full_ids_t, attn_mask_t, prompt_lens, resp_lens, max_resp_len, use_ref=False, chunk_size=eval_chunk
        )
        ref_logprobs, _ = compute_logprobs_and_values_chunked(
            vh_model, full_ids_t, attn_mask_t, prompt_lens, resp_lens, max_resp_len, use_ref=True, chunk_size=eval_chunk
        )

        kl_per_token = (old_logprobs - ref_logprobs) * resp_mask_t
        total_rewards = (ext_rewards - cfg.kl_coef * kl_per_token) * resp_mask_t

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
                mb_mask_total = resp_mask_t[mb_idx].sum().clamp(min=1.0)
                optimizer.zero_grad(set_to_none=True)

                step_pg_val = 0.0
                step_vf_val = 0.0
                for micro_s in range(0, len(mb_idx), cfg.micro_batch_size):
                    sub_idx = mb_idx[micro_s : micro_s + cfg.micro_batch_size]
                    sub_max_full = max(prompt_lens[j] + resp_lens[j] for j in sub_idx)
                    sub_max_resp = max(resp_lens[j] for j in sub_idx)

                    sub_full = full_ids_t[sub_idx, :sub_max_full]
                    sub_attn = attn_mask_t[sub_idx, :sub_max_full]
                    sub_pl = [prompt_lens[j] for j in sub_idx]
                    sub_rl = [resp_lens[j] for j in sub_idx]

                    new_lp, new_val = forward_logprobs_and_values_micro(
                        vh_model=vh_model,
                        full_ids=sub_full,
                        attention_mask=sub_attn,
                        prompt_lens=sub_pl,
                        resp_lens=sub_rl,
                        max_resp_len=sub_max_resp,
                        use_ref=False,
                        detach_value_hidden=(not cfg.single_optimizer_group),
                    )
                    sub_mask = resp_mask_t[sub_idx, :sub_max_resp]
                    sub_old_lp = old_logprobs[sub_idx, :sub_max_resp]
                    sub_old_val = old_values[sub_idx, :sub_max_resp]
                    sub_adv = advantages[sub_idx, :sub_max_resp]
                    sub_ret = returns[sub_idx, :sub_max_resp]

                    log_ratio = (new_lp - sub_old_lp) * sub_mask
                    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))

                    pg_loss1 = -sub_adv * ratio
                    pg_loss2 = -sub_adv * torch.clamp(ratio, 1.0 - cfg.clip_range, 1.0 + cfg.clip_range)
                    pg_micro = (torch.max(pg_loss1, pg_loss2) * sub_mask).sum() / mb_mask_total

                    v_clipped = sub_old_val + torch.clamp(new_val - sub_old_val, -cfg.clip_range, cfg.clip_range)
                    vf_loss1 = (new_val - sub_ret) ** 2
                    vf_loss2 = (v_clipped - sub_ret) ** 2
                    vf_micro = 0.5 * (torch.max(vf_loss1, vf_loss2) * sub_mask).sum() / mb_mask_total

                    loss = pg_micro + cfg.vf_coef * vf_micro
                    loss.backward()
                    step_pg_val += float(pg_micro.detach().item())
                    step_vf_val += float(vf_micro.detach().item())

                torch.nn.utils.clip_grad_norm_(lora_params, cfg.grad_clip)
                torch.nn.utils.clip_grad_norm_(vhead_params, cfg.grad_clip)
                optimizer.step()

                total_pg_loss += step_pg_val
                total_vf_loss += step_vf_val
                update_cnt += 1

        vh_model.eval()
        raw_tok_means = [sum(f.token_rewards) / max(1, len(f.token_rewards)) for f in fb_results]
        mean_tok_rew = sum(raw_tok_means) / bsz
        mean_scalar_rew = sum(f.scalar_boolean_reward for f in fb_results) / bsz
        valid_rate = sum(1 for f in fb_results if f.is_valid) / bsz
        correct_rate = sum(1 for f in fb_results if f.is_correct) / bsz
        mean_pass = sum(f.exact_pass_rate for f in fb_results) / bsz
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
                f"valid={rec['valid_rate']:.3f} pass={rec['mean_pass_rate']:.3f} corr={rec['correct_rate']:.3f} "
                f"tok_r={rec['mean_token_reward']:.3f} kl={rec['mean_kl']:.4f} "
                f"len={rec['mean_response_tokens']:.1f} mem={rec['gpu_max_allocated_gb']}GB t={rec['elapsed_sec']}s",
                flush=True,
            )

    return history


def build_spoc_disjoint_splits(
    spoc_dir: Path,
    seed: int = 42,
    sft_prob_count: int = 240,
    rl_max_samples: int = 1600,
) -> tuple[list[dict], list[dict], list[dict]]:
    # 按probid严格隔离SFT预热题库与未见RL探索题库并加载全量1778条TESTP测试集
    rng = random.Random(seed)
    train_all = load_jsonl(spoc_dir / "train_full.jsonl")
    test_all = load_jsonl(spoc_dir / "testp_full.jsonl")
    if len(test_all) != 1778:
        raise RuntimeError(f"SPoC官方TESTP样本数必须为1778，当前为: {len(test_all)}")

    by_prob: dict[str, list[dict]] = defaultdict(list)
    for row in train_all:
        n_ln = int(row.get("num_lines", 15))
        if 4 <= n_ln <= 36 and len(row.get("gold_code", "")) <= 1400:
            by_prob[str(row["probid"])].append(row)

    prob_ids = sorted(by_prob.keys())
    rng.shuffle(prob_ids)
    sft_probs = prob_ids[:sft_prob_count]
    rl_probs = prob_ids[sft_prob_count:]

    sft_rows: list[dict] = []
    for pid in sft_probs:
        sft_rows.extend(by_prob[pid][:2])
    rng.shuffle(sft_rows)

    rl_pool: list[dict] = []
    for pid in rl_probs:
        short_clean = [r for r in by_prob[pid] if int(r.get("num_lines", 15)) <= 26 and len(r.get("gold_code", "")) <= 920]
        rl_pool.extend(short_clean[:6])
    rng.shuffle(rl_pool)
    rl_rows = rl_pool[:rl_max_samples]
    return sft_rows, rl_rows, test_all


def summarize_error_taxonomy(per_sample_records: list[dict], total_n: int) -> dict:
    # 统计四类互斥完备错误计数与精确比例并强校验分子分母闭合关系
    cats = [
        "syntax_error",
        "undeclared_or_type_error",
        "runtime_crash_or_timeout",
        "wrong_output_or_boundary_mismatch",
    ]
    counts = Counter(r["error_category"] for r in per_sample_records)
    passed_cnt = int(counts.get("passed_all_tests", 0))
    failed_cnt = total_n - passed_cnt

    cat_sum = sum(int(counts.get(c, 0)) for c in cats)
    if passed_cnt + cat_sum != total_n:
        raise RuntimeError(
            f"错误分类计数未闭合: passed={passed_cnt}, cat_sum={cat_sum}, total={total_n}"
        )

    breakdown = {}
    for c in cats:
        cnt = int(counts.get(c, 0))
        breakdown[c] = {
            "count": cnt,
            "failed_denominator": failed_cnt,
            "total_denominator": total_n,
            "share_of_failures_pct": round((cnt / failed_cnt) * 100.0, 2) if failed_cnt > 0 else 0.0,
            "share_of_total_pct": round((cnt / total_n) * 100.0, 2),
        }

    return {
        "total_samples": total_n,
        "passed_all_count": passed_cnt,
        "failed_total_count": failed_cnt,
        "categories": breakdown,
    }


@torch.no_grad()
def evaluate_spoc_full_testp(
    model: torch.nn.Module,
    tokenizer,
    test_rows: list[dict],
    test_suites: list[list[dict]],
    reasoner: ParallelCppReasoner,
    batch_size: int = 48,
    max_new_tokens: int = 640,
    stop_strings: Optional[list[str]] = None,
) -> tuple[dict, list[dict]]:
    # 按提示BPE词元数排序分批并按1.20倍词元上限解码，彻底消除长函数截断与填充浪费
    t_gen0 = time.perf_counter()
    n = len(test_rows)
    prompt_tok_lens = [
        len(tokenizer(r["prompt"], add_special_tokens=False)["input_ids"])
        for r in test_rows
    ]
    indexed_prompts = sorted(
        zip(range(n), (r["prompt"] for r in test_rows), prompt_tok_lens),
        key=lambda x: x[2],
    )
    preds = [""] * n

    done_cnt = 0
    cursor_idx = 0
    b_idx = 0
    while cursor_idx < n:
        b_idx += 1
        peek_toks = indexed_prompts[cursor_idx][2]
        if peek_toks > 520:
            cur_bsz = max(12, batch_size // 3)
        elif peek_toks > 320:
            cur_bsz = max(16, batch_size // 2)
        else:
            cur_bsz = batch_size
        sub = indexed_prompts[cursor_idx : cursor_idx + cur_bsz]
        cursor_idx += len(sub)
        orig_indices = [x[0] for x in sub]
        sub_prompts = [x[1] for x in sub]
        max_ptoks = max(x[2] for x in sub)
        dyn_max_new = min(max_new_tokens, max(160, int(max_ptoks * 1.20) + 28))

        outs = generate_code_batch(
            model=model,
            tokenizer=tokenizer,
            prompts=sub_prompts,
            max_new_tokens=dyn_max_new,
            do_sample=False,
            stop_strings=stop_strings,
        )
        for oi, text in zip(orig_indices, outs):
            preds[oi] = text
        done_cnt += len(sub)
        if b_idx == 1 or b_idx % 8 == 0 or done_cnt == n:
            print(
                f"[Eval-TESTP] batch={b_idx} ({done_cnt}/{n}) bsz={len(sub)} ptok={max_ptoks} dyn_tok={dyn_max_new} elapsed={time.perf_counter()-t_gen0:.1f}s",
                flush=True,
            )
    gen_sec = time.perf_counter() - t_gen0

    offsets_list = [tokenize_response_with_offsets(tokenizer, p, max_new_tokens + 4)[1] for p in preds]
    fb_list, exec_details, eval_sec = reasoner.evaluate_batch(
        preds, offsets_list, test_suites, parallel_popen=True, boolean_mode="compiler"
    )

    n = len(test_rows)
    num_probs = len({str(r["probid"]) for r in test_rows})
    comp_hits = sum(1 for fb in fb_list if fb.is_valid)
    pass1_hits = sum(1 for fb in fb_list if fb.is_correct)
    fcorr_exact_sum = sum(fb.exact_pass_rate for fb in fb_list)
    passed_tc_total = sum(fb.passed_cases for fb in fb_list)
    total_tc_total = sum(fb.total_cases for fb in fb_list)
    resp_tok_lens = [len(offs) for offs in offsets_list]

    per_sample: list[dict] = []
    for idx, (row, pred_code, fb, ex) in enumerate(zip(test_rows, preds, fb_list, exec_details)):
        per_sample.append(
            {
                "index": idx,
                "probid": str(row["probid"]),
                "subid": str(row["subid"]),
                "num_lines_gold": int(row.get("num_lines", len(row["gold_code"].splitlines()))),
                "compiled": fb.is_valid,
                "pass_all": fb.is_correct,
                "passed_cases": fb.passed_cases,
                "total_cases": fb.total_cases,
                "exact_pass_rate": fb.exact_pass_rate,
                "error_category": fb.error_category,
                "diagnostic_msg": fb.diagnostic_msg,
                "err_lines": ex["err_lines"],
                "stderr_excerpt": ex["stderr_excerpt"],
                "first_failure_detail": ex["first_failure_detail"],
                "generated_code": pred_code,
            }
        )

    taxonomy = summarize_error_taxonomy(per_sample, n)
    metrics = {
        "num_samples": n,
        "num_problems": num_probs,
        "denominator": n,
        "comp_hit_count": comp_hits,
        "pass1_hit_count": pass1_hits,
        "fcorr_exact_sum": round(fcorr_exact_sum, 6),
        "passed_testcases_total": passed_tc_total,
        "total_testcases_total": total_tc_total,
        "comp_acc_pct": round((comp_hits / n) * 100.0, 2),
        "fcorr_acc_pct": round((fcorr_exact_sum / n) * 100.0, 2),
        "pass_at_1_pct": round((pass1_hits / n) * 100.0, 2),
        "mean_response_tokens": round(sum(resp_tok_lens) / max(1, n), 2),
        "generation_sec": round(gen_sec, 2),
        "eval_popen_sec": round(eval_sec, 2),
        "error_taxonomy": taxonomy,
    }
    return metrics, per_sample
