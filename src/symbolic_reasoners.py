from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
import ast
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from tokenize import TokenError
from typing import Optional, Union

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
import sympy
from sympy.parsing.sympy_parser import parse_expr


RDLogger.DisableLog("rdApp.*")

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

NUMBER_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?(?:/\d+)?")
GPP_ERR_LINE_RE = re.compile(r":(\d+):\d+:\s*error:")


@dataclass
class TokenFeedbackResult:
    token_rewards: list[float]
    scalar_boolean_reward: float
    is_valid: bool
    is_correct: bool
    pass_rate: float
    boundary_crossing_tokens: int
    error_spans: list[tuple[int, int]]
    certificate_summary: str


def resolve_reward_bounds(
    reward_scale: str,
    pass_rate: float,
    object_valid: bool = True,
) -> tuple[float, float]:
    # 根据奖励分值区间配置及整体合法状态计算正负词元的目标分值
    if reward_scale == "0_1":
        return (1.0 if object_valid else 0.4), 0.0
    if reward_scale == "neg1_1":
        return (1.0 if object_valid else 0.2), -1.0
    if reward_scale == "0_1_plus_r":
        if object_valid:
            return 1.0 + float(pass_rate), 0.0
        return 0.4, 0.0
    raise ValueError(f"不支持的reward_scale配置: {reward_scale}")


def project_char_errors_to_tokens(
    response_text: str,
    offsets: list[tuple[int, int]],
    error_spans: list[tuple[int, int]],
    pos_reward: float,
    neg_reward: float,
    eos_ok: bool,
    boundary_mode: str = "any_overlap",
) -> tuple[list[float], int]:
    # 将字符级错误区间投影为与响应词元等长的稠密奖励向量并统计跨边界子词数量
    n_chars = len(response_text)
    char_err = [False] * n_chars
    for s, e in error_spans:
        cs = max(0, min(n_chars, s))
        ce = max(0, min(n_chars, e))
        for idx in range(cs, ce):
            char_err[idx] = True

    if boundary_mode == "segment_broadcast" and any(char_err):
        # 粗粒度广播策略把含错逻辑段整段标记为错误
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
        # 若分词器未单独附加零长EOS词元则按论文约定在最末词元体现整体正确性门控
        rewards[-1] = neg_reward

    return rewards, boundary_crossing


def parse_rational_str(num_str: str) -> Optional[Fraction]:
    # 将整数或小数或分数文本安全解析为精确有理数
    s = num_str.strip()
    if not s:
        return None
    if re.fullmatch(r"-?\d+", s):
        return Fraction(int(s), 1)
    if re.fullmatch(r"-?\d+/\d+", s):
        num, den = s.split("/")
        if int(den) == 0:
            return None
        return Fraction(int(num), int(den))
    if re.fullmatch(r"-?\d+\.\d+", s):
        return Fraction(s)
    return None


def eval_sympy_rational(expr_text: str) -> tuple[Optional[Fraction], str]:
    # 调用SymPy验证算术表达式语法并返回精确有理数值
    cleaned = expr_text.replace("×", "*").replace("÷", "/").strip()
    if not cleaned:
        return None, "empty_expr"
    if not re.fullmatch(r"[0-9+\-*/().\s]+", cleaned):
        return None, "illegal_char"
    if re.search(r"\d\s+\d", cleaned):
        return None, "missing_operator"
    try:
        sym_val = parse_expr(cleaned, evaluate=True)
        simplified = sympy.simplify(sym_val)
    except (SyntaxError, TokenError, ValueError, TypeError, ZeroDivisionError):
        return None, "sympy_syntax_error"

    if simplified.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo):
        return None, "division_by_zero"
    if not simplified.is_rational:
        if simplified.is_number:
            approx = Fraction(float(simplified)).limit_denominator(10000)
            if abs(float(simplified) - float(approx)) < 1e-6:
                return approx, "ok"
        return None, "non_rational"
    return Fraction(int(simplified.p), int(simplified.q)), "ok"


def verify_game24_equation(puzzle_numbers: list[str], candidate_text: str) -> bool:
    # 校验终局算术表达式是否严格使用给定4个数字各一次且SymPy求值等于24
    lines = [ln.strip() for ln in candidate_text.strip().splitlines() if ln.strip()]
    if not lines:
        return False
    last_line = lines[-1]
    lower = last_line.lower()
    if "answer:" in lower:
        idx = lower.rfind("answer:")
        last_line = last_line[idx + len("answer:") :].strip()
    expr_part = last_line.split("=")[0].strip()
    used_nums = re.findall(r"\d+(?:\.\d+)?", expr_part)
    target_counter = Counter(str(Fraction(x)) for x in puzzle_numbers)
    used_counter = Counter()
    for u in used_nums:
        frac = parse_rational_str(u)
        if frac is None:
            return False
        used_counter[str(frac)] += 1
    if used_counter != target_counter:
        return False
    val, status = eval_sympy_rational(expr_part)
    return status == "ok" and val == Fraction(24, 1)


class Game24SymbolicReasoner:
    # 基于SymPy与正则多重集规则生成24点ToT步骤词元级符号反馈
    def __init__(self, reward_scale: str = "0_1", boundary_mode: str = "any_overlap"):
        self.reward_scale = reward_scale
        self.boundary_mode = boundary_mode

    def score_propose_response(
        self,
        current_numbers_str: str,
        response_text: str,
        offsets: list[tuple[int, int]],
    ) -> TokenFeedbackResult:
        avail_fracs: list[Fraction] = []
        for tok in current_numbers_str.strip().split():
            fr = parse_rational_str(tok)
            if fr is not None:
                avail_fracs.append(fr)
        avail_counter = Counter(avail_fracs)

        error_spans: list[tuple[int, int]] = []
        valid_lines = 0
        total_nonempty_lines = 0
        cert_notes: list[str] = []
        seen_canonical_steps: set[str] = set()

        cursor = 0
        raw_lines = response_text.splitlines(keepends=True)
        if not raw_lines:
            error_spans.append((0, len(response_text)))
            cert_notes.append("empty_response")

        for line_raw in raw_lines:
            line_start = cursor
            line_end = cursor + len(line_raw)
            cursor = line_end
            stripped = line_raw.strip()
            if not stripped:
                continue
            total_nonempty_lines += 1

            canon_line = re.sub(r"\s+", " ", stripped)
            if canon_line in seen_canonical_steps:
                error_spans.append((line_start, line_end))
                cert_notes.append("duplicate_step")
                continue
            seen_canonical_steps.add(canon_line)

            # 匹配形如 a + b = c (left: x y z) 的ToT提议步骤
            eq_match = re.search(r"^([^=\n]+)=([^(\n]+)(?:\(\s*left:\s*([^)\n]*)\))?", line_raw)
            if eq_match is None:
                error_spans.append((line_start, line_end))
                cert_notes.append("format_error")
                continue

            lhs_text = eq_match.group(1)
            rhs_text = eq_match.group(2)
            left_text = eq_match.group(3)
            lhs_abs_start = line_start + eq_match.start(1)
            rhs_abs_start = line_start + eq_match.start(2)
            rhs_abs_end = line_start + eq_match.end(2)

            line_has_err = False
            used_counter: Counter = Counter()
            lhs_matches = list(NUMBER_TOKEN_RE.finditer(lhs_text))
            if len(lhs_matches) < 2:
                error_spans.append((lhs_abs_start, lhs_abs_start + len(lhs_text)))
                cert_notes.append("insufficient_operands")
                continue

            for m in lhs_matches:
                fr = parse_rational_str(m.group(0))
                tok_s = lhs_abs_start + m.start()
                tok_e = lhs_abs_start + m.end()
                if fr is None or used_counter[fr] + 1 > avail_counter[fr]:
                    error_spans.append((tok_s, tok_e))
                    line_has_err = True
                    cert_notes.append("invalid_or_overused_operand")
                else:
                    used_counter[fr] += 1

            lhs_val, lhs_status = eval_sympy_rational(lhs_text)
            if lhs_status != "ok" or lhs_val is None:
                error_spans.append((lhs_abs_start, lhs_abs_start + len(lhs_text)))
                line_has_err = True
                cert_notes.append(lhs_status)
                continue

            rhs_val = parse_rational_str(rhs_text.strip())
            if rhs_val is None or abs(float(lhs_val) - float(rhs_val)) > 1e-2:
                # 等式求值错误时连带其后基于错误结果生成的left子句一并标记为错误区间
                error_spans.append((rhs_abs_start, line_end))
                line_has_err = True
                cert_notes.append("equation_mismatch")

            if left_text is None:
                error_spans.append((rhs_abs_end, line_end))
                line_has_err = True
                cert_notes.append("missing_left_clause")
            elif not line_has_err:
                expected_rem = avail_counter.copy()
                for k, cnt in used_counter.items():
                    expected_rem[k] -= cnt
                    if expected_rem[k] <= 0:
                        del expected_rem[k]
                expected_rem[lhs_val] += 1

                left_abs_start = line_start + eq_match.start(3)
                seen_left: Counter = Counter()
                left_matches = list(NUMBER_TOKEN_RE.finditer(left_text))
                for lm in left_matches:
                    lfr = parse_rational_str(lm.group(0))
                    ls = left_abs_start + lm.start()
                    le = left_abs_start + lm.end()
                    matched_key = None
                    if lfr is not None:
                        if seen_left[lfr] < expected_rem[lfr]:
                            matched_key = lfr
                        else:
                            for cand in expected_rem:
                                if seen_left[cand] < expected_rem[cand] and abs(float(cand) - float(lfr)) <= 1e-2:
                                    matched_key = cand
                                    break
                    if matched_key is None:
                        error_spans.append((ls, le))
                        line_has_err = True
                        cert_notes.append("wrong_left_number")
                    else:
                        seen_left[matched_key] += 1

                if sum(seen_left.values()) != sum(expected_rem.values()):
                    error_spans.append((left_abs_start, line_start + eq_match.end(3)))
                    line_has_err = True
                    cert_notes.append("incomplete_left_numbers")

            if not line_has_err:
                valid_lines += 1

        n_avail = sum(avail_counter.values())
        min_req = 5 if n_avail >= 4 else (4 if n_avail == 3 else 2)
        if total_nonempty_lines == 0:
            error_spans.append((0, max(1, len(response_text))))
            pass_rate = 0.0
            all_clean = False
        else:
            coverage = min(1.0, valid_lines / max(1, min_req))
            precision = valid_lines / total_nonempty_lines
            pass_rate = 0.5 * precision + 0.5 * coverage
            all_clean = (valid_lines == total_nonempty_lines) and (valid_lines >= min_req)

        pos_r, neg_r = resolve_reward_bounds(self.reward_scale, pass_rate)
        token_rewards, b_cross = project_char_errors_to_tokens(
            response_text=response_text,
            offsets=offsets,
            error_spans=error_spans,
            pos_reward=pos_r,
            neg_reward=neg_r,
            eos_ok=all_clean,
            boundary_mode=self.boundary_mode,
        )
        return TokenFeedbackResult(
            token_rewards=token_rewards,
            scalar_boolean_reward=1.0 if all_clean else 0.0,
            is_valid=valid_lines > 0,
            is_correct=all_clean,
            pass_rate=round(pass_rate, 4),
            boundary_crossing_tokens=b_cross,
            error_spans=error_spans,
            certificate_summary=";".join(sorted(set(cert_notes))) if cert_notes else "valid_steps",
        )


def extract_smiles_span(response_text: str) -> tuple[str, int, int]:
    # 从模型输出中提取SMILES主体字符串及其在原文中的起止字符下标
    tag_match = re.search(r"<SMILES>\s*([^\s<]+)\s*</SMILES>", response_text, flags=re.IGNORECASE)
    if tag_match is not None:
        return tag_match.group(1), tag_match.start(1), tag_match.end(1)
    lines = response_text.splitlines()
    offset = 0
    for ln in response_text.splitlines(keepends=True):
        stripped = ln.strip()
        if stripped:
            clean = re.sub(r"^(?:SMILES\s*:\s*|Output\s*:\s*|Answer\s*:\s*)", "", stripped, flags=re.IGNORECASE)
            tok = clean.split()[0] if clean.split() else clean
            rel = ln.find(tok)
            if rel >= 0:
                return tok, offset + rel, offset + rel + len(tok)
        offset += len(ln)
    return "", 0, len(response_text)


def locate_smiles_atom_spans(smiles: str) -> list[tuple[int, int]]:
    # 扫描SMILES字符串定位每个原子对应的字符区间及紧随其后的分支基团跨度
    spans: list[tuple[int, int]] = []
    i = 0
    n = len(smiles)
    while i < n:
        ch = smiles[i]
        if ch == "[":
            close = smiles.find("]", i + 1)
            end = (close + 1) if close != -1 else n
            spans.append((i, end))
            i = end
        elif ch in "BCNOPSFIbcnops":
            if ch == "C" and i + 1 < n and smiles[i + 1] == "l":
                spans.append((i, i + 2))
                i += 2
            elif ch == "B" and i + 1 < n and smiles[i + 1] == "r":
                spans.append((i, i + 2))
                i += 2
            else:
                spans.append((i, i + 1))
                i += 1
        else:
            i += 1
    return spans


def find_trailing_branch_end(smiles: str, atom_end: int) -> int:
    # 延续读取紧跟在超价原子后的括号支链基团以匹配论文Section5.1的基团连带惩罚
    idx = atom_end
    n = len(smiles)
    while idx < n and smiles[idx] == "(":
        depth = 0
        while idx < n:
            if smiles[idx] == "(":
                depth += 1
            elif smiles[idx] == ")":
                depth -= 1
                if depth == 0:
                    idx += 1
                    break
            idx += 1
    return idx


class ChemistryRDKitReasoner:
    # 基于RDKit解析器与化学价态及官能团规则生成SMILES词元级反馈
    def __init__(self, reward_scale: str = "0_1", boundary_mode: str = "any_overlap"):
        self.reward_scale = reward_scale
        self.boundary_mode = boundary_mode

    def evaluate_metrics(self, pred_text: str, gold_targets: Union[str, list[str]]) -> dict:
        pred_smi_raw, _, _ = extract_smiles_span(pred_text)
        pred_smi = pred_smi_raw.strip().replace(";", ".")

        gold_list = [gold_targets] if isinstance(gold_targets, str) else list(gold_targets)
        gold_canons: set[str] = set()
        gold_fps = []
        for g in gold_list:
            g_mol = Chem.MolFromSmiles(g.strip().replace(";", "."))
            if g_mol is not None:
                gold_canons.add(Chem.MolToSmiles(g_mol, canonical=True))
                gold_fps.append(AllChem.GetMorganFingerprintAsBitVect(g_mol, 2, nBits=2048))
        if not gold_canons:
            raise ValueError(f"参考标准SMILES集合为空或无效: {gold_targets}")

        if not pred_smi:
            return {"valid": 0, "exact_match": 0, "fts": 0.0, "pred_smiles": ""}

        pred_mol = Chem.MolFromSmiles(pred_smi)
        if pred_mol is None:
            return {"valid": 0, "exact_match": 0, "fts": 0.0, "pred_smiles": pred_smi}

        pred_canon = Chem.MolToSmiles(pred_mol, canonical=True)
        em = 1 if pred_canon in gold_canons else 0
        fp_pred = AllChem.GetMorganFingerprintAsBitVect(pred_mol, 2, nBits=2048)
        fts = max(DataStructs.TanimotoSimilarity(fp_pred, fg) for fg in gold_fps)
        return {
            "valid": 1,
            "exact_match": em,
            "fts": float(fts),
            "pred_smiles": pred_canon,
        }

    def score_response(
        self,
        prompt_text: str,
        response_text: str,
        gold_targets: Union[str, list[str]],
        offsets: list[tuple[int, int]],
    ) -> TokenFeedbackResult:
        pred_smi_raw, smi_start, smi_end = extract_smiles_span(response_text)
        pred_smi = pred_smi_raw.replace(";", ".")
        error_spans: list[tuple[int, int]] = []
        notes: list[str] = []

        has_open_tag = "<smiles>" in response_text.lower()
        has_close_tag = "</smiles>" in response_text.lower()
        if has_open_tag and not has_close_tag:
            error_spans.append((max(0, len(response_text) - 4), len(response_text)))
            notes.append("unclosed_smiles_tag")

        if not pred_smi:
            error_spans.append((0, max(1, len(response_text))))
            pos_r, neg_r = resolve_reward_bounds(self.reward_scale, 0.0)
            tok_r, b_cross = project_char_errors_to_tokens(
                response_text, offsets, error_spans, pos_r, neg_r, False, self.boundary_mode
            )
            return TokenFeedbackResult(tok_r, 0.0, False, False, 0.0, b_cross, error_spans, "empty_smiles")

        # 检查括号配对与环闭合及非法元素符号等SMILES语法错误
        paren_stack: list[int] = []
        ring_open: dict[str, int] = {}
        i = 0
        while i < len(pred_smi):
            ch = pred_smi[i]
            if ch == "(":
                paren_stack.append(i)
            elif ch == ")":
                if paren_stack:
                    paren_stack.pop()
                else:
                    error_spans.append((smi_start + i, smi_start + i + 1))
                    notes.append("unbalanced_paren")
            elif ch.isdigit():
                if ch in ring_open:
                    del ring_open[ch]
                else:
                    ring_open[ch] = i
            elif ch.isalpha() and ch not in "BCNOPSFIHcbnopsrlae+-@#=/\\%.":
                error_spans.append((smi_start + i, smi_start + i + 1))
                notes.append("invalid_atom_symbol")
            i += 1

        for unclosed_p in paren_stack:
            error_spans.append((smi_start + unclosed_p, smi_end))
            notes.append("unclosed_paren")
        for _, ring_pos in ring_open.items():
            error_spans.append((smi_start + ring_pos, smi_end))
            notes.append("unclosed_ring")

        raw_mol = Chem.MolFromSmiles(pred_smi, sanitize=False)
        is_valid = False
        fts_score = 0.0
        exact_match = False
        spec_adhered = False

        gold_list = [gold_targets] if isinstance(gold_targets, str) else list(gold_targets)
        ref_mol = Chem.MolFromSmiles(gold_list[0].strip().replace(";", "."))
        ref_heavy = ref_mol.GetNumHeavyAtoms() if ref_mol is not None else 1

        if raw_mol is None:
            if not error_spans:
                error_spans.append((smi_start, smi_end))
            notes.append("rdkit_parse_failure")
        else:
            problems = Chem.DetectChemistryProblems(raw_mol)
            if problems:
                atom_spans = locate_smiles_atom_spans(pred_smi)
                for prob in problems:
                    notes.append(prob.GetType())
                    if hasattr(prob, "GetAtomIdx"):
                        a_idx = prob.GetAtomIdx()
                        if 0 <= a_idx < len(atom_spans):
                            a_s, a_e = atom_spans[a_idx]
                            branch_end = find_trailing_branch_end(pred_smi, a_e)
                            error_spans.append((smi_start + a_s, smi_start + branch_end))
                        else:
                            error_spans.append((smi_start, smi_end))
                    else:
                        error_spans.append((smi_start, smi_end))
            else:
                sanitized = Chem.MolFromSmiles(pred_smi)
                if sanitized is not None:
                    is_valid = True
                    metrics = self.evaluate_metrics(response_text, gold_targets)
                    fts_score = metrics["fts"]
                    exact_match = metrics["exact_match"] == 1
                    pred_heavy = sanitized.GetNumHeavyAtoms()
                    heavy_ratio = pred_heavy / max(1, ref_heavy)
                    spec_adhered = exact_match or (fts_score >= 0.35 and 0.5 <= heavy_ratio <= 1.8)

        syntax_clean = is_valid and (len(error_spans) == 0)
        eos_ok = syntax_clean and spec_adhered
        pos_r, neg_r = resolve_reward_bounds(
            self.reward_scale,
            fts_score if syntax_clean else 0.0,
            object_valid=syntax_clean,
        )
        tok_r, b_cross = project_char_errors_to_tokens(
            response_text=response_text,
            offsets=offsets,
            error_spans=error_spans,
            pos_reward=pos_r,
            neg_reward=neg_r,
            eos_ok=eos_ok,
            boundary_mode=self.boundary_mode,
        )
        return TokenFeedbackResult(
            token_rewards=tok_r,
            scalar_boolean_reward=1.0 if eos_ok else 0.0,
            is_valid=is_valid,
            is_correct=exact_match,
            pass_rate=round(fts_score, 4),
            boundary_crossing_tokens=b_cross,
            error_spans=error_spans,
            certificate_summary=";".join(sorted(set(notes))) if notes else "valid_molecule",
        )


def _resolve_tmp_root() -> Optional[str]:
    # 优先采用环境变量TMPDIR或项目根目录下的临时沙箱目录
    env_tmp = os.environ.get("TMPDIR", "").strip()
    if env_tmp:
        os.makedirs(env_tmp, exist_ok=True)
        return env_tmp
    local_tmp = Path(__file__).resolve().parents[1] / "tmp"
    if local_tmp.is_dir():
        return str(local_tmp)
    return None


def _resolve_spoc_tc_path(tc_file_path: str) -> Path:
    # 解析SPoC测试用例文件路径并在跨机迁移时映射至当前仓库data/spoc/testcases
    cand = Path(tc_file_path)
    if cand.exists():
        return cand
    spoc_root = Path(__file__).resolve().parents[1] / "data" / "spoc"
    marker = "data/spoc/testcases/"
    norm_str = tc_file_path.replace("\\", "/")
    if marker in norm_str:
        rel_part = norm_str.split(marker, 1)[1]
        mapped = spoc_root / "testcases" / rel_part
        if mapped.exists():
            return mapped
    rel_cand = spoc_root / tc_file_path
    if rel_cand.exists():
        return rel_cand
    raise FileNotFoundError(f"SPoC测试用例文件不存在: {tc_file_path}")


def load_spoc_testcases(tc_file_path: str, max_cases: Optional[int] = None) -> list[dict]:
    # 解析SPoC官方测试用例文件中的输入输出分隔块并统一换行符
    resolved_tc = _resolve_spoc_tc_path(tc_file_path)
    with open(resolved_tc, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read().replace("\r\n", "\n").replace("\r", "\n")
    blocks = raw.split("###ENDOUTPUT###")
    cases: list[dict] = []
    for blk in blocks:
        if "###ENDINPUT###" not in blk:
            continue
        inp_part, out_part = blk.split("###ENDINPUT###", 1)
        inp_clean = inp_part.lstrip("\n")
        out_clean = out_part.strip()
        cases.append({"input": inp_clean, "output": out_clean})
        if max_cases is not None and len(cases) >= max_cases:
            break
    return cases


def clean_generated_code(raw_text: str) -> tuple[str, int]:
    # 剥离可能包裹的Markdown代码块围栏并返回正文起始字符偏移
    fence = re.search(r"```(?:cpp|c\+\+|python|py)?\s*\n(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if fence is not None:
        return fence.group(1), fence.start(1)
    return raw_text, 0


class CppCompilerReasoner:
    # 基于g++编译器错误行集合E与测试套件通过率r构建SPoC词元级反馈并支持Popen并发
    def __init__(
        self,
        reward_scale: str = "0_1_plus_r",
        boundary_mode: str = "any_overlap",
        compile_timeout_sec: float = 8.0,
        run_timeout_sec: float = 1.5,
        max_workers: int = 16,
        opt_flag: str = "-O2",
    ):
        self.reward_scale = reward_scale
        self.boundary_mode = boundary_mode
        self.compile_timeout_sec = compile_timeout_sec
        self.run_timeout_sec = run_timeout_sec
        self.max_workers = max_workers
        self.opt_flag = opt_flag
        self.tmp_root = _resolve_tmp_root()
        self.header_text = "\n".join(CPP_PREAMBLE_LINES) + "\n"
        self.header_line_count = len(CPP_PREAMBLE_LINES)

    def _compile_and_test_single(self, code_body: str, test_cases: list[dict]) -> dict:
        with tempfile.TemporaryDirectory(prefix="rlsf_cpp_", dir=self.tmp_root) as tmpdir:
            src_path = os.path.join(tmpdir, "prog.cpp")
            bin_path = os.path.join(tmpdir, "prog.out")
            full_source = self.header_text + code_body + "\n"
            with open(src_path, "w", encoding="utf-8") as f:
                f.write(full_source)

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
                    "err_lines": set(range(1, len(code_body.splitlines()) + 2)),
                    "pass_rate": 0.0,
                    "pass_all": False,
                    "note": "compile_timeout",
                }

            if proc.returncode != 0:
                err_lines: set[int] = set()
                for m in GPP_ERR_LINE_RE.finditer(stderr_text):
                    raw_ln = int(m.group(1))
                    rel_ln = raw_ln - self.header_line_count
                    if rel_ln >= 1:
                        err_lines.add(rel_ln)
                if not err_lines:
                    err_lines.add(max(1, len(code_body.splitlines())))
                return {
                    "compiled": False,
                    "err_lines": err_lines,
                    "pass_rate": 0.0,
                    "pass_all": False,
                    "note": "compile_error",
                }

            if not test_cases:
                return {
                    "compiled": True,
                    "err_lines": set(),
                    "pass_rate": 1.0,
                    "pass_all": True,
                    "note": "compiled_no_tests",
                }

            passed = 0
            for tc in test_cases:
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
                    out_text, _ = run_p.communicate(input=inp, timeout=self.run_timeout_sec)
                except subprocess.TimeoutExpired:
                    run_p.kill()
                    run_p.communicate()
                    continue
                if run_p.returncode == 0:
                    norm_out = "\n".join(line.strip() for line in out_text.strip().splitlines())
                    norm_exp = "\n".join(line.strip() for line in expected.splitlines())
                    if norm_out == norm_exp:
                        passed += 1

            rate = passed / len(test_cases)
            return {
                "compiled": True,
                "err_lines": set(),
                "pass_rate": rate,
                "pass_all": passed == len(test_cases),
                "note": "ok",
            }

    def evaluate_batch(
        self,
        responses: list[str],
        offsets_list: list[list[tuple[int, int]]],
        test_suites: list[list[dict]],
        parallel_popen: bool = True,
        boolean_mode: str = "compiler",
    ) -> tuple[list[TokenFeedbackResult], float]:
        # 支持串行g++调用与Popen异步并发池两种模式并返回批次总耗时
        t0 = time.perf_counter()
        extracted = [clean_generated_code(r) for r in responses]
        bodies = [b for b, _ in extracted]

        if parallel_popen and len(bodies) > 1:
            workers = min(self.max_workers, len(bodies))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(self._compile_and_test_single, body, ts)
                    for body, ts in zip(bodies, test_suites)
                ]
                exec_results = [fut.result() for fut in futures]
        else:
            exec_results = [
                self._compile_and_test_single(body, ts)
                for body, ts in zip(bodies, test_suites)
            ]

        results: list[TokenFeedbackResult] = []
        for resp_text, (body, body_offset), offsets, ex in zip(
            responses, extracted, offsets_list, exec_results
        ):
            error_spans: list[tuple[int, int]] = []
            if not body.strip():
                error_spans.append((0, max(1, len(resp_text))))
            elif not ex["compiled"]:
                cursor = body_offset
                lines = body.splitlines(keepends=True)
                for idx, ln in enumerate(lines, start=1):
                    ln_end = cursor + len(ln)
                    if idx in ex["err_lines"] or idx > len(lines):
                        error_spans.append((cursor, ln_end))
                    cursor = ln_end
                if not error_spans:
                    error_spans.append((body_offset, body_offset + len(body)))

            compiled = bool(ex["compiled"]) and bool(body.strip())
            pass_rate = float(ex["pass_rate"]) if compiled else 0.0
            pass_all = bool(ex["pass_all"]) and compiled

            pos_r, neg_r = resolve_reward_bounds(self.reward_scale, pass_rate, object_valid=compiled)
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

            results.append(
                TokenFeedbackResult(
                    token_rewards=tok_r,
                    scalar_boolean_reward=scalar_r,
                    is_valid=compiled,
                    is_correct=pass_all,
                    pass_rate=round(pass_rate, 4),
                    boundary_crossing_tokens=b_cross,
                    error_spans=error_spans,
                    certificate_summary=ex["note"],
                )
            )

        elapsed = time.perf_counter() - t0
        return results, elapsed


class PythonCodeReasoner:
    # 面向MBPP跨数据集泛化的Python语法AST与单元测试行级符号推理器
    def __init__(
        self,
        reward_scale: str = "0_1_plus_r",
        boundary_mode: str = "any_overlap",
        run_timeout_sec: float = 2.0,
        max_workers: int = 16,
        python_executable: str = sys.executable,
    ):
        self.reward_scale = reward_scale
        self.boundary_mode = boundary_mode
        self.run_timeout_sec = run_timeout_sec
        self.max_workers = max_workers
        self.python_executable = python_executable
        self.tmp_root = _resolve_tmp_root()

    def _check_single_python(self, code_body: str, test_list: list[str], setup_code: str = "") -> dict:
        if not code_body.strip():
            return {"syntax_ok": False, "err_lines": {1}, "pass_rate": 0.0, "pass_all": False, "note": "empty"}
        try:
            ast.parse(code_body)
        except SyntaxError as exc:
            ln = exc.lineno if exc.lineno is not None else max(1, len(code_body.splitlines()))
            return {
                "syntax_ok": False,
                "err_lines": {ln},
                "pass_rate": 0.0,
                "pass_all": False,
                "note": "syntax_error",
            }

        if not test_list:
            return {"syntax_ok": True, "err_lines": set(), "pass_rate": 1.0, "pass_all": True, "note": "ok"}

        passed = 0
        runtime_err_lines: set[int] = set()
        prefix_lines = (setup_code.strip() + "\n" if setup_code.strip() else "")
        prefix_cnt = len(prefix_lines.splitlines())
        body_cnt = len(code_body.splitlines())

        with tempfile.TemporaryDirectory(prefix="rlsf_py_", dir=self.tmp_root) as tmpdir:
            for idx, assertion in enumerate(test_list):
                script_path = os.path.join(tmpdir, f"t_{idx}.py")
                script_text = f"{prefix_lines}{code_body}\n{assertion}\n"
                with open(script_path, "w", encoding="utf-8") as f:
                    f.write(script_text)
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
                    continue
                if proc.returncode == 0:
                    passed += 1
                else:
                    for m in re.finditer(r'File ".*?", line (\d+)', stderr_text):
                        raw_ln = int(m.group(1)) - prefix_cnt
                        if 1 <= raw_ln <= body_cnt:
                            runtime_err_lines.add(raw_ln)

        rate = passed / len(test_list)
        return {
            "syntax_ok": True,
            "err_lines": runtime_err_lines if passed < len(test_list) else set(),
            "pass_rate": rate,
            "pass_all": passed == len(test_list),
            "note": "ok" if passed == len(test_list) else "test_fail",
        }

    def evaluate_batch(
        self,
        responses: list[str],
        offsets_list: list[list[tuple[int, int]]],
        test_lists: list[list[str]],
        setup_codes: Optional[list[str]] = None,
    ) -> list[TokenFeedbackResult]:
        if setup_codes is None:
            setup_codes = [""] * len(responses)
        extracted = [clean_generated_code(r) for r in responses]
        bodies = [b for b, _ in extracted]

        workers = min(self.max_workers, max(1, len(bodies)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(self._check_single_python, b, tl, sc)
                for b, tl, sc in zip(bodies, test_lists, setup_codes)
            ]
            exec_results = [fut.result() for fut in futures]

        out: list[TokenFeedbackResult] = []
        for resp_text, (body, body_offset), offsets, ex in zip(
            responses, extracted, offsets_list, exec_results
        ):
            error_spans: list[tuple[int, int]] = []
            if not body.strip():
                error_spans.append((0, max(1, len(resp_text))))
            elif ex["err_lines"]:
                cursor = body_offset
                for idx, ln in enumerate(body.splitlines(keepends=True), start=1):
                    ln_end = cursor + len(ln)
                    if idx in ex["err_lines"]:
                        error_spans.append((cursor, ln_end))
                    cursor = ln_end

            syntax_ok = bool(ex["syntax_ok"])
            pass_rate = float(ex["pass_rate"]) if syntax_ok else 0.0
            pass_all = bool(ex["pass_all"])
            pos_r, neg_r = resolve_reward_bounds(self.reward_scale, pass_rate, object_valid=syntax_ok)
            tok_r, b_cross = project_char_errors_to_tokens(
                response_text=resp_text,
                offsets=offsets,
                error_spans=error_spans,
                pos_reward=pos_r,
                neg_reward=neg_r,
                eos_ok=syntax_ok and (pass_rate > 0.0),
                boundary_mode=self.boundary_mode,
            )
            out.append(
                TokenFeedbackResult(
                    token_rewards=tok_r,
                    scalar_boolean_reward=1.0 if syntax_ok else 0.0,
                    is_valid=syntax_ok,
                    is_correct=pass_all,
                    pass_rate=round(pass_rate, 4),
                    boundary_crossing_tokens=b_cross,
                    error_spans=error_spans,
                    certificate_summary=ex["note"],
                )
            )
        return out
