import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Optional

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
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
    read_gpu_mem_gb,
    set_reproducible_seed,
    tokenize_with_char_offsets,
    train_ppo_symbolic_memopt,
    train_sft_lora_memopt,
)
from game24_tot import build_game24_training_data
from symbolic_reasoners import (
    Game24SymbolicReasoner,
    TokenFeedbackResult,
    find_trailing_branch_end,
    locate_smiles_atom_spans,
    project_char_errors_to_tokens,
)

RDLogger.DisableLog("rdApp.*")

SMILES_TAG_RE = re.compile(r"<SMILES>\s*(.*?)\s*</SMILES>", flags=re.DOTALL | re.IGNORECASE)
SMILES_OPEN_RE = re.compile(r"<SMILES>\s*(.*)", flags=re.DOTALL | re.IGNORECASE)

EXPANDED_MG_SMARTS: list[tuple[tuple[str, ...], str]] = [
    (("carboxylic acid", "carboxy"), "[CX3](=O)[OX2H1,OX1-]"),
    (("amide", "carboxamide", "lactam"), "[CX3](=O)[NX3]"),
    (("ester", "carboxylate", "lactone"), "[#6][CX3](=O)[OX2H0][#6]"),
    (("aldehyde", "formyl"), "[CX3H1](=O)[#6,#1]"),
    (("ketone",), "[#6][CX3](=O)[#6]"),
    (("nitrile", "cyano"), "[NX1]#[CX2]"),
    (("nitro",), "[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
    (("alcohol", "hydroxy", "diol", "triol"), "[OX2H]"),
    (("phenol",), "[OX2H][cX3]:[c]"),
    (("amine", "amino", "alkaloid"), "[NX3;H2,H1,H0;!$(NC=O)]"),
    (("ether", "alkoxy", "methoxy"), "[OD2]([#6])[#6]"),
    (("sulfonamide",), "[#16X4]([NX3])(=O)=O"),
    (("thioether", "sulfide"), "[#16X2H0]([#6])[#6]"),
    (("phosphate", "phosphonate"), "[#15](=O)([#8])[#8]"),
    (("organochlorine", "chloro", "chloride"), "[#17]"),
    (("organofluorine", "fluoro", "fluoride"), "[#9]"),
    (("organobromine", "bromo", "bromide"), "[#35]"),
    (("organoiodine", "iodo", "iodide"), "[#53]"),
    (("pyridine", "pyridin"), "n1ccccc1"),
    (("pyrimidine", "pyrimidin"), "n1cnccc1"),
    (("indole", "indol"), "c1ccc2[nH]ccc2c1"),
    (("furan",), "o1cccc1"),
    (("thiophene",), "s1cccc1"),
    (("benzene", "phenyl", "benzoate", "aromatic"), "c1ccccc1"),
]

CHEM_TAXONOMY_KEYS = [
    "exact_match",
    "missing_or_unclosed_tag",
    "unclosed_ring",
    "paren_or_bracket_mismatch",
    "valence_exceeded",
    "hallucinated_or_invalid_atom",
    "fs_or_rs_element_non_conservation",
    "mg_missing_functional_group",
    "valid_isomer_or_structure_mismatch",
]


class ExpandedChemistryReasoner:
    # 严格基于RDKit语法与化合价及领域守恒规则构建词元级符号反馈与9类互斥错误诊断
    def __init__(self, task_name: str):
        if task_name not in ("molecule_generation", "forward_synthesis", "retrosynthesis"):
            raise ValueError(f"不支持的化学任务名称: {task_name}")
        self.task_name = task_name
        self._smarts_cache = [(kws, Chem.MolFromSmarts(sma)) for kws, sma in EXPANDED_MG_SMARTS]

    @staticmethod
    def extract_strict_smiles(text: str) -> tuple[str, int, int, bool]:
        m = SMILES_TAG_RE.search(text)
        if m is not None:
            raw = m.group(1).strip()
            return raw, m.start(1), m.end(1), True
        m_open = SMILES_OPEN_RE.search(text)
        if m_open is not None:
            raw = m_open.group(1).strip().split()[0] if m_open.group(1).strip() else ""
            s = m_open.start(1)
            return raw, s, s + len(raw), False
        return "", 0, len(text), False

    @staticmethod
    def parse_prompt_molecules(prompt_text: str) -> tuple[set[int], int, int, list]:
        elems: set[int] = set()
        total_heavy = 0
        max_frag_heavy = 0
        fps = []
        for m in SMILES_TAG_RE.finditer(prompt_text):
            smi_all = m.group(1).strip().replace(";", ".")
            for frag in smi_all.split("."):
                frag_s = frag.strip()
                if not frag_s:
                    continue
                mol = Chem.MolFromSmiles(frag_s)
                if mol is not None:
                    fh = mol.GetNumHeavyAtoms()
                    total_heavy += fh
                    max_frag_heavy = max(max_frag_heavy, fh)
                    for atom in mol.GetAtoms():
                        elems.add(atom.GetAtomicNum())
                    if fh >= 3:
                        fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
        return elems, total_heavy, max_frag_heavy, fps

    @staticmethod
    def scan_smiles_syntax(pred_smi: str, smi_start: int, smi_end: int) -> tuple[list[tuple[int, int]], list[str]]:
        error_spans: list[tuple[int, int]] = []
        notes: list[str] = []
        paren_stack: list[int] = []
        bracket_stack: list[int] = []
        ring_open: dict[str, int] = {}
        idx = 0
        n_smi = len(pred_smi)

        while idx < n_smi:
            ch = pred_smi[idx]
            if ch == "[":
                bracket_stack.append(idx)
            elif ch == "]":
                if bracket_stack:
                    bracket_stack.pop()
                else:
                    error_spans.append((smi_start + idx, smi_start + idx + 1))
                    notes.append("unbalanced_bracket")
            elif not bracket_stack:
                if ch == "(":
                    paren_stack.append(idx)
                elif ch == ")":
                    if paren_stack:
                        paren_stack.pop()
                    else:
                        error_spans.append((smi_start + idx, smi_start + idx + 1))
                        notes.append("unbalanced_paren")
                elif ch == "%":
                    if idx + 2 < n_smi and pred_smi[idx + 1 : idx + 3].isdigit():
                        r_tag = pred_smi[idx : idx + 3]
                        if r_tag in ring_open:
                            del ring_open[r_tag]
                        else:
                            ring_open[r_tag] = idx
                        idx += 3
                        continue
                    error_spans.append((smi_start + idx, smi_start + idx + 1))
                    notes.append("invalid_ring_tag")
                elif ch.isdigit():
                    if ch in ring_open:
                        del ring_open[ch]
                    else:
                        ring_open[ch] = idx
                elif ch.isalpha():
                    if ch == "C" and idx + 1 < n_smi and pred_smi[idx + 1] == "l":
                        idx += 2
                        continue
                    if ch == "B" and idx + 1 < n_smi and pred_smi[idx + 1] == "r":
                        idx += 2
                        continue
                    if ch not in "BCNOPSFIHbcnops":
                        error_spans.append((smi_start + idx, smi_start + idx + 1))
                        notes.append("invalid_symbol")
            idx += 1

        for ub in bracket_stack:
            error_spans.append((smi_start + ub, smi_end))
            notes.append("unclosed_bracket")
        for up in paren_stack:
            error_spans.append((smi_start + up, smi_end))
            notes.append("unclosed_paren")
        for _, rp in ring_open.items():
            error_spans.append((smi_start + rp, smi_end))
            notes.append("unclosed_ring")
        return error_spans, notes

    def check_domain_semantics(
        self,
        prompt_text: str,
        mol: Chem.Mol,
        atom_spans: list[tuple[int, int]],
        smi_start: int,
    ) -> tuple[bool, list[tuple[int, int]], list[str]]:
        # 仅依据输入提示词中的反应物或描述文本校验元素守恒与官能团规范
        sem_ok = True
        extra_spans: list[tuple[int, int]] = []
        notes: list[str] = []

        if self.task_name == "forward_synthesis":
            react_elems, _, max_frag_h, react_fps = self.parse_prompt_molecules(prompt_text)
            if react_elems:
                for a_idx, atom in enumerate(mol.GetAtoms()):
                    if atom.GetAtomicNum() not in react_elems:
                        sem_ok = False
                        notes.append("conservation_violation")
                        if a_idx < len(atom_spans):
                            a_s, a_e = atom_spans[a_idx]
                            extra_spans.append((smi_start + a_s, smi_start + a_e))
            pred_h = mol.GetNumHeavyAtoms()
            if max_frag_h >= 8 and pred_h < max(3, int(0.35 * max_frag_h)):
                sem_ok = False
                notes.append("fragment_collapse")
            if react_fps and pred_h >= 3:
                pred_fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                max_sim = max(DataStructs.TanimotoSimilarity(pred_fp, rfp) for rfp in react_fps)
                if max_sim < 0.08:
                    sem_ok = False
                    notes.append("scaffold_disconnect")

        elif self.task_name == "retrosynthesis":
            prod_elems, prod_h, _, prod_fps = self.parse_prompt_molecules(prompt_text)
            pred_elems = {atom.GetAtomicNum() for atom in mol.GetAtoms()}
            if prod_elems and not prod_elems.issubset(pred_elems):
                sem_ok = False
                notes.append("missing_product_elements")
            pred_h = mol.GetNumHeavyAtoms()
            if prod_h >= 6 and pred_h < int(0.80 * prod_h):
                sem_ok = False
                notes.append("insufficient_reactant_mass")
            if prod_fps and pred_h >= 3:
                pred_fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                max_sim = max(DataStructs.TanimotoSimilarity(pred_fp, pfp) for pfp in prod_fps)
                if max_sim < 0.10:
                    sem_ok = False
                    notes.append("scaffold_disconnect")

        elif self.task_name == "molecule_generation":
            low_prompt = prompt_text.lower()
            for kws, patt in self._smarts_cache:
                if patt is not None and any(k in low_prompt for k in kws):
                    if not mol.HasSubstructMatch(patt):
                        sem_ok = False
                        notes.append("missing_functional_group")

        return sem_ok, extra_spans, notes

    def score_response(
        self,
        prompt_text: str,
        response_text: str,
        offsets: list[tuple[int, int]],
    ) -> TokenFeedbackResult:
        pred_raw, smi_start, smi_end, closed_ok = self.extract_strict_smiles(response_text)
        pred_smi = pred_raw.replace(";", ".").strip()
        error_spans: list[tuple[int, int]] = []
        notes: list[str] = []

        if not closed_ok:
            if "<smiles>" in response_text.lower():
                error_spans.append((max(0, len(response_text) - 6), len(response_text)))
                notes.append("unclosed_smiles_tag")
            else:
                error_spans.append((0, max(1, len(response_text))))
                notes.append("missing_smiles_tag")
                tok_r, b_cross = project_char_errors_to_tokens(
                    response_text, offsets, error_spans, 1.0, 0.0, False, "majority_overlap"
                )
                return TokenFeedbackResult(tok_r, 0.0, False, False, 0.0, b_cross, error_spans, "missing_smiles_tag")

        if not pred_smi:
            error_spans.append((0, max(1, len(response_text))))
            tok_r, b_cross = project_char_errors_to_tokens(
                response_text, offsets, error_spans, 1.0, 0.0, False, "majority_overlap"
            )
            return TokenFeedbackResult(tok_r, 0.0, False, False, 0.0, b_cross, error_spans, "empty_smiles")

        syn_spans, syn_notes = self.scan_smiles_syntax(pred_smi, smi_start, smi_end)
        error_spans.extend(syn_spans)
        notes.extend(syn_notes)

        raw_mol = Chem.MolFromSmiles(pred_smi, sanitize=False)
        is_valid = False
        semantic_ok = True
        atom_spans = locate_smiles_atom_spans(pred_smi)

        if raw_mol is None:
            if not error_spans:
                error_spans.append((smi_start, smi_end))
            notes.append("rdkit_parse_error")
        else:
            problems = Chem.DetectChemistryProblems(raw_mol)
            if problems:
                for prob in problems:
                    notes.append(prob.GetType())
                    if hasattr(prob, "GetAtomIdx"):
                        a_idx = prob.GetAtomIdx()
                        if 0 <= a_idx < len(atom_spans):
                            a_s, a_e = atom_spans[a_idx]
                            b_end = find_trailing_branch_end(pred_smi, a_e)
                            error_spans.append((smi_start + a_s, smi_start + b_end))
                        else:
                            error_spans.append((smi_start, smi_end))
                    else:
                        error_spans.append((smi_start, smi_end))
            else:
                mol = Chem.MolFromSmiles(pred_smi)
                if mol is not None and closed_ok:
                    is_valid = True
                    semantic_ok, dom_spans, dom_notes = self.check_domain_semantics(
                        prompt_text, mol, atom_spans, smi_start
                    )
                    error_spans.extend(dom_spans)
                    notes.extend(dom_notes)

        eos_ok = bool(is_valid and semantic_ok and len(error_spans) == 0)
        tok_r, b_cross = project_char_errors_to_tokens(
            response_text=response_text,
            offsets=offsets,
            error_spans=error_spans,
            pos_reward=1.0,
            neg_reward=0.0,
            eos_ok=eos_ok,
            boundary_mode="majority_overlap",
        )
        return TokenFeedbackResult(
            token_rewards=tok_r,
            scalar_boolean_reward=1.0 if eos_ok else 0.0,
            is_valid=is_valid,
            is_correct=eos_ok,
            pass_rate=1.0 if eos_ok else (0.5 if is_valid else 0.0),
            boundary_crossing_tokens=b_cross,
            error_spans=error_spans,
            certificate_summary=";".join(sorted(set(notes))) if notes else "valid_spec_molecule",
        )

    def evaluate_and_classify_sample(
        self,
        raw_prompt: str,
        pred_text: str,
        gold_targets: list[str],
        tokenizer,
    ) -> dict:
        # 计算单样本EM与FTS与Valid与分子词元长度复杂度并归入9类互斥结果标签
        resp_tok_len = len(tokenizer(pred_text, add_special_tokens=False)["input_ids"])
        pred_raw, smi_start, smi_end, closed_ok = self.extract_strict_smiles(pred_text)
        pred_smi = pred_raw.replace(";", ".").strip()
        smi_tok_len = len(tokenizer(pred_smi, add_special_tokens=False)["input_ids"]) if pred_smi else 0

        gold_canons: set[str] = set()
        gold_fps = []
        gold_tok_lens: list[int] = []
        gold_heavies: list[int] = []
        gold_rings: list[int] = []
        for g in gold_targets:
            g_clean = g.strip().replace(";", ".")
            g_mol = Chem.MolFromSmiles(g_clean)
            if g_mol is not None:
                gold_canons.add(Chem.MolToSmiles(g_mol, canonical=True))
                gold_fps.append(AllChem.GetMorganFingerprintAsBitVect(g_mol, 2, nBits=2048))
                gold_tok_lens.append(len(tokenizer(g_clean, add_special_tokens=False)["input_ids"]))
                gold_heavies.append(g_mol.GetNumHeavyAtoms())
                gold_rings.append(int(rdMolDescriptors.CalcNumRings(g_mol)))
        if not gold_canons:
            raise ValueError("参考标准SMILES集合为空")

        avg_gold_tok = sum(gold_tok_lens) / len(gold_tok_lens)
        avg_gold_heavy = sum(gold_heavies) / len(gold_heavies)
        avg_gold_rings = sum(gold_rings) / len(gold_rings)

        if not closed_ok or not pred_smi:
            return {
                "valid": 0,
                "exact_match": 0,
                "fts": 0.0,
                "pred_smiles": pred_smi,
                "resp_token_len": resp_tok_len,
                "smiles_token_len": smi_tok_len,
                "smiles_char_len": len(pred_smi),
                "heavy_atoms": 0,
                "ring_count": 0,
                "gold_mean_smiles_tokens": round(avg_gold_tok, 2),
                "gold_mean_heavy_atoms": round(avg_gold_heavy, 2),
                "gold_mean_rings": round(avg_gold_rings, 2),
                "taxonomy_category": "missing_or_unclosed_tag",
            }

        _, syn_notes = self.scan_smiles_syntax(pred_smi, smi_start, smi_end)
        raw_mol = Chem.MolFromSmiles(pred_smi, sanitize=False)
        mol = Chem.MolFromSmiles(pred_smi)

        if mol is None:
            note_set = set(syn_notes)
            prob_types: set[str] = set()
            if raw_mol is not None:
                for p in Chem.DetectChemistryProblems(raw_mol):
                    prob_types.add(p.GetType())

            if "invalid_symbol" in note_set:
                cat = "hallucinated_or_invalid_atom"
            elif "unclosed_ring" in note_set or "invalid_ring_tag" in note_set:
                cat = "unclosed_ring"
            elif any(k in note_set for k in ("unbalanced_paren", "unclosed_paren", "unbalanced_bracket", "unclosed_bracket")):
                cat = "paren_or_bracket_mismatch"
            elif any("Valence" in pt or "Kekulize" in pt for pt in prob_types):
                cat = "valence_exceeded"
            elif raw_mol is None:
                if re.search(r"[A-Za-z]", pred_smi) and any(
                    tok not in ("Cl", "Br") and len(tok) == 1 and tok not in "BCNOPSFIHbcnops"
                    for tok in re.findall(r"Cl|Br|[A-Za-z]", re.sub(r"\[.*?\]", "", pred_smi))
                ):
                    cat = "hallucinated_or_invalid_atom"
                elif pred_smi.count("(") != pred_smi.count(")") or pred_smi.count("[") != pred_smi.count("]"):
                    cat = "paren_or_bracket_mismatch"
                else:
                    cat = "unclosed_ring"
            else:
                cat = "valence_exceeded"

            return {
                "valid": 0,
                "exact_match": 0,
                "fts": 0.0,
                "pred_smiles": pred_smi,
                "resp_token_len": resp_tok_len,
                "smiles_token_len": smi_tok_len,
                "smiles_char_len": len(pred_smi),
                "heavy_atoms": 0,
                "ring_count": 0,
                "gold_mean_smiles_tokens": round(avg_gold_tok, 2),
                "gold_mean_heavy_atoms": round(avg_gold_heavy, 2),
                "gold_mean_rings": round(avg_gold_rings, 2),
                "taxonomy_category": cat,
            }

        pred_canon = Chem.MolToSmiles(mol, canonical=True)
        em = 1 if pred_canon in gold_canons else 0
        fp_pred = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        fts = float(max(DataStructs.TanimotoSimilarity(fp_pred, fg) for fg in gold_fps))
        heavy_cnt = int(mol.GetNumHeavyAtoms())
        ring_cnt = int(rdMolDescriptors.CalcNumRings(mol))

        if em == 1:
            cat = "exact_match"
        else:
            atom_spans = locate_smiles_atom_spans(pred_smi)
            _, _, dom_notes = self.check_domain_semantics(raw_prompt, mol, atom_spans, smi_start)
            dom_set = set(dom_notes)
            if "conservation_violation" in dom_set or "missing_product_elements" in dom_set:
                cat = "fs_or_rs_element_non_conservation"
            elif "missing_functional_group" in dom_set:
                cat = "mg_missing_functional_group"
            else:
                cat = "valid_isomer_or_structure_mismatch"

        return {
            "valid": 1,
            "exact_match": em,
            "fts": fts,
            "pred_smiles": pred_canon,
            "raw_pred_smiles": pred_smi,
            "resp_token_len": resp_tok_len,
            "smiles_token_len": smi_tok_len,
            "smiles_char_len": len(pred_smi),
            "heavy_atoms": heavy_cnt,
            "ring_count": ring_cnt,
            "gold_mean_smiles_tokens": round(avg_gold_tok, 2),
            "gold_mean_heavy_atoms": round(avg_gold_heavy, 2),
            "gold_mean_rings": round(avg_gold_rings, 2),
            "taxonomy_category": cat,
        }


def build_disjoint_chemistry_splits(
    task_dir: Path,
    sft_target: int,
    rl_target: int,
    test_limit: int,
    seed: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    # 按canonical_input_key严格分组隔离SFT预热样本与RL探索样本以消除同输入泄漏
    train_rows = load_jsonl_records(task_dir / "multi_train.jsonl")
    val_path = task_dir / "multi_val.jsonl"
    if val_path.exists():
        train_rows = train_rows + load_jsonl_records(val_path)
    test_all = load_jsonl_records(task_dir / "multi_test.jsonl")

    test_keys = {str(r.get("canonical_input_key") or r["raw_input"]) for r in test_all}
    by_input: dict[str, list[dict]] = defaultdict(list)
    for r in train_rows:
        ik = str(r.get("canonical_input_key") or r["raw_input"])
        if ik not in test_keys:
            by_input[ik].append(r)

    rng = random.Random(seed)
    unique_keys = sorted(by_input.keys())
    rng.shuffle(unique_keys)

    total_keys = len(unique_keys)
    sft_key_quota = min(int(total_keys * 0.62), max(1, sft_target))
    sft_keys = unique_keys[:sft_key_quota]
    rl_keys = unique_keys[sft_key_quota:]

    sft_pool: list[dict] = []
    for k in sft_keys:
        sft_pool.append(by_input[k][0])
    if len(sft_pool) < sft_target:
        for k in sft_keys:
            for extra_r in by_input[k][1:]:
                sft_pool.append(extra_r)
                if len(sft_pool) >= sft_target:
                    break
            if len(sft_pool) >= sft_target:
                break
    rng.shuffle(sft_pool)
    sft_rows = sft_pool[:sft_target]

    rl_pool: list[dict] = []
    for k in rl_keys:
        rl_pool.append(by_input[k][0])
    if len(rl_pool) < rl_target:
        for k in rl_keys:
            for extra_r in by_input[k][1:]:
                rl_pool.append(extra_r)
                if len(rl_pool) >= rl_target:
                    break
            if len(rl_pool) >= rl_target:
                break
    rng.shuffle(rl_pool)
    rl_rows = rl_pool[:rl_target]

    test_rows = test_all[:test_limit]
    if not sft_rows or not rl_rows or not test_rows:
        raise RuntimeError(
            f"化学数据划分结果异常: sft={len(sft_rows)} rl={len(rl_rows)} test={len(test_rows)}"
        )
    return sft_rows, rl_rows, test_rows


@torch.no_grad()
def evaluate_chemistry_expanded(
    model: torch.nn.Module,
    tokenizer,
    test_rows: list[dict],
    reasoner: ExpandedChemistryReasoner,
    batch_size: int = 64,
) -> tuple[dict, list[dict]]:
    t0 = time.perf_counter()
    prompts = [f"{r['prompt']}\nAnswer: " for r in test_rows]
    preds: list[str] = []
    for start in range(0, len(prompts), batch_size):
        outs = generate_responses_batched(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts[start : start + batch_size],
            max_new_tokens=128,
            do_sample=False,
            stop_strings=["\n"],
        )
        preds.extend(outs)

    n = len(test_rows)
    valid_cnt = 0
    em_cnt = 0
    fts_sum = 0.0
    resp_tok_sum = 0
    smi_tok_sum = 0
    valid_smi_tok_sum = 0
    valid_heavy_sum = 0
    valid_ring_sum = 0
    gold_tok_sum = 0.0
    gold_heavy_sum = 0.0
    gold_ring_sum = 0.0
    tax_counter: Counter = Counter()
    sample_records: list[dict] = []

    for idx, (row, pred_text) in enumerate(zip(test_rows, preds)):
        golds = row.get("gold_outputs") or [row["raw_output"]]
        ev = reasoner.evaluate_and_classify_sample(row["prompt"], pred_text, golds, tokenizer)
        valid_cnt += ev["valid"]
        em_cnt += ev["exact_match"]
        fts_sum += ev["fts"]
        resp_tok_sum += ev["resp_token_len"]
        smi_tok_sum += ev["smiles_token_len"]
        gold_tok_sum += ev["gold_mean_smiles_tokens"]
        gold_heavy_sum += ev["gold_mean_heavy_atoms"]
        gold_ring_sum += ev["gold_mean_rings"]
        if ev["valid"] == 1:
            valid_smi_tok_sum += ev["smiles_token_len"]
            valid_heavy_sum += ev["heavy_atoms"]
            valid_ring_sum += ev["ring_count"]
        tax_counter[ev["taxonomy_category"]] += 1

        sample_records.append(
            {
                "idx": idx,
                "sample_id": row.get("sample_id", f"sample_{idx}"),
                "raw_prompt": row["prompt"],
                "raw_input": row.get("raw_input", ""),
                "gold_primary": row["raw_output"],
                "gold_count": len(golds),
                "pred_response": pred_text,
                **ev,
            }
        )

    if sum(tax_counter.values()) != n:
        raise RuntimeError(f"错误分类计数总和{sum(tax_counter.values())}不等于样本总数{n}")

    fts_valid_pct = round((fts_sum * 100.0) / valid_cnt, 2) if valid_cnt > 0 else 0.0
    fts_all_pct = round((fts_sum * 100.0) / n, 2)
    mean_gold_tok = gold_tok_sum / n
    mean_smi_tok = smi_tok_sum / n
    mean_valid_smi_tok = (valid_smi_tok_sum / valid_cnt) if valid_cnt > 0 else 0.0

    taxonomy_ordered = {k: int(tax_counter.get(k, 0)) for k in CHEM_TAXONOMY_KEYS}
    metrics = {
        "num_samples": n,
        "em_count": em_cnt,
        "em_pct": round((em_cnt * 100.0) / n, 2),
        "valid_count": valid_cnt,
        "validity_pct": round((valid_cnt * 100.0) / n, 2),
        "fts_sum": round(fts_sum, 4),
        "fts_pct": fts_valid_pct,
        "fts_all_pct": fts_all_pct,
        "length_and_complexity": {
            "mean_response_tokens": round(resp_tok_sum / n, 2),
            "mean_smiles_tokens_all": round(mean_smi_tok, 2),
            "mean_smiles_tokens_valid": round(mean_valid_smi_tok, 2),
            "gold_mean_smiles_tokens": round(mean_gold_tok, 2),
            "smiles_token_ratio_vs_gold": round(mean_valid_smi_tok / max(1.0, mean_gold_tok), 4)
            if valid_cnt > 0
            else 0.0,
            "mean_heavy_atoms_valid": round(valid_heavy_sum / valid_cnt, 2) if valid_cnt > 0 else 0.0,
            "gold_mean_heavy_atoms": round(gold_heavy_sum / n, 2),
            "mean_ring_count_valid": round(valid_ring_sum / valid_cnt, 2) if valid_cnt > 0 else 0.0,
            "gold_mean_rings": round(gold_ring_sum / n, 2),
        },
        "taxonomy_counts": taxonomy_ordered,
        "eval_wall_sec": round(time.perf_counter() - t0, 2),
    }
    return metrics, sample_records


def resolve_galactica_path(root_dir: Path, audit_json_path: str) -> str:
    manifest_file = root_dir / "experiments" / "model_manifest.json"
    if manifest_file.exists():
        m_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        for k, v in m_data.items():
            if "galactica-1.3b" in k.lower():
                cand = v.get("snapshot_path", "")
                if cand and Path(cand).exists():
                    return cand

    if audit_json_path and Path(audit_json_path).exists():
        aud = json.loads(Path(audit_json_path).read_text(encoding="utf-8"))
        models_block = aud.get("models") or aud.get("pretrained_models") or aud.get("model_paths") or {}
        if isinstance(models_block, dict):
            for k, v in models_block.items():
                p_val = v if isinstance(v, str) else (v.get("path") or v.get("snapshot_path") or "")
                if "galactica" in k.lower() and p_val and Path(p_val).exists():
                    return p_val

    for sr in [
        root_dir / "models",
        root_dir / "models" / ".hf_cache" / "hub",
        root_dir / "models" / ".hf_cache",
        root_dir / "experiments" / ".hf_cache",
    ]:
        if sr.exists():
            for cfg_f in sr.rglob("config.json"):
                if "galactica-1.3b" in str(cfg_f.parent).lower():
                    return str(cfg_f.parent)

    raise RuntimeError("未找到facebook/galactica-1.3b有效模型路径")


def run_chemistry_task_suite(
    model_path: str,
    task_dir: Path,
    task_name: str,
    sft_count: int,
    rl_count: int,
    test_limit: int,
    sft_epochs: int,
    ppo_steps: int,
    paper_ref: dict,
    ckpt_root: Path,
    seed: int,
) -> dict:
    task_ckpt_dir = ckpt_root / task_name
    task_ckpt_dir.mkdir(parents=True, exist_ok=True)
    summary_cache = task_ckpt_dir / "task_summary_cache.json"
    if summary_cache.exists():
        print(f"[Chem-{task_name}] Loaded completed task summary from {summary_cache}", flush=True)
        return json.loads(summary_cache.read_text(encoding="utf-8"))

    t_task0 = time.perf_counter()
    tokenizer = load_fast_tokenizer(model_path)
    sft_rows, rl_rows, test_rows = build_disjoint_chemistry_splits(
        task_dir=task_dir,
        sft_target=sft_count,
        rl_target=rl_count,
        test_limit=test_limit,
        seed=seed,
    )
    print(
        f"[Chem-{task_name}] Disjoint splits: sft={len(sft_rows)} rl={len(rl_rows)} test={len(test_rows)}",
        flush=True,
    )
    reasoner = ExpandedChemistryReasoner(task_name=task_name)

    # 1. Zero-shot
    zs_model = load_causal_lm(model_path, tokenizer, use_4bit=False, attn_impl="sdpa")
    zs_metrics, zs_records = evaluate_chemistry_expanded(zs_model, tokenizer, test_rows, reasoner)
    del zs_model
    free_gpu_memory()
    print(
        f"[Chem-{task_name}] Zero-shot: EM={zs_metrics['em_pct']}% FTS={zs_metrics['fts_pct']}% "
        f"Valid={zs_metrics['validity_pct']}%",
        flush=True,
    )

    # 2. SFT
    set_reproducible_seed(seed)
    sft_ckpt = str(task_ckpt_dir / "sft_lora")
    sft_pairs = [(f"{r['prompt']}\nAnswer: ", f"<SMILES> {r['raw_output']} </SMILES>") for r in sft_rows]
    sft_cfg = SFTTrainConfig(
        lora_r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        learning_rate=1.4e-4,
        batch_size=16,
        micro_batch_size=16,
        epochs=sft_epochs,
        max_seq_len=384,
        use_4bit=False,
    )
    t_s0 = time.perf_counter()
    sft_model, sft_hist = train_sft_lora_memopt(model_path, tokenizer, sft_pairs, sft_ckpt, sft_cfg)
    sft_sec = round(time.perf_counter() - t_s0, 2)
    del sft_model
    free_gpu_memory()
    sft_eval_m = load_merged_bf16_for_fast_eval(model_path, tokenizer, sft_adapter_dir=sft_ckpt)
    sft_metrics, sft_records = evaluate_chemistry_expanded(sft_eval_m, tokenizer, test_rows, reasoner)
    del sft_eval_m
    free_gpu_memory()
    print(
        f"[Chem-{task_name}] SFT ({sft_sec}s): EM={sft_metrics['em_pct']}% FTS={sft_metrics['fts_pct']}% "
        f"Valid={sft_metrics['validity_pct']}% TokLen={sft_metrics['length_and_complexity']['mean_smiles_tokens_valid']}",
        flush=True,
    )

    rl_items = [{"prompt": f"{r['prompt']}\nAnswer: ", "raw_prompt": r["prompt"]} for r in rl_rows]
    rdkit_rl_latencies: list[float] = []

    def _chem_fb_fn(items, responses, offsets_list):
        out_fb = []
        for it, resp, offs in zip(items, responses, offsets_list):
            ts = time.perf_counter()
            out_fb.append(reasoner.score_response(it["raw_prompt"], resp, offs))
            rdkit_rl_latencies.append(time.perf_counter() - ts)
        return out_fb

    # 3. RL Boolean
    set_reproducible_seed(seed)
    bool_ppo_cfg = PPOTrainConfig(
        lora_r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        learning_rate=1.6e-5,
        kl_coef=0.08,
        gamma=0.99,
        rlsf_gamma=0.90,
        rlsf_eos_bonus=0.60,
        rlsf_length_norm=False,
        ppo_epochs=2,
        mini_batch_size=8,
        micro_batch_size=8,
        rollout_prompts_per_step=6,
        num_return_sequences=4,
        total_ppo_steps=ppo_steps,
        max_new_tokens=112,
        temperature=0.75,
        top_p=0.92,
        use_4bit=False,
    )
    t_b0 = time.perf_counter()
    bool_vh, bool_ref = load_policy_with_value_head_and_ref(model_path, sft_ckpt, tokenizer, bool_ppo_cfg)
    bool_hist = train_ppo_symbolic_memopt(
        vh_model=bool_vh,
        ref_lora_snapshot=bool_ref,
        tokenizer=tokenizer,
        train_items=rl_items,
        feedback_fn=_chem_fb_fn,
        feedback_mode="boolean",
        cfg=bool_ppo_cfg,
        stop_strings=["\n"],
        log_tag=f"Chem-{task_name}",
    )
    bool_sec = round(time.perf_counter() - t_b0, 2)
    bool_ckpt = str(task_ckpt_dir / "rl_boolean_lora")
    bool_vh.pretrained_model.save_pretrained(bool_ckpt)
    del bool_vh
    free_gpu_memory()
    bool_eval_m = load_merged_bf16_for_fast_eval(
        model_path, tokenizer, sft_adapter_dir=sft_ckpt, rl_adapter_dir=bool_ckpt
    )
    bool_metrics, bool_records = evaluate_chemistry_expanded(bool_eval_m, tokenizer, test_rows, reasoner)
    del bool_eval_m
    free_gpu_memory()
    print(
        f"[Chem-{task_name}] RL Boolean ({bool_sec}s): EM={bool_metrics['em_pct']}% FTS={bool_metrics['fts_pct']}% "
        f"Valid={bool_metrics['validity_pct']}% TokLen={bool_metrics['length_and_complexity']['mean_smiles_tokens_valid']}",
        flush=True,
    )

    # 4. RLSF 长度归一化词元级稠密符号反馈
    set_reproducible_seed(seed)
    rlsf_ppo_cfg = PPOTrainConfig(
        lora_r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        learning_rate=1.6e-5,
        kl_coef=0.08,
        gamma=0.99,
        rlsf_gamma=0.90,
        rlsf_eos_bonus=0.65,
        rlsf_length_norm=True,
        ppo_epochs=2,
        mini_batch_size=8,
        micro_batch_size=8,
        rollout_prompts_per_step=6,
        num_return_sequences=4,
        total_ppo_steps=ppo_steps,
        max_new_tokens=112,
        temperature=0.75,
        top_p=0.92,
        use_4bit=False,
    )
    t_r0 = time.perf_counter()
    rlsf_vh, rlsf_ref = load_policy_with_value_head_and_ref(model_path, sft_ckpt, tokenizer, rlsf_ppo_cfg)
    rlsf_hist = train_ppo_symbolic_memopt(
        vh_model=rlsf_vh,
        ref_lora_snapshot=rlsf_ref,
        tokenizer=tokenizer,
        train_items=rl_items,
        feedback_fn=_chem_fb_fn,
        feedback_mode="rlsf",
        cfg=rlsf_ppo_cfg,
        stop_strings=["\n"],
        log_tag=f"Chem-{task_name}",
    )
    rlsf_sec = round(time.perf_counter() - t_r0, 2)
    rlsf_ckpt = str(task_ckpt_dir / "rlsf_lora")
    rlsf_vhead_path = str(task_ckpt_dir / "rlsf_vhead.pt")
    rlsf_vh.pretrained_model.save_pretrained(rlsf_ckpt)
    torch.save(rlsf_vh.v_head.state_dict(), rlsf_vhead_path)
    del rlsf_vh
    free_gpu_memory()
    rlsf_eval_m = load_merged_bf16_for_fast_eval(
        model_path, tokenizer, sft_adapter_dir=sft_ckpt, rl_adapter_dir=rlsf_ckpt
    )
    rlsf_metrics, rlsf_records = evaluate_chemistry_expanded(rlsf_eval_m, tokenizer, test_rows, reasoner)
    del rlsf_eval_m
    free_gpu_memory()
    print(
        f"[Chem-{task_name}] RLSF ({rlsf_sec}s): EM={rlsf_metrics['em_pct']}% FTS={rlsf_metrics['fts_pct']}% "
        f"Valid={rlsf_metrics['validity_pct']}% TokLen={rlsf_metrics['length_and_complexity']['mean_smiles_tokens_valid']}",
        flush=True,
    )

    records_dump_path = task_ckpt_dir / "test_predictions_detail.json"
    records_dump_path.write_text(
        json.dumps(
            {
                "task": task_name,
                "zero_shot": zs_records,
                "sft": sft_records,
                "rl_boolean": bool_records,
                "rlsf": rlsf_records,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    sft_len = sft_metrics["length_and_complexity"]["mean_smiles_tokens_valid"]
    bool_len = bool_metrics["length_and_complexity"]["mean_smiles_tokens_valid"]
    rlsf_len = rlsf_metrics["length_and_complexity"]["mean_smiles_tokens_valid"]
    gold_len = rlsf_metrics["length_and_complexity"]["gold_mean_smiles_tokens"]

    summary_obj = {
        "task": task_name,
        "model": "facebook/galactica-1.3b",
        "model_path": model_path,
        "protocol": {
            "sft_disjoint_samples": len(sft_rows),
            "rl_unseen_samples": len(rl_rows),
            "multi_test_samples": len(test_rows),
            "sft_epochs": sft_epochs,
            "ppo_steps": ppo_steps,
            "rollouts_per_step": 24,
        },
        "rdkit_rl_training_calls": len(rdkit_rl_latencies),
        "rdkit_rl_avg_latency_sec": round(sum(rdkit_rl_latencies) / max(1, len(rdkit_rl_latencies)), 6),
        "metrics": {
            "zero_shot": zs_metrics,
            "sft": sft_metrics,
            "rl_boolean": bool_metrics,
            "rlsf": rlsf_metrics,
            "paper_table2_reference": paper_ref,
        },
        "reward_hacking_length_analysis": {
            "gold_target_mean_smiles_tokens": gold_len,
            "sft_valid_mean_smiles_tokens": sft_len,
            "rl_boolean_valid_mean_smiles_tokens": bool_len,
            "rlsf_valid_mean_smiles_tokens": rlsf_len,
            "rl_boolean_vs_sft_token_delta": round(bool_len - sft_len, 2),
            "rlsf_vs_rl_boolean_token_delta": round(rlsf_len - bool_len, 2),
            "rl_boolean_initial_rollout_tokens": bool_hist[0]["mean_response_tokens"],
            "rl_boolean_final_rollout_tokens": bool_hist[-1]["mean_response_tokens"],
            "rlsf_initial_rollout_tokens": rlsf_hist[0]["mean_response_tokens"],
            "rlsf_final_rollout_tokens": rlsf_hist[-1]["mean_response_tokens"],
        },
        "checkpoints": {
            "sft_lora": sft_ckpt,
            "rl_boolean_lora": bool_ckpt,
            "rlsf_lora": rlsf_ckpt,
            "rlsf_v_head": rlsf_vhead_path,
            "predictions_detail_json": str(records_dump_path),
        },
        "timing_sec": {
            "sft_train_sec": sft_sec,
            "rl_boolean_train_sec": bool_sec,
            "rlsf_train_sec": rlsf_sec,
            "total_wall_sec": round(time.perf_counter() - t_task0, 2),
        },
        "histories": {
            "sft": sft_hist,
            "rl_boolean": bool_hist,
            "rlsf": rlsf_hist,
        },
    }
    summary_cache.write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary_obj


def benchmark_1000_calls_sympy_and_rdkit(
    root_dir: Path,
    galactica_path: str,
    chem_ckpt_root: Path,
) -> dict:
    # 使用1000条真实算术提议样本与1000条真实模型预测SMILES样本测算符号验证工具千次调用平均延迟
    gal_tok = load_fast_tokenizer(galactica_path)

    g24_rows = load_jsonl_records(root_dir / "data" / "game24" / "train_800_900.jsonl")
    sft_pairs, rl_items = build_game24_training_data([r["puzzle"] for r in g24_rows], seed=42)
    sympy_samples: list[tuple[str, str, list[tuple[int, int]]]] = []
    idx = 0
    while len(sympy_samples) < 1000:
        cur_nums = rl_items[idx % len(rl_items)]["current_numbers"]
        resp_txt = sft_pairs[idx % len(sft_pairs)][1]
        if idx % 3 == 1:
            lines = resp_txt.splitlines()
            if lines:
                lines[0] = lines[0].replace("=", "= 99")
            resp_txt = "\n".join(lines)
        elif idx % 3 == 2:
            lines = resp_txt.splitlines()
            if lines:
                lines[-1] = lines[-1].replace("left:", "left: 7 ")
            resp_txt = "\n".join(lines)
        _, offs = tokenize_with_char_offsets(gal_tok, resp_txt, 128)
        sympy_samples.append((cur_nums, resp_txt, offs))
        idx += 1

    g24_reasoner = Game24SymbolicReasoner(reward_scale="0_1_plus_r", boundary_mode="majority_overlap")
    for cur_n, r_txt, ofs in sympy_samples[:20]:
        g24_reasoner.score_propose_response(cur_n, r_txt, ofs)

    sympy_durs_ms: list[float] = []
    t_sym0 = time.perf_counter()
    for cur_n, r_txt, ofs in sympy_samples:
        ts = time.perf_counter()
        g24_reasoner.score_propose_response(cur_n, r_txt, ofs)
        sympy_durs_ms.append((time.perf_counter() - ts) * 1000.0)
    sympy_tot_sec = time.perf_counter() - t_sym0

    rdkit_samples: list[tuple[ExpandedChemistryReasoner, str, str, list[tuple[int, int]]]] = []
    for t_name, quota in [("molecule_generation", 334), ("forward_synthesis", 333), ("retrosynthesis", 333)]:
        pred_file = chem_ckpt_root / t_name / "test_predictions_detail.json"
        p_data = json.loads(pred_file.read_text(encoding="utf-8"))
        r_inst = ExpandedChemistryReasoner(t_name)
        merged_preds = p_data["sft"] + p_data["rl_boolean"] + p_data["rlsf"]
        for j in range(quota):
            rec = merged_preds[j % len(merged_preds)]
            r_txt = rec["pred_response"]
            _, ofs = tokenize_with_char_offsets(gal_tok, r_txt, 132)
            rdkit_samples.append((r_inst, rec["raw_prompt"], r_txt, ofs))

    for r_inst, prm, r_txt, ofs in rdkit_samples[:20]:
        r_inst.score_response(prm, r_txt, ofs)

    rdkit_durs_ms: list[float] = []
    t_rd0 = time.perf_counter()
    for r_inst, prm, r_txt, ofs in rdkit_samples:
        ts = time.perf_counter()
        r_inst.score_response(prm, r_txt, ofs)
        rdkit_durs_ms.append((time.perf_counter() - ts) * 1000.0)
    rdkit_tot_sec = time.perf_counter() - t_rd0

    sympy_sorted = sorted(sympy_durs_ms)
    rdkit_sorted = sorted(rdkit_durs_ms)
    return {
        "num_calls_each": 1000,
        "sympy_game24_1000_calls": {
            "num_calls": len(sympy_durs_ms),
            "total_sec": round(sympy_tot_sec, 4),
            "avg_latency_sec": round(sympy_tot_sec / 1000.0, 6),
            "avg_latency_ms": round(statistics.mean(sympy_durs_ms), 3),
            "p50_latency_ms": round(sympy_sorted[500], 3),
            "p95_latency_ms": round(sympy_sorted[950], 3),
            "paper_reported_avg_sec": 0.002,
        },
        "rdkit_chemistry_1000_calls": {
            "num_calls": len(rdkit_durs_ms),
            "total_sec": round(rdkit_tot_sec, 4),
            "avg_latency_sec": round(rdkit_tot_sec / 1000.0, 6),
            "avg_latency_ms": round(statistics.mean(rdkit_durs_ms), 3),
            "p50_latency_ms": round(rdkit_sorted[500], 3),
            "p95_latency_ms": round(rdkit_sorted[950], 3),
            "paper_reported_avg_sec": 0.003,
        },
    }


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
    parser.add_argument("--tmpdir", type=str, default="./tmp")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ppo-steps", type=int, default=50)
    args = parser.parse_args()

    t_all = time.perf_counter()
    gpu_guard = enforce_single_gpu_runtime(args.tmpdir)
    set_reproducible_seed(args.seed)

    root = Path(args.root)
    galactica_path = resolve_galactica_path(root, args.env_json)
    chem_root = root / "data" / "llasmol"
    ckpt_root = root / "experiments" / "checkpoints" / "chemistry"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    mg_res = run_chemistry_task_suite(
        model_path=galactica_path,
        task_dir=chem_root / "molecule_generation",
        task_name="molecule_generation",
        sft_count=1250,
        rl_count=887,
        test_limit=139,
        sft_epochs=4,
        ppo_steps=args.ppo_steps,
        paper_ref={
            "zero_shot": {"em_pct": 0.0, "fts_pct": 0.0, "validity_pct": 0.0},
            "sft": {"em_pct": 0.5, "fts_pct": 10.1, "validity_pct": 23.1},
            "rl_boolean": {"em_pct": 2.7, "fts_pct": 27.5, "validity_pct": 75.4},
            "rlsf": {"em_pct": 8.5, "fts_pct": 38.2, "validity_pct": 81.4},
        },
        ckpt_root=ckpt_root,
        seed=args.seed,
    )

    fs_res = run_chemistry_task_suite(
        model_path=galactica_path,
        task_dir=chem_root / "forward_synthesis",
        task_name="forward_synthesis",
        sft_count=5000,
        rl_count=3000,
        test_limit=1226,
        sft_epochs=3,
        ppo_steps=args.ppo_steps,
        paper_ref={
            "zero_shot": {"em_pct": 0.0, "fts_pct": 44.8, "validity_pct": 2.2},
            "sft": {"em_pct": 8.0, "fts_pct": 56.3, "validity_pct": 97.7},
            "rl_boolean": {"em_pct": 11.7, "fts_pct": 56.8, "validity_pct": 98.8},
            "rlsf": {"em_pct": 19.8, "fts_pct": 60.3, "validity_pct": 99.8},
        },
        ckpt_root=ckpt_root,
        seed=args.seed,
    )

    rs_res = run_chemistry_task_suite(
        model_path=galactica_path,
        task_dir=chem_root / "retrosynthesis",
        task_name="retrosynthesis",
        sft_count=8000,
        rl_count=3500,
        test_limit=1000,
        sft_epochs=3,
        ppo_steps=args.ppo_steps,
        paper_ref={
            "zero_shot": {"em_pct": 0.0, "fts_pct": 43.2, "validity_pct": 0.2},
            "sft": {"em_pct": 22.3, "fts_pct": 59.2, "validity_pct": 96.3},
            "rl_boolean": {"em_pct": 26.1, "fts_pct": 62.7, "validity_pct": 99.0},
            "rlsf": {"em_pct": 34.5, "fts_pct": 64.4, "validity_pct": 99.5},
        },
        ckpt_root=ckpt_root,
        seed=args.seed,
    )

    latency_bench = benchmark_1000_calls_sympy_and_rdkit(root, galactica_path, ckpt_root)
    total_wall = round(time.perf_counter() - t_all, 2)

    payload = {
        "experiment": "llasmol_chemistry_and_length_regularization",
        "gpu_guard": gpu_guard,
        "peak_gpu_memory": read_gpu_mem_gb(),
        "total_wall_sec": total_wall,
        "symbolic_tool_1000_call_latency_benchmark": latency_bench,
        "molecule_generation": mg_res,
        "forward_synthesis": fs_res,
        "retrosynthesis": rs_res,
    }

    out_path = root / "results" / "llasmol_chemistry_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Chem-Exp3] Completed in {total_wall}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
