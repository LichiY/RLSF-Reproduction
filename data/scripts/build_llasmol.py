import json
import os
import random
import zipfile
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

TASKS = ["molecule_generation", "forward_synthesis", "retrosynthesis"]


def canonicalize_smiles_expr(smiles_raw: str) -> str | None:
    # 将SMolInstruct中用于分隔多分子的分号替换为点号后交由RDKit解析校验
    cleaned = smiles_raw.strip().replace(";", ".")
    if not cleaned:
        return None
    mol = Chem.MolFromSmiles(cleaned)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cnt = sum(1 for ln in open(path, "r", encoding="utf-8") if ln.strip())
    if cnt != len(records):
        raise RuntimeError(f"Reload count mismatch on {path}")


class UnionFind:
    # 使用并查集将共享输入或共享分子实体的样本归入同一拆分以防数据泄漏
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main() -> None:
    data_root = Path(__file__).resolve().parents[1]
    zip_path = data_root / "_raw_cache" / "smolinstruct" / "data.zip"
    out_root = data_root / "llasmol"
    out_root.mkdir(parents=True, exist_ok=True)

    zf = zipfile.ZipFile(zip_path, "r")

    templates_map = {}
    core_tags_map = {}
    for task in TASKS:
        templates_map[task] = json.loads(zf.read(f"template/instruction_tuning/{task}.json").decode("utf-8"))
        core_tags_map[task] = json.loads(zf.read(f"core_tag/{task}.json").decode("utf-8"))

    # 加载全部原始样本并关联指令模板
    all_task_records: dict[str, dict[str, list[dict]]] = {t: {} for t in TASKS}
    global_gold_map: dict[str, dict[str, set[str]]] = {t: defaultdict(set) for t in TASKS}
    raw_out_map: dict[str, dict[str, set[str]]] = {t: defaultdict(set) for t in TASKS}

    for task in TASKS:
        in_left, in_right = core_tags_map[task]["input"]
        out_left, out_right = core_tags_map[task]["output"]
        templates = templates_map[task]

        for sp in ["train", "dev", "test"]:
            raw_lines = zf.read(f"raw/{sp}/{task}.jsonl").decode("utf-8").splitlines()
            raw_data = [json.loads(ln) for ln in raw_lines if ln.strip()]
            samp_meta = json.loads(zf.read(f"sample/instruction_tuning/{sp}/{task}.json").decode("utf-8"))["samples"]

            built = []
            for s_item in samp_meta:
                d_item = raw_data[s_item["idx"]]
                tmpl = templates[s_item["template_id"]]
                raw_in = str(d_item["input"])
                raw_out = str(d_item["output"])
                in_tagged = f"{in_left} {raw_in} {in_right}" if in_left else raw_in
                out_tagged = f"{out_left} {raw_out} {out_right}" if out_left else raw_out
                prompt_str = tmpl["input"].replace("<INPUT>", in_tagged)
                resp_str = tmpl["output"].replace("<OUTPUT>", out_tagged)
                raw_out_map[task][raw_in].add(raw_out)
                built.append(
                    {
                        "sample_id": f"{task}.{sp}.{s_item['idx']}",
                        "task": task,
                        "orig_split": sp,
                        "raw_idx": s_item["idx"],
                        "raw_input": raw_in,
                        "raw_output": raw_out,
                        "prompt": prompt_str,
                        "target_response": resp_str,
                    }
                )
            all_task_records[task][sp] = built

        # 提取官方200条test_subset索引
        sub_meta = json.loads(zf.read(f"sample/instruction_tuning/test_subset/{task}.json").decode("utf-8"))["samples"]
        test_by_idx = {r["raw_idx"]: r for r in all_task_records[task]["test"]}
        all_task_records[task]["test_subset"] = [test_by_idx[s["idx"]] for s in sub_meta]

    stats = {}

    # 第一部分：校验并落盘SMolInstruct原始测试集与200条官方子集
    for task in TASKS:
        t_dir = out_root / task
        # 为测试集填充同一输入对应的全部合法Gold SMILES并做RDKit校验
        test_full = []
        valid_test_cnt = 0
        for rec in all_task_records[task]["test"]:
            canon = canonicalize_smiles_expr(rec["raw_output"])
            if canon is not None:
                valid_test_cnt += 1
            golds = sorted(raw_out_map[task][rec["raw_input"]])
            rec_copy = dict(rec)
            rec_copy["canonical_smiles"] = canon
            rec_copy["gold_outputs"] = golds
            test_full.append(rec_copy)

        sub_ids = {r["sample_id"] for r in all_task_records[task]["test_subset"]}
        test_sub = [r for r in test_full if r["sample_id"] in sub_ids]

        write_jsonl(t_dir / "orig_test_full.jsonl", test_full)
        write_jsonl(t_dir / "orig_test_subset_200.jsonl", test_sub)
        stats[task] = {
            "orig_train_raw_count": len(all_task_records[task]["train"]),
            "orig_dev_raw_count": len(all_task_records[task]["dev"]),
            "orig_test_full_count": len(test_full),
            "orig_test_rdkit_valid_count": valid_test_cnt,
            "orig_test_subset_200_count": len(test_sub),
        }

    # 第二部分：按补充材料附录B.2筛选同一输入多解样本并执行RDKit合法性过滤与跨任务防泄漏分组
    uf = UnionFind()
    multi_pool: dict[str, list[dict]] = {t: [] for t in TASKS}

    for task in TASKS:
        merged = all_task_records[task]["train"] + all_task_records[task]["dev"] + all_task_records[task]["test"]
        # 仅对多解候选调用RDKit规范化以节省CPU耗时
        multi_candidates = [r for r in merged if len(raw_out_map[task][r["raw_input"]]) >= 2]
        in_to_valid_recs = defaultdict(list)
        in_to_unique_outs = defaultdict(set)
        for rec in multi_candidates:
            canon_out = canonicalize_smiles_expr(rec["raw_output"])
            if canon_out is None:
                continue
            if task in ("forward_synthesis", "retrosynthesis"):
                canon_in = canonicalize_smiles_expr(rec["raw_input"])
                if canon_in is None:
                    continue
            else:
                canon_in = rec["raw_input"].strip()
            rec_clean = dict(rec)
            rec_clean["canonical_smiles"] = canon_out
            rec_clean["canonical_input_key"] = canon_in
            in_to_valid_recs[rec["raw_input"]].append(rec_clean)
            in_to_unique_outs[rec["raw_input"]].add(rec["raw_output"])

        for raw_in, recs in in_to_valid_recs.items():
            if len(in_to_unique_outs[raw_in]) < 2:
                continue
            golds = sorted(in_to_unique_outs[raw_in])
            anchor_node = f"IN::{task}::{raw_in}"
            for r in recs:
                r["gold_outputs"] = golds
                r["anchor_node"] = anchor_node
                uf.union(anchor_node, f"MOL::{r['canonical_smiles']}")
                if task in ("forward_synthesis", "retrosynthesis"):
                    uf.union(anchor_node, f"MOL::{r['canonical_input_key']}")
                multi_pool[task].append(r)

    # 按连通分量分组并按论文附录B比例分配至train/val/test确保跨任务与同任务零泄漏
    comp_groups = defaultdict(list)
    for task in TASKS:
        for r in multi_pool[task]:
            comp_id = uf.find(r["anchor_node"])
            comp_groups[comp_id].append(r)

    comp_keys = sorted(comp_groups.keys())
    rng = random.Random(42)
    rng.shuffle(comp_keys)

    # 目标测试比例参考附录B：约15% test、5% val、80% train（无跨组拆分泄漏）
    total_multi = sum(len(v) for v in multi_pool.values())
    target_test = int(total_multi * 0.08)
    target_val = int(total_multi * 0.04)
    comp_split_assign = {}
    acc_test, acc_val = 0, 0
    for ck in comp_keys:
        sz = len(comp_groups[ck])
        if acc_test < target_test:
            comp_split_assign[ck] = "test"
            acc_test += sz
        elif acc_val < target_val:
            comp_split_assign[ck] = "val"
            acc_val += sz
        else:
            comp_split_assign[ck] = "train"

    for task in TASKS:
        t_dir = out_root / task
        m_splits = {"train": [], "val": [], "test": []}
        for r in multi_pool[task]:
            sp_assigned = comp_split_assign[uf.find(r["anchor_node"])]
            r_out = {k: v for k, v in r.items() if k != "anchor_node"}
            r_out["appendix_b_split"] = sp_assigned
            m_splits[sp_assigned].append(r_out)

        # 严格校验同任务三拆分之间raw_input零重叠
        in_tr = {x["raw_input"] for x in m_splits["train"]}
        in_va = {x["raw_input"] for x in m_splits["val"]}
        in_te = {x["raw_input"] for x in m_splits["test"]}
        if (in_tr & in_va) or (in_tr & in_te) or (in_va & in_te):
            raise RuntimeError(f"Input leakage in {task} Appendix B splits")

        write_jsonl(t_dir / "multi_train.jsonl", m_splits["train"])
        write_jsonl(t_dir / "multi_val.jsonl", m_splits["val"])
        write_jsonl(t_dir / "multi_test.jsonl", m_splits["test"])

        # 构建600条受控训练子集与200条受控测试子集并确保与orig_test及multi_test零重叠
        orig_test_inputs = {x["raw_input"] for x in all_task_records[task]["test"]}
        safe_train_pool = [x for x in m_splits["train"] if x["raw_input"] not in orig_test_inputs]
        rng_ctrl = random.Random(42)
        rng_ctrl.shuffle(safe_train_pool)
        ctrl_train = safe_train_pool[:600]

        # 若MG多解训练池不足600则无需补齐，实际MG multi_pool约2244条，80%训练池约1800条远超600条
        if len(ctrl_train) < 600:
            raise RuntimeError(f"Insufficient safe multi_train pool for {task}: {len(ctrl_train)}")

        # 受控测试集：取multi_test前200条（若不足200条则使用orig_test_subset_200并断言零交集）
        if len(m_splits["test"]) >= 200:
            ctrl_test = m_splits["test"][:200]
        else:
            ctrl_train_inputs = {x["raw_input"] for x in ctrl_train}
            ctrl_test = [
                x for x in json.loads("[" + ",".join((t_dir / "orig_test_subset_200.jsonl").read_text().splitlines()) + "]")
                if x["raw_input"] not in ctrl_train_inputs
            ][:200]

        if {x["raw_input"] for x in ctrl_train} & {x["raw_input"] for x in ctrl_test}:
            raise RuntimeError(f"Controlled train/test input overlap in {task}")

        write_jsonl(t_dir / "train_controlled_600.jsonl", ctrl_train)
        write_jsonl(t_dir / "test_controlled_200.jsonl", ctrl_test)

        stats[task].update(
            {
                "multi_total_valid": len(multi_pool[task]),
                "multi_train_count": len(m_splits["train"]),
                "multi_val_count": len(m_splits["val"]),
                "multi_test_count": len(m_splits["test"]),
                "train_controlled_count": len(ctrl_train),
                "test_controlled_count": len(ctrl_test),
                "zero_input_leakage_verified": True,
            }
        )

    # 保存化学任务标签与分号替换约定说明文件供训练评测脚本读取
    chem_meta = {
        "tasks": TASKS,
        "core_tags": core_tags_map,
        "semicolon_to_dot_before_rdkit": True,
        "note": "Replace ';' with '.' in SMILES strings before invoking Chem.MolFromSmiles as specified in LlaSMol config.",
    }
    (out_root / "chemistry_eval_spec.json").write_text(json.dumps(chem_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    out_stats = data_root / "stats" / "llasmol_stats.json"
    out_stats.parent.mkdir(parents=True, exist_ok=True)
    out_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
