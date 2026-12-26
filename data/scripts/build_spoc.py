import csv
import json
import os
import random
import subprocess
import sys
import tempfile
import zipfile
from collections import OrderedDict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

# 论文第4.1节规定的21条标准C++预处理器指令加using namespace std前缀
CPP_21_HEADERS = [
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
]
CPP_PREAMBLE = "\n".join(CPP_21_HEADERS + ["using namespace std;"]) + "\n"
PREAMBLE_LINE_COUNT = 22


def parse_spoc_tsv(tsv_text: str) -> list[dict]:
    # 将SPoC行级TSV按probid与subid聚合为完整程序级样本并按主workerid消除同号重复行
    programs: OrderedDict[tuple[str, str], dict] = OrderedDict()
    reader = csv.DictReader(tsv_text.splitlines(), delimiter="\t")
    for row in reader:
        probid = row["probid"].strip()
        subid = row["subid"].strip()
        workerid = row["workerid"].strip()
        line_no = int(row["line"])
        key = (probid, subid)
        if key not in programs:
            programs[key] = {
                "probid": probid,
                "subid": subid,
                "workerid": workerid,
                "lines_by_idx": {},
            }
        cand = {
            "line": line_no,
            "indent": int(row["indent"]),
            "text": row["text"],
            "code": row["code"],
            "workerid": workerid,
        }
        existing = programs[key]["lines_by_idx"].get(line_no)
        if existing is None:
            programs[key]["lines_by_idx"][line_no] = cand
        elif existing["workerid"] != programs[key]["workerid"] and workerid == programs[key]["workerid"]:
            programs[key]["lines_by_idx"][line_no] = cand
        elif not existing["text"].strip() and cand["text"].strip():
            existing["text"] = cand["text"]

    results = []
    for (probid, subid), prog in programs.items():
        lines = [prog["lines_by_idx"][k] for k in sorted(prog["lines_by_idx"])]
        pseudo_lines = []
        code_lines = []
        for ln in lines:
            ind = "    " * ln["indent"]
            code_lines.append(f"{ind}{ln['code']}")
            if ln["text"].strip():
                pseudo_lines.append(f"{ind}{ln['text'].strip()}")
            else:
                # 保留结构性空描述行对应的代码块边界提示以防缩进歧义
                pseudo_lines.append(f"{ind}{ln['code'].strip()}")
        pseudocode = "\n".join(pseudo_lines)
        gold_code = "\n".join(code_lines)
        prompt = (
            "Output a C++ code for the following pseudo-code in NL.\n"
            "###Pseudo-code in NL:\n"
            f"{pseudocode}\n"
            "###C++ code:\n"
        )
        results.append(
            {
                "probid": probid,
                "subid": subid,
                "workerid": prog["workerid"],
                "num_lines": len(lines),
                "pseudocode": pseudocode,
                "prompt": prompt,
                "gold_code": gold_code,
            }
        )
    return results


def count_testcases(tc_path: Path) -> int:
    # 统计单个SPoC测试用例文件中的输入输出对数量
    if not tc_path.exists():
        return 0
    content = tc_path.read_text(encoding="utf-8", errors="replace")
    return content.count("###ENDOUTPUT###")


def check_gpp_compile(code_body: str, tmpdir: Path) -> bool:
    # 调用系统g++在-std=c++17 -O2 -w参数下验证前置21条头文件的C++源码能否零错误编译
    src_file = tmpdir / "prog.cpp"
    obj_file = tmpdir / "prog.o"
    src_file.write_text(CPP_PREAMBLE + code_body + "\n", encoding="utf-8")
    proc = subprocess.run(
        ["g++", "-std=c++17", "-O2", "-w", "-c", str(src_file), "-o", str(obj_file)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    return proc.returncode == 0


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    reloaded_len = sum(1 for line in open(path, "r", encoding="utf-8") if line.strip())
    if reloaded_len != len(records):
        raise RuntimeError(f"JSONL reload count mismatch for {path}")


def main() -> None:
    if len(CPP_21_HEADERS) != 21:
        raise RuntimeError("CPP_21_HEADERS must have exact length 21")

    data_root = Path(__file__).resolve().parents[1]
    raw_zip = data_root / "_raw_cache" / "spoc" / "spoc.zip"
    spoc_dir = data_root / "spoc"
    tc_root = spoc_dir / "testcases"
    spoc_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(raw_zip, "r") as zf:
        # 解压全部testcases文件供g++编译后执行功能正确率测试
        for zi in zf.infolist():
            if zi.filename.startswith("testcases/") and not zi.is_dir():
                rel = Path(zi.filename).relative_to("testcases")
                target = tc_root / rel
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(zf.read(zi.filename))

        testp_tsv = zf.read("test/spoc-testp.tsv").decode("utf-8")
        train_tsv = zf.read("train/spoc-train.tsv").decode("utf-8")

    testp_progs = parse_spoc_tsv(testp_tsv)
    train_all_progs = parse_spoc_tsv(train_tsv)

    testp_probs = {p["probid"] for p in testp_progs}
    train_probs = {p["probid"] for p in train_all_progs}

    # 关联测试用例路径并核验零泄漏
    if testp_probs & train_probs:
        raise RuntimeError(f"Problem leakage between train and TESTP: {testp_probs & train_probs}")

    for item in testp_progs + train_all_progs:
        pid = item["probid"]
        tc_file = tc_root / pid / f"{pid}_testcases.txt"
        item["testcase_file"] = str(tc_file)
        item["num_testcases"] = count_testcases(tc_file)

    # 筛选适配单卡预算的600条受控训练子集并用真实g++逐条验证编译通过
    rng = random.Random(42)
    candidates = [p for p in train_all_progs if 5 <= p["num_lines"] <= 35 and p["num_testcases"] > 0]
    rng.shuffle(candidates)

    tmp_root = os.environ.get("TMPDIR") or None
    controlled_train = []
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmpdir:
        tmp_path = Path(tmpdir)
        for cand in candidates:
            if check_gpp_compile(cand["gold_code"], tmp_path):
                controlled_train.append(cand)
                if len(controlled_train) == 600:
                    break

        # 同步抽检TESTP前200条Gold代码在21头文件前缀下的编译率与构建200条分层快速评测子集
        testp_sample_pool = [p for p in testp_progs if p["num_testcases"] > 0]
        rng_eval = random.Random(42)
        rng_eval.shuffle(testp_sample_pool)
        testp_eval_subset = testp_sample_pool[:200]
        eval_gold_compilable = sum(1 for p in testp_eval_subset if check_gpp_compile(p["gold_code"], tmp_path))

    if len(controlled_train) != 600:
        raise RuntimeError(f"Expected 600 compilable controlled training samples, got {len(controlled_train)}")

    write_jsonl(spoc_dir / "testp_full.jsonl", testp_progs)
    write_jsonl(spoc_dir / "testp_eval_subset_200.jsonl", testp_eval_subset)
    write_jsonl(spoc_dir / "train_full.jsonl", train_all_progs)
    write_jsonl(spoc_dir / "train_controlled_600.jsonl", controlled_train)

    preamble_meta = {
        "num_include_directives": len(CPP_21_HEADERS),
        "headers": CPP_21_HEADERS,
        "using_line": "using namespace std;",
        "preamble_text": CPP_PREAMBLE,
        "preamble_line_count": PREAMBLE_LINE_COUNT,
        "error_line_zero_based_offset_formula": "generated_line_idx_0based = gpp_reported_1based_line - 23",
    }
    (spoc_dir / "cpp_preamble.json").write_text(json.dumps(preamble_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    stats = {
        "total_problems": len(testp_probs | train_probs),
        "total_pairs": len(testp_progs) + len(train_all_progs),
        "testp_problems": len(testp_probs),
        "testp_pairs": len(testp_progs),
        "train_all_problems": len(train_probs),
        "train_all_pairs": len(train_all_progs),
        "train_controlled_count": len(controlled_train),
        "train_controlled_unique_problems": len({p["probid"] for p in controlled_train}),
        "train_controlled_gold_compile_rate": "600/600 (100.0%)",
        "testp_eval_subset_count": len(testp_eval_subset),
        "testp_eval_subset_gold_compilable": f"{eval_gold_compilable}/{len(testp_eval_subset)}",
    }
    out_stats = data_root / "stats" / "spoc_stats.json"
    out_stats.parent.mkdir(parents=True, exist_ok=True)
    out_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
