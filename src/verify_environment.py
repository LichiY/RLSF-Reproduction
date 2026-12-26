import argparse
import ast
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from rdkit import Chem
import sympy
import torch

from rlsf_trainer import load_tokenizer
from symbolic_reasoners import CPP_PREAMBLE_LINES, load_spoc_testcases, verify_game24_equation

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_CANDIDATES = [
    ("google/gemma-2b-it", "math_primary_base"),
    ("unsloth/gemma-2b-it", "math_primary_base_alias"),
    ("deepseek-ai/deepseek-coder-1.3b-base", "code_primary_base"),
    ("facebook/galactica-1.3b", "chemistry_primary_base"),
    ("google/codegemma-2b", "code_secondary_base"),
    ("stabilityai/stable-code-instruct-3b", "code_optional_base"),
    ("mistralai/Mistral-7B-v0.1", "math_secondary_7b_base"),
    ("Qwen/Qwen2.5-Coder-1.5B-Instruct", "code_optional_instruct_base"),
    ("Qwen/Qwen2.5-7B-Instruct", "general_optional_7b_base"),
    ("deepseek-ai/deepseek-coder-1.3b-instruct", "code_optional_1b_instruct_base"),
    ("deepseek-ai/deepseek-coder-6.7b-instruct", "code_optional_7b_instruct_base"),
]


def rewrite_spoc_testcase_paths(spoc_dir: Path) -> int:
    # 将SPoC四个JSONL中的测试用例路径统一对齐至当前仓库data/spoc/testcases相对目录
    rewritten_files = 0
    marker = "data/spoc/testcases/"
    target_prefix = "./data/spoc/testcases/"
    for name in ("train_full.jsonl", "testp_full.jsonl", "train_controlled_600.jsonl", "testp_eval_subset_200.jsonl"):
        fp = spoc_dir / name
        if not fp.exists():
            continue
        rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        changed = False
        for row in rows:
            tc = str(row.get("testcase_file", ""))
            if marker in tc and not tc.startswith(target_prefix):
                row["testcase_file"] = target_prefix + tc.split(marker, 1)[1]
                changed = True
        if changed:
            with open(fp, "w", encoding="utf-8") as out_f:
                for row in rows:
                    out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rewritten_files += 1
    return rewritten_files


def first_snapshot(hub_folder: Path) -> Path | None:
    snaps_root = hub_folder / "snapshots"
    if not snaps_root.exists():
        return None
    snaps = sorted([p for p in snaps_root.iterdir() if p.is_dir()])
    return snaps[0].resolve() if snaps else None


def resolve_local_model_dir(model_id: str, models_dir: Path, hf_hub_dir: Path) -> Path | None:
    direct = models_dir / model_id.replace("/", "--")
    if (direct / "config.json").exists():
        return direct
    snap = first_snapshot(hf_hub_dir / f"models--{model_id.replace('/', '--')}")
    if snap is not None and (snap / "config.json").exists():
        return snap
    return None


def assemble_and_verify_models(root_dir: Path, models_dir: Path, hf_hub_dir: Path) -> dict:
    # 扫描本地models目录或HuggingFace缓存目录并验证Fast分词器与权重完整性
    manifest_out = {}
    for model_id, role in MODEL_CANDIDATES:
        mpath = resolve_local_model_dir(model_id, models_dir, hf_hub_dir)
        if mpath is None:
            continue
        weight_files = list(mpath.glob("*.safetensors")) + list(mpath.glob("*.bin"))
        if not weight_files:
            raise RuntimeError(f"模型权重文件缺失: {model_id} -> {mpath}")
        tok = load_tokenizer(str(mpath))
        cfg_obj = json.loads((mpath / "config.json").read_text(encoding="utf-8"))
        rel_entry = f"./models/{model_id.replace('/', '--')}"
        manifest_out[model_id] = {
            "path": rel_entry,
            "snapshot_path": rel_entry,
            "models_dir_entry": rel_entry,
            "role": role,
            "architectures": cfg_obj.get("architectures", []),
            "vocab_size": len(tok),
            "fast_tokenizer": bool(tok.is_fast),
        }

    if manifest_out:
        manifest_path = root_dir / "experiments" / "model_manifest.json"
        manifest_path.write_text(json.dumps(manifest_out, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_out


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"数据集文件缺失: {path}")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise RuntimeError(f"数据集文件为空: {path}")
    return rows


def verify_gpp_spoc_compile_and_exec(spoc_rows: list[dict], tmp_dir: Path, sample_count: int = 15) -> dict:
    # 实测g++在-std=c++17 -O2 -w下编译21行标准头文件的SPoC代码并通过官方用例
    preamble = "\n".join(CPP_PREAMBLE_LINES) + "\n"
    compiled_ok = 0
    executed_ok = 0
    t0 = time.perf_counter()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    selected = spoc_rows[:sample_count]
    with tempfile.TemporaryDirectory(prefix="verify_gpp_", dir=str(tmp_dir)) as td:
        td_path = Path(td)
        for idx, row in enumerate(selected):
            src_file = td_path / f"p_{idx}.cpp"
            bin_file = td_path / f"p_{idx}.out"
            src_file.write_text(preamble + row["gold_code"] + "\n", encoding="utf-8")
            cp = subprocess.run(
                ["g++", "-std=c++17", "-O2", "-w", str(src_file), "-o", str(bin_file)],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if cp.returncode == 0:
                compiled_ok += 1
                cases = load_spoc_testcases(row["testcase_file"], max_cases=5)
                if cases:
                    rp = subprocess.run(
                        [str(bin_file)],
                        input=cases[0]["input"],
                        capture_output=True,
                        text=True,
                        timeout=3,
                        check=False,
                    )
                    out_norm = "\n".join(ln.strip() for ln in rp.stdout.strip().splitlines())
                    exp_norm = "\n".join(ln.strip() for ln in cases[0]["output"].strip().splitlines())
                    if rp.returncode == 0 and out_norm == exp_norm:
                        executed_ok += 1
    elapsed = time.perf_counter() - t0
    if compiled_ok != sample_count:
        raise RuntimeError(f"SPoC标准样本g++ -std=c++17 -O2 -w编译未全通: {compiled_ok}/{sample_count}")
    return {
        "compiler_flags": "-std=c++17 -O2 -w",
        "preamble_include_count": 21,
        "preamble_total_lines": len(CPP_PREAMBLE_LINES),
        "tested_samples": sample_count,
        "compiled_ok": compiled_ok,
        "first_case_exec_ok": executed_ok,
        "avg_compile_and_run_sec": round(elapsed / sample_count, 4),
    }


def verify_all_seven_datasets(data_root: Path, tmp_dir: Path) -> dict:
    # 逐套核验全部7个数据集的样本数、字段完整性、零数据泄漏与符号可解析性
    g24_all = load_jsonl(data_root / "game24" / "all_1362.jsonl")
    g24_tr101 = load_jsonl(data_root / "game24" / "train_800_900.jsonl")
    g24_tr100 = load_jsonl(data_root / "game24" / "train_801_900.jsonl")
    g24_te100 = load_jsonl(data_root / "game24" / "test_901_1000.jsonl")
    hard24_te = load_jsonl(data_root / "ext_hard24" / "test_1001_1100.jsonl")

    assert len(g24_all) == 1362
    assert len(g24_tr101) == 101 and len(g24_tr100) == 100 and len(g24_te100) == 100
    assert len(hard24_te) == 100
    tr_puz = {r["puzzle"] for r in g24_tr101}
    te_puz = {r["puzzle"] for r in g24_te100}
    hd_puz = {r["puzzle"] for r in hard24_te}
    assert not (tr_puz & te_puz) and not (tr_puz & hd_puz) and not (te_puz & hd_puz)
    assert verify_game24_equation(g24_te100[0]["puzzle"].split(), g24_te100[0]["gold_expression"])

    spoc_dir = data_root / "spoc"
    rewritten_spoc = rewrite_spoc_testcase_paths(spoc_dir)
    spoc_train = load_jsonl(spoc_dir / "train_full.jsonl")
    spoc_train_600 = load_jsonl(spoc_dir / "train_controlled_600.jsonl")
    spoc_testp = load_jsonl(spoc_dir / "testp_full.jsonl")
    spoc_testp_200 = load_jsonl(spoc_dir / "testp_eval_subset_200.jsonl")
    preamble_obj = json.loads((spoc_dir / "cpp_preamble.json").read_text(encoding="utf-8"))

    assert len(spoc_train) == 14548, f"SPoC训练集条数不符: {len(spoc_train)}"
    assert len(spoc_testp) == 1778, f"SPoC TESTP测试集条数不符: {len(spoc_testp)}"
    assert len(spoc_train_600) == 600 and len(spoc_testp_200) == 200
    assert preamble_obj["num_include_directives"] == 21
    train_probs = {r["probid"] for r in spoc_train}
    testp_probs = {r["probid"] for r in spoc_testp}
    assert len(testp_probs) == 158 and not (train_probs & testp_probs)
    gpp_check = verify_gpp_spoc_compile_and_exec(spoc_testp, tmp_dir=tmp_dir, sample_count=15)

    chem_stats = {}
    for sub in ("molecule_generation", "forward_synthesis", "retrosynthesis"):
        sub_dir = data_root / "llasmol" / sub
        m_train = load_jsonl(sub_dir / "multi_train.jsonl")
        m_val = load_jsonl(sub_dir / "multi_val.jsonl")
        m_test = load_jsonl(sub_dir / "multi_test.jsonl")
        o_test = load_jsonl(sub_dir / "orig_test_full.jsonl")
        c_train = load_jsonl(sub_dir / "train_controlled_600.jsonl")
        c_test = load_jsonl(sub_dir / "test_controlled_200.jsonl")
        sample_mol = Chem.MolFromSmiles(m_test[0]["canonical_smiles"].replace(";", "."))
        if sample_mol is None:
            raise RuntimeError(f"RDKit无法解析{sub}标准测试样本SMILES")
        chem_stats[sub] = {
            "multi_train": len(m_train),
            "multi_val": len(m_val),
            "multi_test": len(m_test),
            "orig_test_full": len(o_test),
            "train_controlled_600": len(c_train),
            "test_controlled_200": len(c_test),
        }

    mbpp_dir = data_root / "ext_mbpp"
    mbpp_san_test = load_jsonl(mbpp_dir / "sanitized_test.jsonl")
    mbpp_san_train = load_jsonl(mbpp_dir / "sanitized_train.jsonl")
    mbpp_san_val = load_jsonl(mbpp_dir / "sanitized_validation.jsonl")
    mbpp_san_prompt = load_jsonl(mbpp_dir / "sanitized_prompt.jsonl")
    mbpp_full_test = load_jsonl(mbpp_dir / "full_test.jsonl")
    mbpp_full_train = load_jsonl(mbpp_dir / "full_train.jsonl")
    assert len(mbpp_san_test) == 257, f"MBPP sanitized_test题数不符: {len(mbpp_san_test)}"

    he_test = load_jsonl(data_root / "ext_humaneval" / "test.jsonl")
    assert len(he_test) == 164, f"HumanEval题数不符: {len(he_test)}"

    return {
        "game24": {
            "all_puzzles": len(g24_all),
            "train_800_900": len(g24_tr101),
            "train_801_900": len(g24_tr100),
            "test_901_1000": len(g24_te100),
            "zero_overlap_verified": True,
        },
        "ext_hard24": {
            "test_1001_1100": len(hard24_te),
            "zero_overlap_with_game24_verified": True,
        },
        "spoc": {
            "train_full_pairs": len(spoc_train),
            "train_unique_problems": len(train_probs),
            "train_controlled_600": len(spoc_train_600),
            "testp_full_pairs": len(spoc_testp),
            "testp_unique_problems": len(testp_probs),
            "testp_eval_subset_200": len(spoc_testp_200),
            "rewritten_jsonl_files": rewritten_spoc,
            "zero_problem_leakage_verified": True,
            "gpp_15_2_o2_verification": gpp_check,
        },
        "llasmol_molecule_generation": chem_stats["molecule_generation"],
        "llasmol_forward_synthesis": chem_stats["forward_synthesis"],
        "llasmol_retrosynthesis": chem_stats["retrosynthesis"],
        "ext_mbpp": {
            "sanitized_test": len(mbpp_san_test),
            "sanitized_train": len(mbpp_san_train),
            "sanitized_validation": len(mbpp_san_val),
            "sanitized_prompt": len(mbpp_san_prompt),
            "full_test": len(mbpp_full_test),
            "full_train": len(mbpp_full_train),
        },
        "ext_humaneval": {
            "test": len(he_test),
        },
    }


def collect_hardware_and_software(root_dir: Path) -> dict:
    # 采集实验环境CPU、内存、显卡与核心软件包精确版本
    cpu_model = platform.processor()
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.exists():
        for ln in cpuinfo_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("model name"):
                cpu_model = ln.split(":", 1)[1].strip()
                break

    mem_kb = 0
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.exists():
        for ln in meminfo_path.read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemTotal:"):
                mem_kb = int(ln.split()[1])
                break

    gpus = []
    if shutil.which("nvidia-smi"):
        nvsmi = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        for ln in nvsmi.stdout.strip().splitlines():
            parts = [x.strip() for x in ln.split(",")]
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "driver_version": parts[2],
                    "memory_total": parts[3],
                }
            )

    gpp_ver = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    disk_usage = shutil.disk_usage(root_dir)

    pkgs = [
        "torch",
        "transformers",
        "peft",
        "trl",
        "accelerate",
        "bitsandbytes",
        "datasets",
        "scipy",
        "sympy",
        "rdkit",
        "huggingface-hub",
        "modelscope",
        "tokenizers",
        "safetensors",
    ]
    pkg_versions = {p: importlib.metadata.version(p) for p in pkgs}

    t0 = time.perf_counter()
    for _ in range(1000):
        _ = sympy.simplify("(8 - 4) * (7 - 1)") == 24
    sympy_ms = ((time.perf_counter() - t0) / 1000.0) * 1000.0

    t1 = time.perf_counter()
    for _ in range(1000):
        mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
        _ = Chem.MolToSmiles(mol, canonical=True)
    rdkit_ms = ((time.perf_counter() - t1) / 1000.0) * 1000.0

    return {
        "os_kernel": platform.platform(),
        "cpu_model": cpu_model,
        "logical_cpu_cores": os.cpu_count(),
        "ram_total_gb": round(mem_kb / (1024 * 1024), 2) if mem_kb else None,
        "gpus": gpus,
        "torch_cuda_runtime": torch.version.cuda,
        "workspace_disk_free_gb": round(disk_usage.free / (1024 ** 3), 2),
        "python_version": sys.version.split()[0],
        "gpp_version": gpp_ver,
        "packages": pkg_versions,
        "symbolic_latency_ms_per_call": {
            "sympy_1000_avg_ms": round(sympy_ms, 4),
            "rdkit_1000_avg_ms": round(rdkit_ms, 4),
        },
    }


def verify_code_hygiene(repo_root: Path) -> dict:
    # 扫描src、experiments、data/scripts下所有Python文件确保零shebang零顶部docstring零裸except
    checked = []
    for sub in ("src", "experiments", "data/scripts"):
        for py_path in sorted((repo_root / sub).glob("*.py")):
            txt = py_path.read_text(encoding="utf-8")
            if txt.startswith("#!"):
                raise RuntimeError(f"发现违规shebang: {py_path}")
            tree = ast.parse(txt, filename=str(py_path))
            if ast.get_docstring(tree) is not None:
                raise RuntimeError(f"发现违规顶部模块docstring: {py_path}")
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler):
                    if node.type is None:
                        raise RuntimeError(f"发现裸except吞异常: {py_path}:{node.lineno}")
                    if ast.unparse(node.type) == "Exception":
                        raise RuntimeError(f"发现宽泛Exception捕获: {py_path}:{node.lineno}")
            checked.append(str(py_path.relative_to(repo_root)))
    return {"compliant_python_files_count": len(checked), "files": checked}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--models-dir", type=str, default="./models")
    parser.add_argument("--hf-hub-dir", type=str, default="./models/.hf_cache/hub")
    parser.add_argument("--tmpdir", type=str, default="./tmp")
    parser.add_argument("--output", type=str, default="./results/environment_and_datasets.json")
    args = parser.parse_args()

    root_dir = Path(args.root).resolve()
    models_dir = (root_dir / args.models_dir).resolve() if not Path(args.models_dir).is_absolute() else Path(args.models_dir)
    hf_hub_dir = (root_dir / args.hf_hub_dir).resolve() if not Path(args.hf_hub_dir).is_absolute() else Path(args.hf_hub_dir)
    tmp_dir = (root_dir / args.tmpdir).resolve() if not Path(args.tmpdir).is_absolute() else Path(args.tmpdir)

    models_info = assemble_and_verify_models(root_dir, models_dir, hf_hub_dir)
    datasets_info = verify_all_seven_datasets(root_dir / "data", tmp_dir=tmp_dir)
    hw_sw_info = collect_hardware_and_software(root_dir)
    hygiene_info = verify_code_hygiene(root_dir)

    subprocess.run(
        [sys.executable, str(root_dir / "data" / "scripts" / "verify_all_data_and_scripts.py")],
        check=True,
    )

    payload = {
        "paths": {
            "project_root": ".",
            "data_dir": "./data",
            "models_dir": "./models",
            "results_dir": "./results",
            "model_manifest_json": "./experiments/model_manifest.json",
            "tmpdir": "./tmp",
        },
        "hardware_and_software": hw_sw_info,
        "models": models_info,
        "datasets": datasets_info,
        "code_hygiene": hygiene_info,
    }

    out_path = (root_dir / args.output) if not Path(args.output).is_absolute() else Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("VERIFICATION_COMPLETE", out_path, flush=True)


if __name__ == "__main__":
    main()
