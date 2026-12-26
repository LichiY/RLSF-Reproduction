import argparse
import importlib.metadata
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

from rdkit import Chem
import sympy
import torch

from runtime_guard import enforce_single_gpu_and_memory_cap

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PACKAGES = [
    "torch",
    "transformers",
    "trl",
    "peft",
    "datasets",
    "accelerate",
    "bitsandbytes",
    "sympy",
    "rdkit",
    "scipy",
]


def check_packages() -> dict:
    # 核查全部必需Python包是否已安装并记录精确版本号
    versions = {}
    for pkg in REQUIRED_PACKAGES:
        spec = importlib.util.find_spec(pkg)
        if spec is None:
            raise RuntimeError(f"缺失必需依赖包: {pkg}")
        versions[pkg] = importlib.metadata.version(pkg)
    return versions


def benchmark_symbolic_tools(num_iters: int = 1000) -> dict:
    # 实测SymPy算术解析与RDKit分子校验及g++编译的真实延迟
    exprs = [
        "(8 - 4) * (7 - 1)",
        "6 / (1 - 3 / 4)",
        "(10 + 2) * (9 - 7)",
        "4 * 6 + 3 - 3",
    ]
    t0 = time.perf_counter()
    for i in range(num_iters):
        val = sympy.simplify(exprs[i % len(exprs)])
        _ = val == 24
    sympy_avg_sec = (time.perf_counter() - t0) / num_iters

    smiles_samples = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CCCCCC1=C(C)NC(/C=C2\\N=C(C3=CC=CN3)C=C2OC)=C1",
        "C(C)(C)N(C)(C)",
    ]
    t1 = time.perf_counter()
    for i in range(num_iters):
        mol = Chem.MolFromSmiles(smiles_samples[i % len(smiles_samples)])
        if mol is None:
            raise RuntimeError("基准SMILES解析失败")
        _ = Chem.MolToSmiles(mol, canonical=True)
    rdkit_avg_sec = (time.perf_counter() - t1) / num_iters

    gpp_ver = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=True)
    return {
        "sympy_avg_sec": round(sympy_avg_sec, 6),
        "rdkit_avg_sec": round(rdkit_avg_sec, 6),
        "gpp_version": gpp_ver.stdout.splitlines()[0],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "results" / "environment_probe.json"),
    )
    parser.add_argument("--max-memory-gb", type=float, default=22.5)
    args = parser.parse_args()

    gpu_info = enforce_single_gpu_and_memory_cap(args.max_memory_gb)
    pkg_versions = check_packages()
    tool_latency = benchmark_symbolic_tools()

    report = {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "gpu_guard": gpu_info,
        "packages": pkg_versions,
        "symbolic_tool_latency": tool_latency,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
