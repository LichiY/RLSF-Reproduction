import ast
import hashlib
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""


def sha256_of(path: Path) -> str:
    # 计算文件SHA256校验值
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def audit_python_scripts(script_dir: Path) -> list[dict]:
    # 核查data/scripts下所有Python脚本无顶部docstring且无shebang
    checked = []
    for py_file in sorted(script_dir.glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        if src.startswith("#!"):
            raise RuntimeError(f"Shebang violation in {py_file}")
        tree = ast.parse(src, filename=str(py_file))
        if ast.get_docstring(tree) is not None:
            raise RuntimeError(f"Module docstring violation in {py_file}")
        checked.append({"script": py_file.name, "lines": len(src.splitlines()), "clean": True})
    return checked


def main() -> None:
    data_root = Path(__file__).resolve().parents[1]
    target_dirs = ["game24", "ext_hard24", "spoc", "llasmol", "ext_mbpp", "ext_humaneval"]

    entries = []
    for sub in target_dirs:
        base = data_root / sub
        for fp in sorted(base.rglob("*")):
            if not fp.is_file():
                continue
            if "testcases/" in str(fp.relative_to(data_root)):
                continue
            rel = str(fp.relative_to(data_root))
            size_b = fp.stat().st_size
            digest = sha256_of(fp)
            if fp.suffix == ".jsonl":
                with open(fp, "r", encoding="utf-8") as f:
                    first_obj = None
                    count = 0
                    for ln in f:
                        if ln.strip():
                            obj = json.loads(ln)
                            if first_obj is None:
                                first_obj = obj
                            count += 1
                entries.append(
                    {
                        "rel_path": rel,
                        "path": f"./data/{rel}",
                        "records": count,
                        "bytes": size_b,
                        "sha256": digest,
                        "schema_keys": list(first_obj.keys()) if first_obj else [],
                    }
                )
            elif fp.suffix == ".json":
                obj = json.loads(fp.read_text(encoding="utf-8"))
                entries.append(
                    {
                        "rel_path": rel,
                        "path": f"./data/{rel}",
                        "records": len(obj) if isinstance(obj, (dict, list)) else 1,
                        "bytes": size_b,
                        "sha256": digest,
                        "schema_keys": list(obj.keys()) if isinstance(obj, dict) else [],
                    }
                )

    # 统计SPoC解压后的测试用例文件总数
    tc_files = list((data_root / "spoc" / "testcases").rglob("*.txt"))
    scripts_audit = audit_python_scripts(data_root / "scripts")

    manifest = {
        "data_root": "./data",
        "spoc_testcase_txt_files": len(tc_files),
        "python_scripts_compliance": scripts_audit,
        "files": entries,
    }
    manifest_path = data_root / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Manifest generated with {len(entries)} files, {len(tc_files)} SPoC testcase files, {len(scripts_audit)} compliant scripts.")


if __name__ == "__main__":
    main()
