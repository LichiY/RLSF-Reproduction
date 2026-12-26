import json
import urllib.request
import zipfile
from pathlib import Path


def download_file(url: str, dest: Path) -> None:
    # 流式下载远程数据包到本地磁盘
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"Already exists: {dest} ({dest.stat().st_size} bytes)")
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 RLSF-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    print(f"Downloaded: {dest} ({dest.stat().st_size} bytes)")


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 RLSF-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    raw_root = Path(__file__).resolve().parents[1] / "_raw_cache"
    raw_root.mkdir(parents=True, exist_ok=True)

    # 1. 下载24点4nums全量CSV及ToT官方prompt与脚本参考
    download_file(
        "https://raw.githubusercontent.com/princeton-nlp/tree-of-thought-llm/master/src/tot/data/24/24.csv",
        raw_root / "game24" / "24.csv",
    )
    download_file(
        "https://raw.githubusercontent.com/princeton-nlp/tree-of-thought-llm/master/src/tot/prompts/game24.py",
        raw_root / "game24" / "tot_prompts_game24.txt",
    )
    download_file(
        "https://raw.githubusercontent.com/princeton-nlp/tree-of-thought-llm/master/run.py",
        raw_root / "game24" / "tot_run_py.txt",
    )

    # 2. 下载MBPP与HumanEval官方Parquet文件
    for sub in ["full", "sanitized"]:
        tree = fetch_json(f"https://huggingface.co/api/datasets/google-research-datasets/mbpp/tree/main/{sub}")
        for item in tree:
            if item.get("path", "").endswith(".parquet"):
                p = item["path"]
                download_file(
                    f"https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/main/{p}",
                    raw_root / "mbpp" / p,
                )

    he_tree = fetch_json("https://huggingface.co/api/datasets/openai/openai_humaneval/tree/main/openai_humaneval")
    for item in he_tree:
        if item.get("path", "").endswith(".parquet"):
            p = item["path"]
            download_file(
                f"https://huggingface.co/datasets/openai/openai_humaneval/resolve/main/{p}",
                raw_root / "humaneval" / p,
            )

    # 3. 下载SPoC官方数据包
    download_file(
        "https://sumith1896.github.io/spoc/data/spoc.zip",
        raw_root / "spoc" / "spoc.zip",
    )

    # 4. 下载LlaSMol SMolInstruct数据包与加载定义
    download_file(
        "https://huggingface.co/datasets/osunlp/SMolInstruct/resolve/main/SMolInstruct.py",
        raw_root / "smolinstruct" / "SMolInstruct_loader.txt",
    )
    download_file(
        "https://huggingface.co/datasets/osunlp/SMolInstruct/resolve/main/data.zip",
        raw_root / "smolinstruct" / "data.zip",
    )

    # 列出两个zip包内部目录结构供下一步解析核对
    spoc_entries = []
    with zipfile.ZipFile(raw_root / "spoc" / "spoc.zip") as zf:
        for zi in zf.infolist()[:60]:
            spoc_entries.append({"name": zi.filename, "size": zi.file_size})
        spoc_total_files = len(zf.infolist())

    smol_entries = []
    with zipfile.ZipFile(raw_root / "smolinstruct" / "data.zip") as zf:
        for zi in zf.infolist():
            smol_entries.append({"name": zi.filename, "size": zi.file_size})

    manifest = {
        "spoc_total_entries": spoc_total_files,
        "spoc_head_entries": spoc_entries,
        "smol_entries": smol_entries,
    }
    (raw_root / "zip_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("All raw archives downloaded and inspected successfully.")


if __name__ == "__main__":
    main()
