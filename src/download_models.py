import argparse
import json
import os
import time
from pathlib import Path
from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HF_CACHE = os.environ.get(
    "HF_HUB_CACHE",
    str(Path(os.environ.get("HF_HOME", str(PROJECT_ROOT / "models"))) / "hub"),
)

DEFAULT_MODELS = [
    "unsloth/gemma-2b-it",
    "facebook/galactica-1.3b",
    "deepseek-ai/deepseek-coder-1.3b-base",
]

IGNORE_PATTERNS = [
    "*.msgpack",
    "*.h5",
    "*.ot",
    "*.gguf",
    "consolidated*",
    "original/*",
]


def main() -> None:
    # 将实验所需的开源基座模型快照缓存到指定目录并写入清单
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=str, default=DEFAULT_HF_CACHE)
    parser.add_argument(
        "--manifest",
        type=str,
        default=str(PROJECT_ROOT / "experiments" / "model_manifest.json"),
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.manifest)
    records = {}
    if manifest_path.exists():
        records = json.loads(manifest_path.read_text(encoding="utf-8"))

    for repo_id in args.models:
        t0 = time.perf_counter()
        local_dir = snapshot_download(
            repo_id=repo_id,
            cache_dir=str(cache_dir),
            ignore_patterns=IGNORE_PATTERNS,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        records[repo_id] = {
            "snapshot_path": local_dir,
            "download_sec": elapsed,
        }
        print(f"Downloaded {repo_id} -> {local_dir} in {elapsed}s", flush=True)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved model manifest to", manifest_path, flush=True)


if __name__ == "__main__":
    main()
