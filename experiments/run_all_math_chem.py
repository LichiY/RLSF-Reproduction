import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def run_step(script_path: Path, extra_args: list[str], env: dict[str, str]) -> None:
    # 在隔离单卡与指定临时目录环境下串行执行各阶段实验脚本并快速透传异常
    cmd = [sys.executable, "-u", str(script_path)] + extra_args
    print(f"[MathChem-Runner] Starting: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, check=False)
    elapsed = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"阶段脚本执行失败(exit={proc.returncode}, elapsed={elapsed}s): {script_path.name}")
    print(f"[MathChem-Runner] Finished {script_path.name} in {elapsed}s", flush=True)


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
    parser.add_argument("--second-model-path", type=str, default="")
    parser.add_argument("--tmpdir", type=str, default="./tmp")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage", type=str, default="all", choices=["all", "exp12", "exp3", "exp4"])
    args = parser.parse_args()

    env = os.environ.copy()
    visible = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        env["CUDA_VISIBLE_DEVICES"] = "0"
    elif "," in visible:
        raise RuntimeError(f"请将CUDA_VISIBLE_DEVICES设为单张显卡编号，当前为: {visible!r}")
    Path(args.tmpdir).mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = args.tmpdir
    env["TEMP"] = args.tmpdir
    env["TMP"] = args.tmpdir

    here = Path(__file__).resolve().parent
    t_global = time.perf_counter()

    if args.stage in ("all", "exp12"):
        exp12_args = [
            "--root",
            args.root,
            "--env-json",
            args.env_json,
            "--tmpdir",
            args.tmpdir,
            "--seed",
            str(args.seed),
        ]
        if args.second_model_path:
            exp12_args.extend(["--second-model-path", args.second_model_path])
        run_step(here / "run_game24.py", exp12_args, env)

    if args.stage in ("all", "exp3"):
        exp3_args = [
            "--root",
            args.root,
            "--env-json",
            args.env_json,
            "--tmpdir",
            args.tmpdir,
            "--seed",
            str(args.seed),
        ]
        run_step(here / "run_llasmol_chemistry.py", exp3_args, env)

    if args.stage in ("all", "exp4"):
        exp4_args = [
            "--root",
            args.root,
            "--tmpdir",
            args.tmpdir,
            "--seed",
            str(args.seed),
        ]
        run_step(here / "extract_math_chem_diagnostics.py", exp4_args, env)

    print(f"[MathChem-Runner] All requested stages ({args.stage}) completed in {round(time.perf_counter() - t_global, 2)}s", flush=True)


if __name__ == "__main__":
    main()
