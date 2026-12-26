import json
import os
import tempfile
from pathlib import Path

from runtime_guard import enforce_single_gpu_and_memory_cap, ensure_tmpdir, set_global_seed
from rlsf_trainer import (
    RLSFPPOParams,
    SFTConfigParams,
    load_tokenizer,
    load_value_head_policy_from_sft,
    tokenize_response_with_offsets,
    train_ppo_symbolic,
    train_sft_lora,
)
from symbolic_reasoners import (
    ChemistryRDKitReasoner,
    CppCompilerReasoner,
    Game24SymbolicReasoner,
    PythonCodeReasoner,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_gemma_snapshot() -> str:
    # 优先从模型清单读取Gemma快照路径并回退至HF缓存目录
    manifest_path = PROJECT_ROOT / "experiments" / "model_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("google/gemma-2b-it", "unsloth/gemma-2b-it"):
            if key in manifest and Path(manifest[key]["snapshot_path"]).exists():
                return manifest[key]["snapshot_path"]

    local_models_dir = PROJECT_ROOT / "models" / "google--gemma-2b-it"
    if local_models_dir.exists():
        return str(local_models_dir)

    hf_home = Path(os.environ.get("HF_HOME", str(PROJECT_ROOT / "models" / ".hf_cache")))
    snaps_dir = hf_home / "hub" / "models--unsloth--gemma-2b-it" / "snapshots"
    if snaps_dir.exists():
        snaps = sorted([p for p in snaps_dir.iterdir() if p.is_dir()])
        if snaps:
            return str(snaps[0])
    return "google/gemma-2b-it"


def main() -> None:
    # 实测校验四大符号推理器的词元对齐精度与TRL稠密PPO单步梯度闭环
    tmpdir_root = ensure_tmpdir()
    enforce_single_gpu_and_memory_cap(22.5)
    set_global_seed(42)

    gemma_snap = resolve_gemma_snapshot()
    tok = load_tokenizer(gemma_snap)

    # 1. 验证24点SymPy符号推理器对论文图4错误案例的精确定位
    g24 = Game24SymbolicReasoner(reward_scale="0_1", boundary_mode="any_overlap")
    fig4_resp = "6 + 4 = 10 (left: 1 4 10)\n4 * 2 = 8 (left: 1 6 8)"
    r_ids, r_offs = tokenize_response_with_offsets(tok, fig4_resp, 64)
    fb_g24 = g24.score_propose_response("6 4 1 2", fig4_resp, r_offs)
    assert len(fb_g24.token_rewards) == len(r_ids), "24点词元奖励长度不匹配"
    assert any(x == 0.0 for x in fb_g24.token_rewards) and any(x == 1.0 for x in fb_g24.token_rewards)

    # 2. 验证化学RDKit符号推理器对论文Section5.1五价氮错误的定位
    chem = ChemistryRDKitReasoner(reward_scale="0_1", boundary_mode="any_overlap")
    bad_smi = "C(C)(C)N(C)(C)(C)"
    c_ids, c_offs = tokenize_response_with_offsets(tok, bad_smi, 64)
    fb_chem = chem.score_response("Generate tertiary amine molecule", bad_smi, "CCN(CC)CC", c_offs)
    assert len(fb_chem.token_rewards) == len(c_ids), "化学词元奖励长度不匹配"
    assert not fb_chem.is_valid and any(x == 0.0 for x in fb_chem.token_rewards)

    # 3. 验证C++编译器g++错误行定位与-std=c++17 -O2 -w通过率奖励
    cpp = CppCompilerReasoner(opt_flag="-O2")
    good_cpp = "int main() {\n    int a, b;\n    cin >> a >> b;\n    cout << a + b << endl;\n    return 0;\n}"
    bad_cpp = "int main() {\n    int a = 1\n    cout << a << endl;\n    return 0;\n}"
    _, off1 = tokenize_response_with_offsets(tok, good_cpp, 128)
    _, off2 = tokenize_response_with_offsets(tok, bad_cpp, 128)
    ts = [[{"input": "3 5\n", "output": "8"}], [{"input": "", "output": "1"}]]
    cpp_res, _ = cpp.evaluate_batch([good_cpp, bad_cpp], [off1, off2], ts, parallel_popen=True)
    assert cpp_res[0].is_valid and cpp_res[0].is_correct and cpp_res[0].pass_rate == 1.0
    assert not cpp_res[1].is_valid and any(x == 0.0 for x in cpp_res[1].token_rewards)

    # 4. 验证Python AST与断言子进程执行器
    py_r = PythonCodeReasoner()
    good_py = "def add_two(x, y):\n    return x + y\n"
    _, py_off = tokenize_response_with_offsets(tok, good_py, 64)
    py_res = py_r.evaluate_batch([good_py], [py_off], [["assert add_two(2, 3) == 5"]])
    assert py_res[0].is_correct and py_res[0].pass_rate == 1.0

    # 5. 验证SFT合并与TRL价值头单步稠密PPO更新闭环
    with tempfile.TemporaryDirectory(prefix="rlsf_smoke_sft_", dir=tmpdir_root) as tmp_ckpt:
        _, sft_hist = train_sft_lora(
            gemma_snap,
            tok,
            [("Input: 2 3 4 6\nPossible next steps:\n", "2 * 3 = 6 (left: 4 6 6)\n4 * 6 = 24 (left: 2 3 24)")],
            tmp_ckpt,
            SFTConfigParams(batch_size=1, epochs=1, max_seq_len=128),
        )
        vh = load_value_head_policy_from_sft(gemma_snap, tmp_ckpt, tok)

        def _fb(items, resps, offs):
            return [g24.score_propose_response(it["current_numbers"], rp, of) for it, rp, of in zip(items, resps, offs)]

        ppo_hist = train_ppo_symbolic(
            vh,
            tok,
            [{"prompt": "Input: 2 3 4 6\nPossible next steps:\n", "current_numbers": "2 3 4 6"}],
            _fb,
            feedback_mode="rlsf",
            cfg=RLSFPPOParams(
                rollout_prompts_per_step=1,
                num_return_sequences=2,
                mini_batch_size=2,
                ppo_epochs=1,
                total_ppo_steps=1,
                max_new_tokens=32,
            ),
            stop_strings=["Input:"],
        )
    print("SMOKE_OK", json.dumps({"sft": sft_hist[-1], "ppo": ppo_hist[-1]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
