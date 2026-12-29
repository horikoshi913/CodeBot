"""課題2の学習: 評価用の問題を除いた SFT と GRPO を、3つのシードで順に実行する。
runs/*/model.pt がある実行は飛ばすので、中断しても再実行できる。"""
import shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(name, script, *args):
    out = HERE / "runs" / name
    if (out / "model.pt").exists():
        print("済み:", name, flush=True)
        return
    shutil.rmtree(out, ignore_errors=True)  # 途中で止まった実行を消す
    print("開始:", name, flush=True)
    subprocess.run([sys.executable, str(HERE / script), *args, "--out", str(out)], check=True, cwd=HERE)


for s in ("0", "1", "2"):
    run(f"sft_s{s}", "train_sft.py", "--seed", s)
    run(f"grpo_last_s{s}", "train_grpo.py", "--seed", s, "--reward", "last", "--sft", f"runs/sft_s{s}/model.pt")
