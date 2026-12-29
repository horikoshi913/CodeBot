"""教科書の公式リポジトリ(固定コミット)と配布モデル3つを取得し、SHA256を確かめる。"""
import hashlib, subprocess, urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent / "deep-learning-from-scratch-6"
COMMIT = "c9b6e2ed531b08dd9f451a091a34e9645148e2e2"
URL = "https://huggingface.co/datasets/koki0702/zero-llm-data/resolve/main/codebot/"
SHA256 = {
    "model_pretrain.pt": "3e32e4103c5d58a89bed032b2c497e86eb26c58dd0ca42eeef7565d5910a3ecb",
    "model_sft.pt": "8d3f09b5737e0fbd27c25e337e0f69373ff29e1c2aecf24c1323ca41a8354f14",
    "model_grpo.pt": "e89848d846fe1a8bac5651dfac0c454685f401addbaaf340cf6ac8e9d939832d",
}

if not REPO.exists():
    subprocess.run(["git", "clone", "https://github.com/oreilly-japan/deep-learning-from-scratch-6.git", str(REPO)], check=True)
subprocess.run(["git", "-C", str(REPO), "checkout", "-q", COMMIT], check=True)
for name, want in SHA256.items():
    path = REPO / "codebot" / name
    if not path.exists():
        print("ダウンロード中:", name, flush=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL + name, tmp)
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != want:
        raise SystemExit(f"{path} の内容が、実験に使ったモデルと違います。削除してやり直してください。")
    print("OK", name)
