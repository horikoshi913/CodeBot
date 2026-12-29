"""評価用の足し算を除いたSFT。公式 ch03/03_sft.py と同じ設定。
高速化: 固定長256でなくバッチ内最大長へパディング(損失は同じ。test_eval.py で確認)。"""
import argparse, json, time
from itertools import cycle
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from common import *


def make_sample(tok, instruction, response, context_len=256):
    p, r = tok.encode(chat_prompt(instruction)), tok.encode(response + EOT)
    return (p + r)[:-1][:context_len], ([-100] * len(p) + r)[1:][:context_len]


def collate(batch, pad_to=None):
    n = pad_to or max(len(i) for i, _ in batch)
    return (torch.tensor([i + [0] * (n - len(i)) for i, _ in batch]),
            torch.tensor([l + [-100] * (n - len(l)) for _, l in batch]))


def sft_loss(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    tok = load_tokenizer()
    train, held = make_split(a.seed)
    banned = {f"{x}+{y}=" for x, y in held}
    data = [d for d in load_sft_data() if d["instruction"] not in banned]
    cfg = {"stage": "sft", "seed": a.seed, "iters": a.iters, "lr": 3e-4, "batch_size": 32,
           "n_samples": len(data), "heldout": held, "env": environment()}
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    set_seed(a.seed)
    model = GPT.load_from(MODELS["pretrain"])  # 公式同様 train モード(dropout有効)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    # cycle は最初の1周のバッチを保存して繰り返す(公式コードの挙動のまま)
    it = cycle(DataLoader([make_sample(tok, d["instruction"], d["response"]) for d in data],
                          batch_size=32, shuffle=True, collate_fn=collate))
    t0, losses = time.time(), []
    for i in range(a.iters):
        loss = sft_loss(model, *next(it))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
        if i % 25 == 0:
            print(i, f"{loss.item():.4f}", f"{time.time()-t0:.0f}s", flush=True)
    model.save(out / "model.pt")
    (out / "log.json").write_text(json.dumps({"loss": losses, "seconds": time.time() - t0}))


if __name__ == "__main__":
    main()
