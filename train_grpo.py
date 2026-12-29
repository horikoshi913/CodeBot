"""評価用の足し算を除いたGRPO。公式 ch03/09_grpo.py と同じ損失・設定で、報酬関数だけ選べる。
高速化: (1)生成をバッチ化 (2)アドバンテージが全部0の群は勾配が0なので順伝播を省く
        (正規化の分母は省く前のサンプル数のまま。test_eval.py で確認)。
公式との差: 生成は最大32トークン(公式は1000)。"""
import argparse, json, time
from itertools import cycle
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from common import *

MAX_NEW = 32


def token_probs(model, ids):
    p = F.softmax(model(ids)[:, :-1], -1)
    return p.gather(-1, ids[:, 1:, None]).squeeze(-1)


def grpo_loss(model, old_probs, ids, mask, adv, n_total, eps=0.2):
    ratio = token_probs(model, ids) / (old_probs + 1e-8)
    adv = adv[:, None]
    obj = torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv) * mask[:, 1:]
    return -obj.sum() / n_total


def make_batch(tok, prompts, responses):
    rows = [(tok.encode(p), tok.encode(r)) for p, r in zip(prompts, responses)]
    n = max(len(p) + len(r) for p, r in rows)
    ids = torch.tensor([p + r + [0] * (n - len(p) - len(r)) for p, r in rows])
    mask = torch.tensor([[0.] * len(p) + [1.] * len(r) + [0.] * (n - len(p) - len(r)) for p, r in rows])
    return ids, mask


def eval_add(model, tok, problems):
    res = generate_batch(model, tok, [chat_prompt(f"{a}+{b}=") for a, b in problems], MAX_NEW, 0)
    rows = [{"a": a, "b": b, "resp": r, "finished": f, "exact": score_exact(a + b, r),
             **{k: fn(a + b, r) for k, fn in REWARDS.items()}} for (a, b), (r, f) in zip(problems, res)]
    return rows


def acc(rows, key="exact"):
    return sum(r[key] for r in rows) / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--reward", choices=REWARDS, default="last")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    tok = load_tokenizer()
    train, held = make_split(a.seed)
    G, B, UPD = 8, 32, 2
    cfg = {"stage": "grpo", "seed": a.seed, "reward": a.reward, "iters": a.iters, "lr": 7e-6, "group_size": G,
           "batch_size": B, "updates": UPD, "temperature": 1.0, "eps": 0.2, "max_new_tokens": MAX_NEW,
           "sft": a.sft, "heldout": held, "env": environment()}
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    set_seed(a.seed)
    model, old = GPT.load_from(a.sft), GPT.load_from(a.sft)
    old.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=7e-6)
    it = cycle(DataLoader(train, batch_size=B, shuffle=True, collate_fn=list))
    fn, t0, log = REWARDS[a.reward], time.time(), []
    for i in range(a.iters):
        old.load_state_dict(model.state_dict())
        probs = [p for p in next(it) for _ in range(G)]
        prompts = [chat_prompt(f"{x}+{y}=") for x, y in probs]
        resp = [r for r, _ in generate_batch(old, tok, prompts, MAX_NEW, 1.0, batch_size=256)]
        rew = torch.tensor([fn(x + y, r) for (x, y), r in zip(probs, resp)]).view(-1, G)
        exact = sum(score_exact(x + y, r) for (x, y), r in zip(probs, resp)) / len(probs)
        adv = (rew - rew.mean(1, keepdim=True)).flatten()
        keep = (adv != 0).nonzero().flatten().tolist()
        if keep:
            ids, mask = make_batch(tok, [prompts[k] for k in keep], [resp[k] for k in keep])
            with torch.no_grad():
                op = token_probs(old, ids)
        for _ in range(UPD):
            opt.zero_grad(set_to_none=False)
            if keep:
                grpo_loss(model, op, ids, mask, adv[keep], len(probs)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        rec = {"iter": i, "reward": rew.mean().item(), "exact_sampled": exact, "n_active": len(keep)}
        if i % 25 == 0 or i == a.iters - 1:
            rec["train_acc"], rec["held_acc"] = acc(eval_add(model, tok, train)), acc(eval_add(model, tok, held))
            print(i, {k: round(v, 3) for k, v in rec.items()}, f"{time.time()-t0:.0f}s", flush=True)
        log.append(rec)
    model.save(out / "model.pt")
    (out / "log.json").write_text(json.dumps({"log": log, "seconds": time.time() - t0}))


if __name__ == "__main__":
    main()
