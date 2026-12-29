"""課題2(必須): 評価用を除いたSFT直後とGRPO後(公式の報酬)を同じ条件で評価する。"""
import json
from common import *
from train_grpo import acc, eval_add

N = 20
tok, res = load_tokenizer(), {"env": environment(), "sampled_n": N}
for s in (0, 1, 2):
    train, held = make_split(s)
    for stage, d in (("sft", f"sft_s{s}"), ("grpo", f"grpo_last_s{s}")):
        cfg = json.loads((HERE / "runs" / d / "config.json").read_text(encoding="utf-8"))
        assert [tuple(h) for h in cfg["heldout"]] == held and cfg["iters"] == 500
        model, out = GPT.load_from(HERE / "runs" / d / "model.pt"), {}
        for name, probs in (("train", train), ("held", held)):
            rows = eval_add(model, tok, probs)
            set_seed(s)
            ps = [p for p in probs for _ in range(N)]
            g = generate_batch(model, tok, [chat_prompt(f"{a}+{b}=") for a, b in ps], 32, 1.0, 256)
            # 正解のトークン列(+終端)に割り当てた確率
            pr = []
            for a, b in probs:
                c, t = tok.encode(chat_prompt(f"{a}+{b}=")), tok.encode(str(a + b) + EOT)
                with torch.no_grad():
                    lp = model.eval()(torch.tensor([c + t]))[0].log_softmax(-1)
                pr.append(float(np.exp(sum(lp[len(c) - 1 + i, k].item() for i, k in enumerate(t)))))
            err = [abs(int(r["resp"]) - r["a"] - r["b"]) for r in rows if re.fullmatch(r"\d+", r["resp"])]
            out[name] = {"n": len(rows), "greedy": acc(rows), "sampled": np.mean([score_exact(a + b, t) for (a, b), (t, _) in zip(ps, g)]),
                         "p_correct": np.mean(pr), "mean_abs_err": np.mean(err), "n_numeric": len(err),
                         "within1": sum(e <= 1 for e in err) / len(rows), "rows": rows}
            print(s, stage, name, {k: round(float(v), 3) for k, v in out[name].items() if k != "rows"}, flush=True)
        print("  held:", " ".join(f"{r['a']}+{r['b']}={r['resp']}" for r in out["held"]["rows"]))
        res[f"{stage}_s{s}"] = out
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results/task2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
