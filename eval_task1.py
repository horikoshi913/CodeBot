"""課題1: 配布モデル3つを同じ条件で評価する。 python eval_task1.py [--quick]"""
import argparse, importlib, json, time
import torch.nn.functional as F
from common import *
from ood_data import INSTRUCTIONS, SNIPPETS

STDLIB = ["textwrap", "bisect", "heapq", "statistics", "fractions", "colorsys", "calendar", "shlex", "difflib", "string"]
SEED = 0


def stdlib_functions():
    """標準ライブラリの3〜15行の関数(docstringとコメントは ast 経由で落ちる/除く)。"""
    out = []
    for m in STDLIB:
        src = Path(importlib.import_module(m).__file__).read_text(encoding="utf-8")
        for n in ast.parse(src).body:
            if isinstance(n, ast.FunctionDef):
                if ast.get_docstring(n) and len(n.body) > 1:
                    n.body = n.body[1:]
                code = ast.unparse(n)
                if 3 <= code.count("\n") + 1 <= 15:
                    out.append(code)
    return out


@torch.no_grad()
def doc_loss(model, tok, contexts, targets):
    """(文脈, 対象) ごとに、対象トークンの損失の合計と個数を返す。256トークンで切る。"""
    model.eval()
    rows = []
    for c, t in zip(contexts, targets):
        ci, ti = tok.encode(c), tok.encode(t)
        x = torch.tensor([(ci + ti)[:model.max_context_len + 1]])
        l = F.cross_entropy(model(x[:, :-1])[0], x[0, 1:], reduction="none")[len(ci) - 1:]
        rows.append((l.sum().item(), l.numel()))
    return rows


def boot(rows, n=1000):
    """文書単位のブートストラップ95%区間(トークン平均損失)。"""
    a = np.array(rows, float); r = np.random.default_rng(0)
    b = [a[i].sum(0) for i in r.integers(0, len(a), (n, len(a)))]
    b = [x[0] / x[1] for x in b]
    return {"loss": a[:, 0].sum() / a[:, 1].sum(), "lo": np.quantile(b, .025), "hi": np.quantile(b, .975),
            "docs": len(a), "tokens": int(a[:, 1].sum())}


def addition_sets():
    r = random.Random(SEED)
    two = r.sample([(a, b) for a in range(10, 100) for b in range(10, 100)], 100)
    mixed = r.sample([(a, b) for a in range(10, 20) for b in range(1, 10)] + [(b, a) for a in range(10, 20) for b in range(1, 10)], 100)
    zero = [(0, b) for b in range(10)] + [(a, 0) for a in range(1, 10)]
    return {"in_1to9": all_pairs(), "ood_zero": zero, "ood_teen_plus_1digit": mixed, "ood_2digit": two}


FORMATS = {"chat": lambda a, b: chat_prompt(f"{a}+{b}="), "chat_spaces": lambda a, b: chat_prompt(f"{a} + {b} ="),
           "chat_words": lambda a, b: chat_prompt(f"What is {a}+{b}?"), "raw": lambda a, b: f"{a}+{b}="}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    tok, corpus, sft = load_tokenizer(), load_corpus(), load_sft_data()
    r = random.Random(SEED)
    in_docs = r.sample([c for c in corpus if 3 <= c.count("\n") + 1 <= 15], 200)
    std = stdlib_functions()
    cset = set(corpus)
    assert not [s for s in SNIPPETS + std if s in cset] and all(map(parses, SNIPPETS + std))
    seen = {d["instruction"].lower() for d in sft}
    assert not [i for i in INSTRUCTIONS if i.lower() in seen]
    talk = [d for d in sft if not re.fullmatch(r"\d+\+\d+=", d["instruction"])]
    talk_s = r.sample(talk, 200)
    in_code_inst = [d["instruction"] for d in r.sample([d for d in talk if is_code(d["response"])], 30)]
    first = lambda docs: [d.split("\n")[0] + "\n" for d in docs]
    pref_in = first(r.sample([c for c in corpus if 3 <= c.count("\n") + 1 <= 15 and parses(c)], 24))
    prefixes = {"in_corpus": pref_in, "ood_snippets": first(SNIPPETS)}
    lines = {l.strip() for c in corpus for l in c.split("\n")}
    ov = lambda docs: float(np.mean([l.strip() in lines for d in docs for l in d.split("\n")]))
    cfg = {"seed": SEED, "alpaca_prompt": chat_prompt("{q}"), "add_max_new": 32, "syntax_max_new": 128,
           "syntax_temps": {"greedy": 0, "sampled": 1.0}, "syntax_samples": 3, "add_sampled_n": 10,
           "score_add": "応答全体が正解の整数のみ(exact)。公式の「最後の数値」も併記(last)",
           "score_syntax": "ast.parse 成功(parse) / さらに代入・呼出・制御構文などを含む(code)",
           "line_overlap_with_corpus": {"snippets": ov(SNIPPETS), "stdlib": ov(std)},
           "corpus_parse_rate": float(np.mean([parses(c) for c in corpus])), "env": environment()}
    res = {"config": cfg}
    if a.quick:
        in_docs, std, talk_s = in_docs[:5], std[:5], talk_s[:5]
    for name, path in MODELS.items():
        t0, model, out = time.time(), GPT.load_from(path), {"loss": {}, "add": {}, "syntax": {}}
        docs = {"tinycodes": in_docs, "ood_snippets": SNIPPETS, "ood_stdlib": std}
        for k, ds in docs.items():
            out["loss"][k] = boot(doc_loss(model, tok, [EOT] * len(ds), [f"\n{d}\n{EOT}" for d in ds]))
        out["loss"]["sft_response"] = boot(doc_loss(model, tok, [chat_prompt(d["instruction"]) for d in talk_s],
                                                     [d["response"] + EOT for d in talk_s]))
        set_seed(SEED)
        for sname, probs in addition_sets().items():
            for f, fmt in FORMATS.items():
                g = generate_batch(model, tok, [fmt(x, y) for x, y in probs], 32, 0)
                rows = [{"a": x, "b": y, "resp": t, "finished": fin, "exact": score_exact(x + y, t),
                         "last": reward_last(x + y, t)} for (x, y), (t, fin) in zip(probs, g)]
                out["add"][f"{sname}|{f}"] = {"n": len(rows), "exact": np.mean([q["exact"] for q in rows]),
                                              "last": np.mean([q["last"] for q in rows]), "rows": rows}
        ps = [p for p in all_pairs() for _ in range(2 if a.quick else 10)]
        g = generate_batch(model, tok, [chat_prompt(f"{x}+{y}=") for x, y in ps], 32, 1.0, 256)
        out["add"]["in_1to9|chat|T=1"] = {"n": len(ps), "exact": np.mean([score_exact(x + y, t) for (x, y), (t, _) in zip(ps, g)]),
                                          "last": np.mean([reward_last(x + y, t) for (x, y), (t, _) in zip(ps, g)])}
        jobs = {f"complete|{k}": (v, v) for k, v in prefixes.items()}
        jobs |= {"instruct|in_sft": (list(map(chat_prompt, in_code_inst)), [""] * 30),
                 "instruct|ood": (list(map(chat_prompt, INSTRUCTIONS)), [""] * 30)}
        for k, (pr, head) in jobs.items():
            for tname, T, n in [("greedy", 0, 1), ("sampled", 1.0, 1 if a.quick else 3)]:
                set_seed(SEED)
                P, H = pr * n, list(head) * n
                g = generate_batch(model, tok, P, 16 if a.quick else 128, T, 32)
                rows = [{"prompt": p, "text": h + t, "finished": f, "parse": parses(h + t), "code": is_code(h + t)}
                        for p, h, (t, f) in zip(P, H, g)]
                fin = [q for q in rows if q["finished"]]
                out["syntax"][f"{k}|{tname}"] = {"n": len(rows), "parse": np.mean([q["parse"] for q in rows]),
                    "code": np.mean([q["code"] for q in rows]), "finished": len(fin) / len(rows),
                    "code_if_finished": np.mean([q["code"] for q in fin]) if fin else None, "rows": rows}
        res[name] = out
        print(name, f"{time.time()-t0:.0f}s", flush=True)
    dst = HERE / "results" / ("task1_quick.json" if a.quick else "task1.json")
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
