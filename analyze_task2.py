"""評価問題の誤答が「片方の数が1違う訓練問題」の答えと一致する割合を調べる。"""
import json
from common import *
res = json.loads((HERE / "results/task2.json").read_text(encoding="utf-8")); out = {}
for st in ("sft", "grpo"):
    for s in (0, 1, 2):
        tr = set(make_split(s)[0]); hit = pm1 = n = chance = 0
        answers = [a + b for a, b in tr]
        for r in res[f"{st}_s{s}"]["held"]["rows"]:
            a, b = r["a"], r["b"]; n += 1
            nb = {x + y for x, y in ((a+1, b), (a-1, b), (a, b+1), (a, b-1)) if (x, y) in tr}
            v = int(r["resp"]) if re.fullmatch(r"\d+", r["resp"]) else None
            hit += v in nb; pm1 += v in (a + b - 1, a + b + 1)
            chance += sum(x in nb for x in answers) / len(answers)
        out[f"{st}_s{s}"] = {"n": n, "neighbor_answer": hit, "off_by_one": pm1, "neighbor_if_random_train_answer": round(chance, 2)}
        print(st, s, out[f"{st}_s{s}"])
(HERE / "results/task2_errors.json").write_text(json.dumps(out, indent=1))
