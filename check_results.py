"""結果を表示し、expected/(元の実験の結果)と比べる。 python check_results.py task1|task2"""
import json, sys
from pathlib import Path

H = Path(__file__).resolve().parent
task = sys.argv[1] if len(sys.argv) > 1 else "task1"
new, ref = (json.loads((H / d / f"{task}.json").read_text(encoding="utf-8")) for d in ("results", "expected"))
if task == "task2":
    bad = 0
    for run in [k for k in ref if k.startswith(("sft_", "grpo_"))]:
        for part in ("train", "held"):
            a, b = new[run][part], ref[run][part]
            same = abs(a["greedy"] - b["greedy"]) < 1e-3
            bad += not same
            print(f"{run:8s} {part:5s} 正答率 {a['greedy']:.3f}  元 {b['greedy']:.3f}  {'一致' if same else '違い'}")
    print("元の実験と同じ正答率です。" if bad == 0 else "元の実験と違う正答率があります。")
    sys.exit(bad > 0)
M = ("pretrain", "sft", "grpo")
diffs = texts = total = 0
for kind, keys in (("loss", ("loss",)), ("add", ("exact", "last")), ("syntax", ("parse", "code", "finished"))):
    print(f"\n[{kind}: {keys[0] if kind != 'syntax' else 'code'}]  " + " / ".join(M))
    for k in ref["sft"][kind]:
        show = "code" if kind == "syntax" else keys[0]
        print(f"  {k:38s}", "  ".join(f"{new[m][kind][k][show]:.3f}" for m in M))
        for m in M:
            a, b = new[m][kind][k], ref[m][kind][k]
            for q in keys:
                if abs(a[q] - b[q]) > 1e-3:
                    diffs += 1
                    print(f"    違い: {m} {q} 今回 {a[q]:.4f} / 元 {b[q]:.4f}")
            f = "resp" if kind == "add" else "text"
            for x, y in zip(a.get("rows", []), b.get("rows", [])):
                total += 1
                texts += x[f] != y[f]
print(f"\n数値の違い: {diffs}件 / 生成文の違い: {total}件中{texts}件")
print("元の実験と同じ結果です。" if diffs == 0 else "元の実験と違う数値があります。")
sys.exit(diffs > 0)
