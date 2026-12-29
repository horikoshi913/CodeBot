import json, logging
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
H = Path(__file__).resolve().parent
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # 入っていないフォントの警告を出さない
L = lambda p: json.loads((H / p).read_text(encoding="utf-8"))
plt.rcParams.update({"font.family": ["Meiryo", "Hiragino Sans", "Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#cccccc", "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666",
    "ytick.color": "#666666", "axes.grid": True, "grid.color": "#eeeeee", "axes.axisbelow": True})
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
t1, t2 = L("results/task1.json"), L("results/task2.json")

cats = [("in_1to9|chat", "3+4=\n(学習時と同じ形式)"), ("in_1to9|chat_spaces", "3 + 4 =\n(空白を追加)"),
        ("in_1to9|chat_words", "What is 3+4?\n(英文で質問)"), ("ood_zero|chat", "0を含む\n(範囲外, 19問)"),
        ("ood_teen_plus_1digit|chat", "10台+1桁\n(範囲外, 100問)"), ("ood_2digit|chat", "2桁+2桁\n(範囲外, 100問)")]
fig, ax = plt.subplots(figsize=(10, 4.4))
for j, (m, lab, c) in enumerate([("pretrain", "事前学習", BLUE), ("sft", "SFT", ORANGE), ("grpo", "GRPO", AQUA)]):
    v = [100 * t1[m]["add"][k]["exact"] for k, _ in cats]
    x = [i + (j - 1) * .26 for i in range(len(cats))]
    ax.bar(x, v, .24, color=c, label=lab)
    for a, b in zip(x, v): ax.text(a, b + 1.5, f"{b:.0f}", ha="center", fontsize=9)
ax.set_xticks(range(len(cats)), [l for _, l in cats]); ax.grid(axis="x", visible=False)
ax.set_ylim(0, 100); ax.set_ylabel("正答率 (%) 完全一致・温度0")
ax.set_title("問題の形式と範囲による足し算の正答率", loc="left", fontsize=12)
ax.legend(frameon=False, ncol=3, loc="upper right")
fig.tight_layout(); fig.savefig(H / "results/fig1_addition.png", dpi=150)

fig, axs = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True)
for s, ax in enumerate(axs):
    log = [r for r in L(f"runs/grpo_last_s{s}/log.json")["log"] if "held_acc" in r]
    for key, name, lab, c in [("train_acc", "train", "訓練問題", BLUE), ("held_acc", "held", "評価問題", ORANGE)]:
        y = [100 * t2[f"sft_s{s}"][name]["greedy"]] + [100 * r[key] for r in log]
        ax.plot([0] + [r["iter"] + 1 for r in log], y, color=c, lw=2, label=lab, clip_on=False)
        ax.text(500, y[-1] + (4 if name == "held" else -9), f"{y[-1]:.0f}%", ha="right")
    n = t2[f"sft_s{s}"]["held"]["n"]
    ax.set_title(f"分割{s} (訓練{81-n}問 / 評価{n}問)", loc="left", fontsize=10); ax.set_xlabel("GRPOの反復 (0 = SFT直後)")
    ax.set_ylim(0, 104); ax.set_xlim(0, 505)
axs[0].set_ylabel("正答率 (%)"); axs[0].legend(frameon=False, loc="center right")
fig.suptitle(" GRPO中の正答率の推移", x=.01, ha="left", fontsize=12)
fig.tight_layout(); fig.savefig(H / "results/fig2_grpo.png", dpi=150)
