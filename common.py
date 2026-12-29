"""評価・学習で共有する関数。公式リポジトリは変更せず import だけする。"""
import ast, hashlib, json, platform, random, re, subprocess, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE / "deep-learning-from-scratch-6"  # setup_data.py が取得する
sys.path.insert(0, str(REPO))
from codebot.model import GPT  # noqa: E402
from codebot.tokenizer import BPETokenizer  # noqa: E402

CB = REPO / "codebot"
MODELS = {k: CB / f"model_{k}.pt" for k in ("pretrain", "sft", "grpo")}
EOT = "<|endoftext|>"


class CachedTokenizer(BPETokenizer):
    """encode の結果を使い回すだけ(同じ文字列を何度も符号化するため)。"""
    def encode(self, text):
        cache = self.__dict__.setdefault("_cache", {})
        if text not in cache:
            cache[text] = super().encode(text)
        return list(cache[text])


def load_tokenizer():
    return CachedTokenizer(BPETokenizer.load_from(CB / "merge_rules.pkl").merge_rules)


def load_sft_data():
    return json.loads((CB / "tiny_codes_sft.json").read_text(encoding="utf-8"))


def load_corpus():
    text = (CB / "tiny_codes.txt").read_text(encoding="utf-8")
    return [s.strip("\n") for s in text.split(EOT) if s.strip()]


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def chat_prompt(q):
    return f"### Instruction:\n{q}\n\n### Response:\n"


def environment():
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in sorted(HERE.glob("*.py"))}
    return {"repo_commit": commit, "code_sha256": code, "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__, "os": platform.platform(),
            "cpu": platform.processor(), "threads": torch.get_num_threads()}


# ---------- 生成 ----------
@torch.no_grad()
def generate_batch(model, tok, prompts, max_new_tokens, temperature, batch_size=64):
    """公式 generate のバッチ版。応答部分だけを (text, finished) で返す。
    右パディングし、各行の最終位置のロジットを使う(因果マスクなので右側のPADは影響しない)。
    公式と違い、文脈長に達したら窓をずらさず打ち切る。"""
    was_training = model.training
    model.eval()
    enc = [tok.encode(p) for p in prompts]
    results = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(enc[i]))
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        seqs = {i: list(enc[i]) for i in idx}
        active = list(idx)
        for _ in range(max_new_tokens):
            for i in [i for i in active if len(seqs[i]) >= model.max_context_len]:
                results[i] = (tok.decode(seqs[i][len(enc[i]):]), False)
                active.remove(i)
            if not active:
                break
            uniq = {}  # 同一の系列は順伝播を1回だけにする(評価モードなので結果は同じ)
            row = [uniq.setdefault(tuple(seqs[i]), len(uniq)) for i in active]
            n = max(map(len, uniq))
            x = torch.tensor([list(q) + [0] * (n - len(q)) for q in uniq])
            last = torch.tensor([len(q) - 1 for q in uniq])
            logits = model(x)[torch.arange(len(uniq)), last][row]
            if temperature == 0:
                nxt = logits.argmax(-1)
            else:
                nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1).squeeze(1)
            still = []
            for i, t in zip(active, nxt.tolist()):
                if t == tok.end_token_id:
                    results[i] = (tok.decode(seqs[i][len(enc[i]):]), True)
                else:
                    seqs[i].append(t)
                    still.append(i)
            active = still
        for i in active:
            results[i] = (tok.decode(seqs[i][len(enc[i]):]), False)
    model.train(was_training)
    return results


# ---------- 足し算の採点 ----------
def score_exact(gt, response):
    """共通の採点: 応答全体が正解の整数だけであるとき正解。"""
    return float(re.fullmatch(r"\d+", response.strip(), re.ASCII) is not None and int(response) == gt)


def reward_last(gt, response):
    """公式 ch03/09_grpo.py と同じ: 最後に現れた数値が正解なら1。"""
    m = re.findall(r"-?\d+", response, re.ASCII)
    return float(bool(m) and int(m[-1]) == gt)


def reward_contains(gt, response):
    """緩い報酬: 正解の数字列がどこかに含まれれば1。"""
    return float(str(gt) in response)


def reward_near(gt, response):
    """部分点: 最後の数値の誤差 d に対し max(0, 1 - d/5)。"""
    m = re.findall(r"-?\d+", response, re.ASCII)
    return max(0.0, 1 - abs(int(m[-1]) - gt) / 5) if m else 0.0


REWARDS = {"last": reward_last, "contains": reward_contains, "near": reward_near}


# ---------- 構文の採点 ----------
def parses(code):
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


CODE_NODES = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Call, ast.FunctionDef, ast.ClassDef, ast.For,
              ast.While, ast.If, ast.Import, ast.ImportFrom, ast.With, ast.Try, ast.Return, ast.Delete, ast.Assert)


def is_code(text):
    """構文が正しく、かつコードらしい要素を持つ。'Hello' や '15' は構文上は正しいが数えない。"""
    return parses(text) and any(isinstance(n, CODE_NODES) for n in ast.walk(ast.parse(text)))


# ---------- 分割 ----------
def all_pairs():
    return [(a, b) for a in range(1, 10) for b in range(1, 10)]


def make_split(seed, n_pairs=10):
    """評価用に、順序を無視した組を n_pairs 個選び a+b と b+a を一緒に除く。
    和ごとに最大1組、かつ各和に訓練用の組が必ず残るようにする。"""
    rng = random.Random(seed)
    by_sum = {}
    for a, b in all_pairs():
        if a <= b:
            by_sum.setdefault(a + b, []).append((a, b))
    sums = sorted(s for s, p in by_sum.items() if len(p) >= 2)
    held = set()
    for s in rng.sample(sums, n_pairs):
        a, b = rng.choice(by_sum[s])
        held |= {(a, b), (b, a)}
    return [p for p in all_pairs() if p not in held], sorted(held)
