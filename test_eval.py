"""評価・学習コードのテスト。 実行: python -m pytest -q"""
import importlib.util, re
import pytest, torch
import torch.nn.functional as F
from common import *
from codebot.utils import generate
import train_sft as S, train_grpo as R


@pytest.fixture(scope="module")
def tok(): return load_tokenizer()


@pytest.fixture(scope="module")
def sft(): return GPT.load_from(MODELS["sft"]).eval()


@pytest.mark.parametrize("resp,exact,last,contains", [
    ("12", 1, 1, 1), (" 12\n", 1, 1, 1), ("13", 0, 0, 0), ("", 0, 0, 0), ("3+9=12", 0, 1, 1),
    ("12 13", 0, 0, 1), ("112", 0, 0, 1), ("-12", 0, 0, 1), ("answer = 12", 0, 1, 1), ("012", 1, 1, 1)])
def test_scores(resp, exact, last, contains):
    assert (score_exact(12, resp), reward_last(12, resp), reward_contains(12, resp)) == (exact, last, contains)


def test_near():
    assert reward_near(12, "12") == 1 and reward_near(12, "11") == pytest.approx(.8)
    assert reward_near(12, "99") == 0 and reward_near(12, "x") == 0


def test_reward_last_matches_official():
    src = (REPO / "ch03/09_grpo.py").read_text(encoding="utf-8")
    ns = {"re": re}
    exec(src[src.index("def calculate_reward"):src.index("# グループ生成")], ns)
    for r in ["12", "x", "", "3 12", "12 3", "-12", "a12b", "1.2"]:
        assert ns["calculate_reward"](12, r) == reward_last(12, r)


@pytest.mark.parametrize("t,p,c", [("Hello", True, False), ("15", True, False), ("well - done", True, False),
    ("", True, False), ("x = 1", True, True), ("print('a')", True, True), ("def f(:", False, False),
    ("I am here.", False, False), ("for i in x:\nprint(i)", False, False)])
def test_syntax(t, p, c): assert (parses(t), is_code(t)) == (p, c)


@pytest.mark.parametrize("seed", range(5))
def test_split(seed):
    train, held = make_split(seed)
    assert not set(train) & set(held) and len(train) + len(held) == 81
    assert all((b, a) in held for a, b in held)
    assert {a + b for a, b in held} <= {a + b for a, b in train}
    assert {a for a, _ in held} <= {a for a, _ in train}
    assert make_split(seed) == (train, held)


def test_generate_batch_matches_official(tok, sft):
    ps = [chat_prompt(q) for q in ["3+4=", "Hello", "create list with 10 zeros", "What's flake8?"]] + ["def add("]
    got = generate_batch(sft, tok, ps, 40, 0, batch_size=5)
    for p, (r, _) in zip(ps, got):
        assert p + r == generate(sft, tok, p, 40, 0)


def test_dynamic_padding_same_loss(tok, sft):
    b = [S.make_sample(tok, d["instruction"], d["response"]) for d in load_sft_data()[:8]]
    assert torch.allclose(S.sft_loss(sft, *S.collate(b)), S.sft_loss(sft, *S.collate(b, 256)), atol=1e-5)


def test_grpo_loss_skip_and_official(tok, sft):
    """全群を使った公式の損失と、0の群を省いた損失の勾配が一致する。"""
    src = (REPO / "ch03/09_grpo.py").read_text(encoding="utf-8")
    ns = {"torch": torch, "F": F}
    exec(src[src.index("def compute_probs"):src.index("# 設定\ndevice")], ns)
    old = GPT.load_from(MODELS["pretrain"]).eval()
    ps = [chat_prompt("3+4=")] * 2 + [chat_prompt("5+6=")] * 2
    rs, adv = ["7", "12", "11", "11"], torch.tensor([.5, -.5, 0., 0.])
    grads = []
    for keep in ([0, 1, 2, 3], [0, 1]):
        ids, mask = R.make_batch(tok, [ps[k] for k in keep], [rs[k] for k in keep])
        sft.zero_grad()
        if len(keep) == 4:
            ns["grpo_loss"](sft, old, ids, mask, adv).backward()
        else:
            with torch.no_grad(): op = R.token_probs(old, ids)
            R.grpo_loss(sft, op, ids, mask, adv[keep], 4).backward()
        grads.append(torch.cat([p.grad.flatten() for p in sft.parameters()]).clone())
    assert grads[0].abs().sum() > 0 and torch.allclose(*grads, atol=1e-5)
