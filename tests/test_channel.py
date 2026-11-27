"""CPU checks on tiny random models (no download needed)."""
import pytest
import torch

from fvc.channel import MESSAGES, make_message, receiver_nll, run_pair
from fvc.model import BITS, FrozenVocabLM, TLinear

TINY = dict(vocab_size=97, hidden_size=640, intermediate_size=64, num_hidden_layers=2, num_attention_heads=1,
            num_key_value_heads=1, head_dim=16, sliding_window=8)


def tiny(arm, seed):
    torch.manual_seed(seed)
    m = FrozenVocabLM(arm, **TINY)
    m.table.copy_(torch.randint(0, 2, m.table.shape).float() * 2 - 1)
    with torch.no_grad():
        m.seal.copy_(torch.randn(m.seal.shape) * 0.1)
    return m.eval()


def test_shapes_and_all_messages():
    X, Y = tiny("B", 0), tiny("C", 1)
    ids = torch.randint(0, 97, (3, 4 + 5 + 6 + 1))
    res = run_pair(X, Y, ids, s=4, L=5, post=6)
    assert set(res) == set(MESSAGES)
    for v in res.values():
        assert v.shape == (3,) and torch.isfinite(v).all()


def test_message_forms():
    X, Y = tiny("B", 0), tiny("B", 1)
    ids = torch.randint(0, 97, (2, 12))
    soft = make_message("soft", X, Y, ids, 3, 4)
    assert torch.allclose(soft.norm(dim=-1), torch.full((2, 4), BITS ** 0.5), atol=1e-3)
    sign = make_message("sign", X, Y, ids, 3, 4)
    assert set(sign.unique().tolist()) <= {-1.0, 1.0}
    am = make_message("argmax", X, Y, ids, 3, 4)
    assert ((am.unsqueeze(2) == Y.table.view(1, 1, *Y.table.shape)).all(-1).any(-1)).all()
    assert torch.equal(make_message("true", X, Y, ids, 3, 4), Y.table[ids[:, 3:7]])


def test_true_span_matches_plain_forward():
    """With the true span, the receiver's NLL equals an ordinary forward pass over the tokens."""
    X, Y = tiny("B", 0), tiny("B", 1)
    ids = torch.randint(0, 97, (2, 3 + 4 + 5 + 1))
    res = run_pair(X, Y, ids, 3, 4, 5, kinds=("true",))["true"]
    h = Y.hidden(ids[:, :-1])[:, -5:]
    lg = Y.logits_from_codes(Y.out_codes(h))
    ref = torch.nn.functional.cross_entropy(lg.reshape(-1, 97), ids[:, -5:].reshape(-1), reduction="none").view(2, 5).mean(1)
    assert torch.allclose(res, ref, atol=1e-5)


def test_bfloat16_run_pair_without_autocast():
    X, Y = tiny("B", 0).to(torch.bfloat16), tiny("C", 1).to(torch.bfloat16)
    ids = torch.randint(0, 97, (3, 4 + 5 + 6 + 1))
    res = run_pair(X, Y, ids, s=4, L=5, post=6)
    assert set(res) == set(MESSAGES)
    for v in res.values():
        assert v.shape == (3,) and torch.isfinite(v).all()


def test_tlinear_bfloat16_matches_float32_scale():
    torch.manual_seed(0)
    t16 = TLinear(64, 32, bias=False).to(torch.bfloat16)
    t16.weight.data.normal_(0, 0.02)
    t32 = TLinear(64, 32, bias=False)
    t32.weight.data.copy_(t16.weight.data.float())
    x = torch.randn(2, 64)
    assert torch.allclose(t16(x), t32(x), atol=1e-4, rtol=1e-4)


def test_custom_hidden_size_buffers():
    m = FrozenVocabLM(
        "B",
        vocab_size=32,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=16,
        sliding_window=8,
    )
    assert m.table_mu.shape == (64,)
    assert m.table_W.shape == (64, BITS)


def test_invalid_span_or_post_raises():
    X, Y = tiny("B", 0), tiny("B", 1)
    ids = torch.randint(0, 97, (2, 16))
    with pytest.raises(ValueError):
        make_message("soft", X, Y, ids, s=0, L=4)
    with pytest.raises(ValueError):
        make_message("true", X, Y, ids, s=1, L=0)
    with pytest.raises(ValueError):
        receiver_nll(Y, ids, s=4, L=5, msg=None, post=0)
