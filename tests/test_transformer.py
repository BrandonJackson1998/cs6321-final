import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from transformer import TransformerClassifier  # noqa: E402

torch.manual_seed(0)


def _model():
    m = TransformerClassifier(vocab_size=50, n_classes=14, n_layers=2)
    m.eval()
    return m


def test_output_and_attention_shapes():
    logits, attn = _model()(torch.tensor([[5, 6, 7, 0, 0], [8, 9, 10, 11, 12]]), return_attention=True)
    assert logits.shape == (2, 14)
    assert len(attn) == 2 and attn[0].shape == (2, 4, 6, 6)  # [B, heads, T+CLS, T+CLS]


def test_padding_gets_zero_attention_and_rows_sum_to_one():
    _, attn = _model()(torch.tensor([[5, 6, 7, 0, 0]]), return_attention=True)
    w = attn[0][0]
    assert w[..., 4:].abs().max().item() == 0.0  # last two positions are padding
    assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)))


def test_extra_padding_does_not_change_prediction():
    m = _model()
    a = m(torch.tensor([[5, 6, 7, 0, 0]]))
    b = m(torch.tensor([[5, 6, 7, 0, 0, 0, 0]]))
    assert torch.allclose(a, b, atol=1e-5)
