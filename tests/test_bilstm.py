import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bilstm import BiLSTMClassifier, encode  # noqa: E402


def test_extra_padding_does_not_change_prediction():
    torch.manual_seed(0)
    m = BiLSTMClassifier(vocab_size=50, n_classes=14)
    m.eval()
    a = m(torch.tensor([[5, 6, 7, 0, 0]]))
    b = m(torch.tensor([[5, 6, 7, 0, 0, 0, 0, 0, 0]]))
    assert torch.allclose(a, b, atol=1e-5)  # fails without pack_padded_sequence


def test_encode_pads_and_truncates():
    X = encode([["a", "b"], ["c"] * 200], {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3, "c": 4})
    assert X.shape[1] == 90 and X[0, :3].tolist() == [2, 3, 0] and (X[1] == 4).all()
