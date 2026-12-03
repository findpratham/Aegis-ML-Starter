import pytest

torch = pytest.importorskip("torch", reason="PyTorch is an optional ML dependency")
from ml.models import build_model


@pytest.mark.parametrize("model_name", ["mlp", "1d_cnn"])
def test_ml_network_forward_pass(model_name):
    model = build_model(model_name, 6, 5, 32)
    result = model(torch.randn(3, 32, 6))
    assert result.shape == (3, 5)
    assert torch.isfinite(result).all()
