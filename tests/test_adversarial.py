"""p7: the models and attacks behind the paper."""
import pytest
import torch

from p7_adversarial_qml.masking_study import MLP, VQC, SinMLP, fgsm, margin, pgd


@pytest.mark.parametrize("scale", [0.5, 1.0, 1.5])
def test_sinmlp_is_periodic_with_the_encoding_period(scale):
    # sin/cos(k*s*pi*x) for integer k all repeat when x moves by 2/s
    torch.manual_seed(0)
    model = SinMLP(3, scale=scale).eval()
    x = torch.rand(6, 3)
    with torch.no_grad():
        assert torch.allclose(model(x), model(x + 2.0 / scale), atol=1e-4)


def test_vqc_output_is_periodic_in_its_input():
    """The paper's central structural fact: RY(s*pi*x) re-uploading makes the VQC a trigonometric
    polynomial of x, so its output repeats when x moves by 2/s."""
    torch.manual_seed(0)
    model = VQC(2, scale=1.0).eval()
    x = torch.rand(4, 2)
    with torch.no_grad():
        assert torch.allclose(model(x), model(x + 2.0), atol=1e-4)


def test_attacks_stay_inside_the_threat_ball_and_valid_inputs():
    torch.manual_seed(0)
    model = MLP(4).eval()
    x, y = torch.rand(32, 4), torch.randint(0, 2, (32,))
    for xa in (fgsm(model, x, y, 0.1), pgd(model, x, y, 0.1, steps=10, restarts=2)):
        assert (xa - x).abs().max() <= 0.1 + 1e-6
        assert xa.min() >= 0 and xa.max() <= 1


def test_pgd_never_increases_the_margin():
    # PGD keeps the best point found, starting from the clean input
    torch.manual_seed(1)
    model = MLP(4).eval()
    x, y = torch.rand(32, 4), torch.randint(0, 2, (32,))
    xa = pgd(model, x, y, 0.2, steps=10, restarts=2)  # needs gradients, so outside no_grad
    with torch.no_grad():
        assert (margin(model, xa, y) <= margin(model, x, y) + 1e-6).all()
