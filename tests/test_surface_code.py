"""p8: the rotated surface code behind the RL-decoder results."""
import numpy as np
import pytest

from p8_rl_quantum.run import SurfaceCodeEnv, logical_error_rate, rotated_surface_code


@pytest.mark.parametrize("d", [3, 5, 7])
def test_stabilisers_commute_and_have_the_right_count(d):
    Hz, Hx, LZ = rotated_surface_code(d)
    assert Hz.shape == Hx.shape == ((d * d - 1) // 2, d * d)
    assert not ((Hz @ Hx.T) % 2).any(), "X and Z stabilisers must commute"
    assert not ((Hx @ LZ) % 2).any(), "logical Z must commute with every X stabiliser"


@pytest.mark.parametrize("d", [3, 5])
def test_every_error_is_seen_and_logical_x_is_invisible(d):
    Hz, _, LZ = rotated_surface_code(d)
    assert (Hz.sum(axis=0) >= 1).all(), "every single bit flip must change the syndrome"
    LX = np.zeros(d * d, dtype=np.uint8)
    LX[[r * d for r in range(d)]] = 1  # left column
    assert not ((Hz @ LX) % 2).any(), "logical X has an empty syndrome"
    assert (LX @ LZ) % 2 == 1, "logical X and logical Z anticommute"


def test_matching_corrects_every_single_bit_flip_at_distance_3():
    pymatching = pytest.importorskip("pymatching")
    Hz, _, LZ = rotated_surface_code(3)
    matching = pymatching.Matching(Hz)
    for q in range(9):
        err = np.zeros(9, dtype=np.uint8)
        err[q] = 1
        residual = err ^ matching.decode((Hz @ err) % 2).astype(np.uint8)
        assert not ((Hz @ residual) % 2).any()
        assert (LZ @ residual) % 2 == 0, f"single flip on qubit {q} became a logical error"


def test_environment_observation_and_step():
    env = SurfaceCodeEnv(3, 0.2, seed=1)
    obs = env.reset()
    n_syn = env.Hz.shape[0]
    assert obs.shape == (n_syn + 9,)
    assert obs[:n_syn].any(), "reset only returns episodes with a non-empty syndrome"
    assert not obs[n_syn:].any(), "no flips at the start"
    before = env.err.copy()
    obs, _, _ = env.step(0)
    assert obs[n_syn] == 1, "the agent sees its own flip"
    assert int((env.err ^ before).sum()) == 1


def test_no_errors_means_no_logical_failures():
    Hz, _, LZ = rotated_surface_code(3)
    rate = logical_error_rate(lambda s: np.zeros(9, dtype=np.uint8), Hz, LZ, 0.0, 50, np.random.default_rng(0))
    assert rate == 0.0
