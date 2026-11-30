"""p5: Hamming-weight leakage model and the intermediate-value hypothesis scoring."""
import numpy as np

from p5_pqc_sidechannel.run import (HW_TABLE, HWS_VALUES, N_HWP, SECRETS, TRACE_LEN, hypothesis_scores,
                                    intermediates, simulate)


def test_hamming_weights_of_negative_coefficients():
    # -1 and -2 are stored as 3328 and 3327 (mod 3329): very different weights from +1 / +2
    assert HW_TABLE[3328] == 3 and HW_TABLE[3327] == 10
    assert HW_TABLE[1] == HW_TABLE[2] == 1, "why the direct attack confuses s=1 and s=2"
    assert list(HWS_VALUES) == [0, 1, 3, 10]


def test_simulated_traces_have_the_documented_shape():
    X, y, c = simulate(64, np.random.default_rng(0), noise=0.5, jitter=4)
    assert X.shape == (64, TRACE_LEN)
    assert y.min() >= 0 and y.max() < len(SECRETS)
    assert c.min() >= 0 and c.max() < 3329


def test_perfect_leakage_ranks_the_true_secret_first():
    """Feed exact intermediate values as one-hot likelihoods: every secret, including the
    s=1 vs s=2 pair the direct attack cannot separate, must come out on top."""
    rng = np.random.default_rng(1)
    n = 20
    for true in range(len(SECRETS)):
        c = rng.integers(0, 3329, size=n)
        hws, hwp = intermediates(np.full(n, true), c)
        ll_s = np.full((n, len(HWS_VALUES)), -50.0)
        ll_s[np.arange(n), hws] = 0.0
        ll_p = np.full((n, N_HWP), -50.0)
        ll_p[np.arange(n), hwp] = 0.0
        scores = hypothesis_scores(ll_s, ll_p, c).sum(axis=0)
        assert scores.argmax() == true, f"s={SECRETS[true]} not recovered"
        assert np.sort(scores)[-1] > np.sort(scores)[-2], "the winner must be unique"
