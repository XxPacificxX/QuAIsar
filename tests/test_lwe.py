"""p6: toy LWE sampling, secret verification and the brute-force baseline."""
import numpy as np

from p6_lwe_ml_attack.run import brute_force, lwe_samples, verify

Q, SIGMA = 97, 1.0


def make(n=8, h=2, m=400, seed=0):
    rng = np.random.default_rng(seed)
    s = np.zeros(n, dtype=np.int64)
    s[rng.choice(n, h, replace=False)] = 1
    A, b = lwe_samples(m, s, Q, SIGMA, rng)
    return A, b, s


def test_samples_satisfy_the_lwe_equation():
    A, b, s = make()
    residual = (b - A @ s) % Q
    residual = np.where(residual > Q // 2, residual - Q, residual)
    assert np.abs(residual).max() <= 6 * SIGMA, "b = <a, s> + small error (mod q)"


def test_verify_accepts_the_true_secret_and_rejects_others():
    A, b, s = make()
    assert verify(A, b, s, Q, SIGMA)
    wrong = s.copy()
    on, off = np.flatnonzero(s)[0], np.flatnonzero(s == 0)[0]
    wrong[on], wrong[off] = 0, 1  # same weight, one position moved
    assert not verify(A, b, wrong, Q, SIGMA)


def test_brute_force_finds_the_secret():
    A, b, s = make(n=8, h=2)
    found = brute_force(A, b, 8, 2, Q, SIGMA)
    assert found is not None and np.array_equal(found, s)
