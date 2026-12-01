"""Statistical summaries for independent binary outcomes."""
from math import sqrt
from statistics import NormalDist


def binomial_summary(events: int, trials: int) -> dict:
    """Return the event rate and two-sided, nominal 95% Wilson interval."""
    if trials < 1 or not 0 <= events <= trials:
        raise ValueError("binomial counts require 0 <= events <= trials and trials >= 1")
    z = NormalDist().inv_cdf(0.975)
    rate = events / trials
    denominator = 1 + z**2 / trials
    center = (rate + z**2 / (2 * trials)) / denominator
    half_width = z * sqrt(rate * (1 - rate) / trials + z**2 / (4 * trials**2)) / denominator
    return {
        "events": events, "trials": trials, "rate": rate,
        "wilson_95": [0.0 if events == 0 else center - half_width,
                      1.0 if events == trials else center + half_width],
    }
