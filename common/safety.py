"""Make experiments safe to leave running on a laptop.

    from common.safety import safe_run
    guard = safe_run(threads=4, min_free_gb=1.5, budget_min=120)
    ...
    guard.check()          # call between work units; pauses if RAM is low

What `safe_run` does:
  * caps CPU threads (torch, OpenMP, MKL, BLAS) so the machine stays usable,
    and drops this process to below-normal priority;
  * blocks all outbound network connections from this process: every
    experiment uses bundled or simulated data, so nothing should touch the
    network, and if a library tries, it fails loudly instead;
  * `guard.check()` waits while free RAM is below `min_free_gb` (up to
    `max_wait_min`), then stops cleanly with a message; it also stops cleanly
    once the wall-clock budget is used up. Scripts save results after every
    work unit, so a stop loses at most one unit and a rerun resumes.

Environment overrides: QUAISAR_THREADS, QUAISAR_MIN_FREE_GB, QUAISAR_BUDGET_MIN.
"""
from __future__ import annotations

import os
import socket
import sys
import time


class BudgetExceeded(SystemExit):
    pass


def _env_float(name, default):
    v = os.environ.get(name)
    return float(v) if v else default


def limit_threads(threads: int) -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(threads)
    try:
        import torch

        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(max(1, threads // 2))
        except RuntimeError:  # already set once in this process
            pass
    except ImportError:
        pass


def lower_priority() -> None:
    try:
        import psutil

        p = psutil.Process()
        if sys.platform == "win32":
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            p.nice(10)
    except Exception:  # noqa: BLE001 - priority is a nicety, never fatal
        pass


def block_network() -> None:
    """Refuse outbound connections (local IPC via socketpair still works)."""

    def refuse(*_a, **_k):
        raise RuntimeError("QuAIsar safety: network access is disabled for experiments "
                           "(all data is local or simulated).")

    socket.socket.connect = refuse  # type: ignore[assignment]
    socket.socket.connect_ex = refuse  # type: ignore[assignment]
    socket.create_connection = refuse  # type: ignore[assignment]
    socket.getaddrinfo = refuse  # type: ignore[assignment]


class Guard:
    def __init__(self, min_free_gb, budget_min, max_wait_min=15):
        self.min_free_gb = min_free_gb
        self.deadline = time.time() + 60 * budget_min if budget_min else None
        self.max_wait = 60 * max_wait_min

    @staticmethod
    def free_gb():
        try:
            import psutil

            return psutil.virtual_memory().available / 2**30
        except ImportError:
            return float("inf")

    def check(self, label=""):
        if self.deadline and time.time() > self.deadline:
            raise BudgetExceeded(f"[safety] time budget used up{' at ' + label if label else ''}; "
                                 "results so far are saved - rerun the same command to resume.")
        waited = 0
        while self.free_gb() < self.min_free_gb:
            if waited == 0:
                print(f"[safety] only {self.free_gb():.1f} GB RAM free (< {self.min_free_gb}); pausing...",
                      flush=True)
            if waited >= self.max_wait:
                raise BudgetExceeded("[safety] RAM stayed low; stopping cleanly. Close other apps and rerun "
                                     "the same command to resume.")
            time.sleep(10)
            waited += 10
        if waited:
            print("[safety] memory recovered, continuing.", flush=True)


def safe_run(threads=None, min_free_gb=None, budget_min=None) -> Guard:
    cores = os.cpu_count() or 4
    threads = int(_env_float("QUAISAR_THREADS", threads or max(1, cores // 2)))
    min_free_gb = _env_float("QUAISAR_MIN_FREE_GB", min_free_gb if min_free_gb is not None else 1.0)
    budget_min = _env_float("QUAISAR_BUDGET_MIN", budget_min or 0)
    limit_threads(threads)
    lower_priority()
    block_network()
    g = Guard(min_free_gb, budget_min)
    print(f"[safety] {threads}/{cores} threads, below-normal priority, network blocked, "
          f"pause below {min_free_gb} GB free RAM" + (f", budget {budget_min:.0f} min" if budget_min else ""),
          flush=True)
    g.check("start")
    return g
