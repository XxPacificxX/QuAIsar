"""Project 7 follow-ups - stress tests for the gradient-masking paper.

Three experiments, each on the same digits 3-vs-8 task, seeds and attack
budget conventions as masking_study.py (L-inf, inputs in [0, 1], margin loss):

  --exp attacks    Stronger attacks from the robustness-evaluation literature
                   on VQC / SinMLP / MLP:
                     APGD     Auto-PGD, 100 iters x 5 restarts, adaptive step
                              size + momentum (Croce & Hein, ICML 2020).
                              For a single-logit binary model the sign steps of
                              APGD-CE and a margin loss coincide, so one APGD
                              with the margin loss covers both.
                     Square   score-based random search, 1000 queries
                              (Andriushchenko et al., ECCV 2020), adapted to
                              feature vectors: each step resamples the sign of
                              a random subset of features at +-eps.
                   A black-box attack beating white-box PGD is independent
                   evidence that the VQC's gradients are misleading.

  --exp shots      The attacker only has a quantum computer's outputs:
                   expectation values from N measurement shots, gradients
                   from the parameter-shift rule on those noisy values.
                   N in {exact, 10000, 1000, 100}. Success is scored on the
                   exact model. Asks: does shot noise add a quantum-specific
                   layer of gradient masking that SinMLP cannot have?

  --exp noise      Hardware-like noise: local depolarizing channel (prob p) on
                   every qubit after every layer (density-matrix simulation,
                   trained noise-aware). p in {0, 0.01, 0.03, 0.1}.

  --exp encodings  Does the single-step/iterative gap need angle re-uploading?
                     angle-reup   RY(pi x) before each of 3 layers (paper model)
                     angle-once   RY(pi x) once, then 3 layers
                     iqp-reup     IQP embedding (H, RZ(pi x_i), ZZ(pi^2 x_i x_j))
                                  before each layer
                     iqp-once     IQP embedding once

All runs are local simulations of a model trained here: no data download, no
network, nothing aimed at real systems. Results are saved after every
(qubits, seed) cell; rerunning the same command resumes.

    python p7_adversarial_qml/followups.py --exp attacks --smoke
    python p7_adversarial_qml/followups.py --exp attacks --qubits 4 6 8 --seeds 5
    python p7_adversarial_qml/followups.py --exp attacks --report
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.safety import safe_run  # noqa: E402
from common.utils import RESULTS, set_seed, table, write_text_safe  # noqa: E402
from p7_adversarial_qml.masking_study import LAYERS, MLP, SinMLP, load, train  # noqa: E402

OUT = RESULTS / "followups" / "p7"


# ================================================================ models
class FlexVQC(nn.Module):
    """VQC with a choice of encoding and optional depolarizing noise.

    `expval(xs)` takes per-layer inputs xs of shape (batch, LAYERS, n) so the
    parameter-shift rule can shift each gate that encodes x separately.
    With encoding="angle-reup" and noise=0 this is the paper's VQC.
    """

    def __init__(self, n, encoding="angle-reup", noise=0.0, layers=LAYERS):
        super().__init__()
        import pennylane as qml

        self.n, self.layers, self.encoding = n, layers, encoding
        self.angle = np.pi
        reup = encoding.endswith("reup")
        iqp = encoding.startswith("iqp")
        dev = qml.device("default.mixed" if noise else "default.qubit", wires=n)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(xs, w):
            for l in range(layers):
                if l == 0 or reup:
                    f = self.angle * xs[..., l, :]
                    if iqp:
                        qml.IQPEmbedding(f, wires=range(n))
                    else:
                        qml.AngleEmbedding(f, wires=range(n), rotation="Y")
                qml.StronglyEntanglingLayers(w[l:l + 1], wires=range(n))
                if noise:
                    for q in range(n):
                        qml.DepolarizingChannel(noise, wires=q)
            return qml.expval(qml.PauliZ(0))

        self.circuit = circuit
        shape = qml.StronglyEntanglingLayers.shape(n_layers=layers, n_wires=n)
        self.w = nn.Parameter(0.1 * torch.randn(shape))
        self.scale = nn.Parameter(torch.tensor(3.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def expval(self, xs):
        return self.circuit(xs, self.w).to(torch.float32).reshape(-1)

    def forward(self, x):
        xs = x.unsqueeze(-2).expand(*x.shape[:-1], self.layers, x.shape[-1])
        return self.scale * self.expval(xs) + self.bias


# ================================================================ oracles
class Oracle:
    """What the attacker can query. Exact: true margin and autograd gradient."""

    def __init__(self, model):
        self.model = model

    def margin(self, x, y):
        with torch.no_grad():
            return (2 * y.float() - 1) * self.model(x).reshape(-1)

    def descent_sign(self, x, y):
        """Sign of the direction that lowers the margin."""
        x = x.clone().requires_grad_(True)
        m = (2 * y.float() - 1) * self.model(x).reshape(-1)
        (g,) = torch.autograd.grad(m.sum(), x)
        return -g.sign()


class ShotOracle(Oracle):
    """Attacker sees N-shot estimates of <Z>; gradients via parameter shift.

    For RY(a*x) the shift rule is dE/dx = a * [E(x + s) - E(x - s)] / 2 with
    s = (pi/2)/a in x units, applied to every layer's copy of x and summed.
    Each expectation is replaced by 2*Binomial(N, (1+E)/2)/N - 1.
    """

    def __init__(self, model: FlexVQC, shots):
        super().__init__(model)
        self.shots = shots
        self.shift = (np.pi / 2) / model.angle

    def _noisy(self, E):
        if self.shots is None:
            return E
        p = ((1 + E) / 2).clamp(0, 1).double()
        k = torch.distributions.Binomial(total_count=self.shots, probs=p).sample()
        return (2 * k / self.shots - 1).float()

    def _E(self, xs):
        with torch.no_grad():
            return self._noisy(self.model.expval(xs))

    def _rep(self, x):
        return x.unsqueeze(-2).expand(*x.shape[:-1], self.model.layers, x.shape[-1]).contiguous()

    def margin(self, x, y):
        m = self.model
        return (2 * y.float() - 1) * (m.scale.detach() * self._E(self._rep(x)) + m.bias.detach())

    def descent_sign(self, x, y):
        m = self.model
        B, n, L = x.shape[0], m.n, m.layers
        xs = self._rep(x)  # (B, L, n)
        eye = torch.eye(L * n).reshape(L * n, L, n)
        plus = (xs.unsqueeze(0) + self.shift * eye.unsqueeze(1)).reshape(-1, L, n)
        minus = (xs.unsqueeze(0) - self.shift * eye.unsqueeze(1)).reshape(-1, L, n)
        dE = (self._E(plus) - self._E(minus)).reshape(L, n, B) / 2 * m.angle  # (L, n, B)
        g = dE.sum(0).T  # (B, n)
        dm = (2 * y.float() - 1).unsqueeze(1) * m.scale.detach() * g
        return -dm.sign()


# ================================================================ attacks (all use an oracle)
def project(xa, x, eps):
    return torch.clamp(torch.min(torch.max(xa, x - eps), x + eps), 0, 1)


def fgsm(o, x, y, eps):
    return project(x + eps * o.descent_sign(x, y), x, eps)


def fgsm_ls(o, x, y, eps, n_steps=20):
    d = o.descent_sign(x, y)
    best_x, best_m = x.clone(), torch.full((len(y),), float("inf"))
    for t in torch.linspace(1.0 / n_steps, 1.0, n_steps):
        xa = project(x + t * eps * d, x, eps)
        m = o.margin(xa, y)
        b = m < best_m
        best_x[b], best_m[b] = xa[b], m[b]
    return best_x


def pgd(o, x, y, eps, steps=50, restarts=5):
    alpha = 2.5 * eps / steps
    best_x, best_m = x.clone(), o.margin(x, y)
    for r in range(restarts):
        xa = x.clone() if r == 0 else project(x + torch.empty_like(x).uniform_(-eps, eps), x, eps)
        for _ in range(steps):
            xa = project(xa + alpha * o.descent_sign(xa, y), x, eps)
        m = o.margin(xa, y)
        b = m < best_m
        best_x[b], best_m[b] = xa[b], m[b]
    return best_x


def _apgd_checkpoints(iters):
    p = [0.0, 0.22]
    while p[-1] < 1:
        p.append(p[-1] + max(p[-1] - p[-2] - 0.03, 0.06))
    return sorted({int(math.ceil(q * iters)) for q in p if 0 < q < 1})


def apgd(o, x, y, eps, iters=100, restarts=5, rho=0.75, alpha=0.75):
    """Auto-PGD (L-inf) minimising the margin, per-sample adaptive step size."""
    checks = set(_apgd_checkpoints(iters))
    best_x, best_m = x.clone(), o.margin(x, y)
    for r in range(restarts):
        xk = x.clone() if r == 0 else project(x + torch.empty_like(x).uniform_(-eps, eps), x, eps)
        eta = torch.full((len(y), 1), 2 * eps)
        mk = o.margin(xk, y)
        x_best, m_best = xk.clone(), mk.clone()
        x_prev = xk.clone()
        succ = torch.zeros(len(y))
        last_eta, last_best = eta.clone(), m_best.clone()
        last_check = 0
        for k in range(iters):
            z = project(xk + eta * o.descent_sign(xk, y), x, eps)
            a = 1.0 if k == 0 else alpha
            x_new = project(xk + a * (z - xk) + (1 - a) * (xk - x_prev), x, eps)
            m_new = o.margin(x_new, y)
            succ += (m_new < mk).float()
            b = m_new < m_best
            x_best[b], m_best[b] = x_new[b], m_new[b]
            x_prev, xk, mk = xk, x_new, m_new
            if k + 1 in checks:
                window = k + 1 - last_check
                cond1 = succ < rho * window
                cond2 = (eta.squeeze(1) == last_eta.squeeze(1)) & (m_best >= last_best)
                halve = cond1 | cond2
                last_eta, last_best = eta.clone(), m_best.clone()
                eta[halve] /= 2
                xk[halve] = x_best[halve]
                mk[halve] = m_best[halve]
                succ.zero_()
                last_check = k + 1
        b = m_best < best_m
        best_x[b], best_m[b] = x_best[b], m_best[b]
    return best_x


def square(o, x, y, eps, queries=1000, p_init=0.5):
    """Score-based L-inf random search (Square-attack schedule, feature subsets)."""
    n, d = x.shape
    xa = project(x + eps * torch.randint(0, 2, x.shape).float().mul(2).sub(1), x, eps)
    m = o.margin(xa, y)
    for i in range(queries):
        active = m > 0
        if not active.any():
            break
        frac = p_init / 2 ** sum(i >= int(t * queries / 10000) for t in (10, 50, 200, 500, 1000, 2000, 4000, 6000, 8000))
        k = max(1, int(round(frac * d)))
        idx = torch.rand(n, d).argsort(1)[:, :k]
        cand = xa.clone()
        new = (x.gather(1, idx) + eps * torch.randint(0, 2, (n, k)).float().mul(2).sub(1))
        cand.scatter_(1, idx, new)
        cand = project(cand, x, eps)
        mc = o.margin(cand, y)
        b = active & (mc < m)
        xa[b], m[b] = cand[b], mc[b]
    return xa


def spsa(o, x, y, eps, iters=40, samples=32, delta=0.01):
    n, dim = x.shape
    xa, best_x, best_m = x.clone(), x.clone(), o.margin(x, y)
    for _ in range(iters):
        v = torch.randint(0, 2, (samples, n, dim)).float() * 2 - 1
        pts = torch.cat([xa + delta * v, xa - delta * v]).reshape(-1, dim).clamp(0, 1)
        m = o.margin(pts, y.repeat(2 * samples)).reshape(2, samples, n)
        g = ((m[0] - m[1]).unsqueeze(-1) * v).mean(0) / (2 * delta)
        xa = project(xa - (eps / 8) * g.sign(), x, eps)
        cur = o.margin(xa, y)
        b = cur < best_m
        best_x[b], best_m[b] = xa[b], cur[b]
    return best_x


def correct(model, x, y):
    with torch.no_grad():
        return (2 * y.float() - 1) * model(x).reshape(-1) > 0


# ================================================================ experiments
def evaluate(model, oracle, X, y, eps_list, attacks, cfg):
    """Robust accuracy (scored on the exact model) per attack, plus per-point worst case."""
    res = {"clean": float(correct(model, X, y).float().mean()), "attacks": {}, "worst": {}}
    for eps in eps_list:
        ok = correct(model, X, y)
        for name in attacks:
            fn = ATTACKS[name]
            xa = fn(oracle, X, y, eps, cfg)
            c = correct(model, xa, y)
            res["attacks"].setdefault(name, {})[str(eps)] = float(c.float().mean())
            ok &= c
        res["worst"][str(eps)] = float(ok.float().mean())
    return res


ATTACKS = {
    "FGSM": lambda o, x, y, e, c: fgsm(o, x, y, e),
    "FGSM-LS": lambda o, x, y, e, c: fgsm_ls(o, x, y, e),
    "PGD-50x5": lambda o, x, y, e, c: pgd(o, x, y, e, 50, c["restarts"]),
    "APGD-100x5": lambda o, x, y, e, c: apgd(o, x, y, e, c["apgd_iters"], c["restarts"]),
    "Square-1k": lambda o, x, y, e, c: square(o, x, y, e, c["square_queries"]),
    "SPSA": lambda o, x, y, e, c: spsa(o, x, y, e, c["spsa_iters"]),
}

EXPS = {
    "attacks": {"settings": ["VQC", "SinMLP", "MLP"],
                "attacks": ["FGSM", "PGD-50x5", "APGD-100x5", "Square-1k"]},
    "shots": {"settings": ["exact", "N=10000", "N=1000", "N=100"],
              "attacks": ["FGSM", "PGD-50x5", "Square-1k"]},
    "noise": {"settings": ["p=0", "p=0.01", "p=0.03", "p=0.1"],
              "attacks": ["FGSM", "FGSM-LS", "PGD-50x5", "APGD-100x5", "Square-1k"]},
    "encodings": {"settings": ["angle-reup", "angle-once", "iqp-reup", "iqp-once"],
                  "attacks": ["FGSM", "FGSM-LS", "PGD-50x5", "APGD-100x5", "Square-1k"]},
}


def run_cell(exp, n, seed, eps_list, cfg, guard):
    set_seed(seed)
    Xtr, Xte, ytr, yte = load(n, seed)
    if cfg["test_limit"]:
        Xte, yte = Xte[: cfg["test_limit"]], yte[: cfg["test_limit"]]
    spec = EXPS[exp]
    out = {}
    if exp == "attacks":
        models = {"VQC": train(FlexVQC(n), Xtr, ytr, cfg["vqc_epochs"], 5e-2),
                  "SinMLP": train(SinMLP(n), Xtr, ytr, cfg["mlp_epochs"], 1e-2),
                  "MLP": train(MLP(n), Xtr, ytr, cfg["mlp_epochs"], 1e-2)}
        for name, m in models.items():
            guard.check(f"{exp} q{n} s{seed} {name}")
            out[name] = evaluate(m, Oracle(m), Xte, yte, eps_list, spec["attacks"], cfg)
    elif exp == "shots":
        m = train(FlexVQC(n), Xtr, ytr, cfg["vqc_epochs"], 5e-2)
        # sanity: exact parameter shift must match autograd
        d_ps = ShotOracle(m, None).descent_sign(Xte[:8], yte[:8])
        d_ag = Oracle(m).descent_sign(Xte[:8], yte[:8])
        assert (d_ps == d_ag).float().mean() > 0.95, "parameter-shift gradient disagrees with autograd"
        for s in spec["settings"]:
            guard.check(f"{exp} q{n} s{seed} {s}")
            shots = None if s == "exact" else int(s.split("=")[1])
            out[s] = evaluate(m, ShotOracle(m, shots), Xte, yte, eps_list, spec["attacks"], cfg)
    elif exp == "noise":
        for s in spec["settings"]:
            guard.check(f"{exp} q{n} s{seed} {s}")
            set_seed(seed)
            m = train(FlexVQC(n, noise=float(s.split("=")[1])), Xtr, ytr, cfg["vqc_epochs"], 5e-2)
            out[s] = evaluate(m, Oracle(m), Xte, yte, eps_list, spec["attacks"], cfg)
    elif exp == "encodings":
        for s in spec["settings"]:
            guard.check(f"{exp} q{n} s{seed} {s}")
            set_seed(seed)
            m = train(FlexVQC(n, encoding=s), Xtr, ytr, cfg["vqc_epochs"], 5e-2)
            out[s] = evaluate(m, Oracle(m), Xte, yte, eps_list, spec["attacks"], cfg)
    return out


# ================================================================ reporting
def summarise(exp, cells, eps_list):
    spec = EXPS[exp]
    qubits = sorted({int(k.split("_")[0]) for k in cells})
    ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
    rows, checks = [], []
    for n in qubits:
        cs = [c for k, c in cells.items() if int(k.split("_")[0]) == n]
        for s in spec["settings"]:
            for eps in eps_list:
                e = str(eps)
                row = {"qubits": n, "setting": s, "eps": eps, "clean": ms([c[s]["clean"] for c in cs])}
                for a in spec["attacks"]:
                    row[a] = ms([c[s]["attacks"][a][e] for c in cs])
                row["worst"] = ms([c[s]["worst"][e] for c in cs])
                rows.append(row)
                get = lambda a: np.array([c[s]["attacks"][a][e] for c in cs])
                fg, pg, sq = get("FGSM"), get("PGD-50x5"), get("Square-1k")
                wb = np.minimum(pg, get("APGD-100x5")) if "APGD-100x5" in spec["attacks"] else pg
                wc = np.array([c[s]["worst"][e] for c in cs])
                checks.append({"qubits": n, "setting": s, "eps": eps,
                               "FGSM - best white-box": f"{np.mean(fg - wb):+.3f}",
                               "Square - PGD": f"{np.mean(sq - pg):+.3f}",
                               "Square beats PGD": f"{np.mean(sq < pg - 1e-9):.0%} of seeds",
                               "worst-case - PGD": f"{np.mean(wc - pg):+.3f}",
                               "seeds": len(cs)})
    return rows, checks


def plot(exp, cells, eps_list, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spec = EXPS[exp]
    qubits = sorted({int(k.split("_")[0]) for k in cells})
    S = spec["settings"]
    fig, axes = plt.subplots(len(S), len(qubits), figsize=(max(3.8 * len(qubits), 7.0), 2.6 * len(S)),
                             sharey=True, squeeze=False)
    colors = {"FGSM": "#ef4444", "FGSM-LS": "#f59e0b", "PGD-50x5": "#111827", "APGD-100x5": "#2563eb",
              "Square-1k": "#8b5cf6", "SPSA": "#06b6d4"}
    xs = [0] + list(eps_list)
    for j, n in enumerate(qubits):
        cs = [c for k, c in cells.items() if int(k.split("_")[0]) == n]
        for i, s in enumerate(S):
            ax = axes[i][j]
            clean = np.mean([c[s]["clean"] for c in cs])
            for a in spec["attacks"]:
                v = np.array([[c[s]["attacks"][a][str(e)] for e in eps_list] for c in cs])
                ax.errorbar(xs, [clean, *v.mean(0)], yerr=[0, *v.std(0)], color=colors[a], marker="o",
                            ms=3, lw=1.3, capsize=2, label=a)
            ax.set_title(f"{s}, {n} qubits/features", fontsize=9)
            ax.grid(alpha=0.3); ax.set_ylim(-0.02, 1.02)
            if j == 0: ax.set_ylabel("robust accuracy")
            if i == len(S) - 1: ax.set_xlabel("epsilon (L-inf)")
    axes[0][0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"p7 follow-up: {exp} (mean ± std over seeds)", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def report(exp, out_dir):
    cells, eps = {}, None
    for f in sorted(out_dir.glob(f"raw_{exp}_*.json")):
        d = json.loads(f.read_text())
        eps = d["eps"]
        cells.update(d["cells"])
    if not cells:
        sys.exit(f"no raw_{exp}_*.json in {out_dir}")
    rows, checks = summarise(exp, cells, eps)
    print(f"{exp}: {len(cells)} (qubits, seed) cells\n")
    print(table(rows, list(rows[0])))
    print("\nChecks (accuracy differences; negative 'Square - PGD' = black-box beats white-box):")
    print(table(checks, list(checks[0])))
    write_text_safe(out_dir / f"summary_{exp}.json", json.dumps({"rows": rows, "checks": checks, "eps": eps}, indent=1))
    plot(exp, cells, eps, out_dir / f"{exp}.png")
    print(f"\nSaved summary_{exp}.json and {exp}.png to {out_dir}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", choices=list(EXPS), required=True)
    ap.add_argument("--qubits", type=int, nargs="+", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--eps", type=float, nargs="+", default=None)
    ap.add_argument("--vqc-epochs", type=int, default=20)
    ap.add_argument("--mlp-epochs", type=int, default=60)
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--apgd-iters", type=int, default=100)
    ap.add_argument("--square-queries", type=int, default=1000)
    ap.add_argument("--spsa-iters", type=int, default=40)
    ap.add_argument("--test-limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (default: half the cores)")
    ap.add_argument("--budget-min", type=float, default=0, help="stop cleanly after this many minutes")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true", help="aggregate saved cells and plot")
    a = ap.parse_args()
    out_dir = OUT / ("smoke" if a.smoke else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.report:
        return report(a.exp, out_dir)

    defaults = {"attacks": ([4, 6, 8], [0.05, 0.1, 0.2, 0.3]),
                "shots": ([4, 6, 8], [0.1, 0.3]),
                "noise": ([4, 6], [0.1, 0.3]),  # density matrices: 8 qubits is heavy on a laptop
                "encodings": ([4, 6, 8], [0.1, 0.2, 0.3])}
    a.qubits = a.qubits or defaults[a.exp][0]
    a.eps = a.eps or defaults[a.exp][1]
    if a.smoke:
        a.qubits, a.seeds, a.eps = [4], 1, [0.3]
        a.vqc_epochs, a.mlp_epochs, a.restarts, a.apgd_iters = 3, 10, 1, 20
        a.square_queries, a.spsa_iters, a.test_limit = 100, 5, 24
    guard = safe_run(threads=a.threads or None, budget_min=a.budget_min)
    cfg = {k: getattr(a, k) for k in ("vqc_epochs", "mlp_epochs", "restarts", "apgd_iters",
                                       "square_queries", "spsa_iters", "test_limit")}

    raw = out_dir / f"raw_{a.exp}_q{'-'.join(map(str, a.qubits))}.json"
    cells = json.loads(raw.read_text())["cells"] if raw.exists() else {}
    for n in a.qubits:
        for seed in range(a.seeds):
            key = f"{n}_{seed}"
            if key in cells:
                print(f"{a.exp} qubits={n} seed={seed}: done earlier, skipping")
                continue
            guard.check(key)
            t0 = time.perf_counter()
            cells[key] = run_cell(a.exp, n, seed, a.eps, cfg, guard)
            first = EXPS[a.exp]["settings"][0]
            e = str(a.eps[-1])
            r = cells[key][first]["attacks"]
            print(f"{a.exp} qubits={n} seed={seed} [{first}] eps={e}: "
                  + "  ".join(f"{k}={v[e]:.3f}" for k, v in r.items())
                  + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)
            write_text_safe(raw, json.dumps({"args": vars(a), "eps": a.eps, "cells": cells}, indent=1))
    report(a.exp, out_dir)


if __name__ == "__main__":
    main()
