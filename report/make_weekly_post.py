"""LinkedIn assets for the hardware-realistic-attacker result.

Reads results/followups/p7/raw_shots_q4-6-8.json (p7_adversarial_qml/followups.py --exp shots)
and results/p7_masking_study/raw_q*.json (the recap numbers).

    python report/make_weekly_post.py
        report/linkedin-shot-noise.png             one 4:5 image
        report/QuAIsar-shot-noise-update.pdf       6-slide document post
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_carousel import (CYAN, DPI, GOLD, GREY, H, INK, MUTED, NAVY, PINK, RES, ROOT, VIOLET, W, body,  # noqa: E402
                           chart_axes, draw_mark, matplotlib, plt, repo_url, slide, title)
from make_deep_dive import bullets  # noqa: E402

PNG = HERE / "linkedin-shot-noise.png"
PDF = HERE / "QuAIsar-shot-noise-update.pdf"


# ---------------------------------------------------------------- data
class Shots:
    def __init__(self):
        d = json.loads((RES / "followups" / "p7" / "raw_shots_q4-6-8.json").read_text())
        self.cells = d["cells"]
        first = next(iter(self.cells.values()))
        self.settings = [s for s in ("exact", "N=10000", "N=1000", "N=100") if s in first]
        self.eps = str(d["args"]["eps"][-1])
        self.fewest = self.settings[-1]
        self.n_fewest = int(self.fewest.split("=")[1])
        self.qubits = sorted({int(k.split("_")[0]) for k in self.cells})
        self.runs = len(self.cells)

    def vals(self, setting, attack):
        return np.array([c[setting]["attacks"][attack][self.eps] for c in self.cells.values()])

    def worst_pgd(self):
        return max(self.vals(s, "PGD-50x5").max() for s in self.settings)


def recap_numbers():
    """VQC and MLP accuracy under FGSM and PGD-50x5 at the largest budget, pooled over all runs."""
    files = sorted((RES / "p7_masking_study").glob("raw_q*.json"))
    cells = [c for f in files for c in json.loads(f.read_text())["cells"].values()]
    e = str(json.loads(files[0].read_text())["args"]["eps"][-1])
    get = lambda m, a: float(np.mean([c[m]["attacks"][a][e] for c in cells]))
    return {"eps": e, "vqc_f": get("VQC", "FGSM"), "vqc_p": get("VQC", "PGD-50x5"),
            "mlp_f": get("MLP", "FGSM"), "mlp_p": get("MLP", "PGD-50x5")}


# ---------------------------------------------------------------- pieces
def gradient_bar(fig):
    bar = fig.add_axes([0, 0.985, 1, 0.015]); bar.axis("off")
    bar.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto",
               cmap=matplotlib.colors.LinearSegmentedColormap.from_list("g", [CYAN, VIOLET, PINK]))


def footer(fig, right):
    mark = fig.add_axes([0.075, 0.025, 0.045, 0.036]); draw_mark(mark)
    fig.text(0.13, 0.037, "QuAIsar", fontsize=10, color=INK, fontweight="bold", va="center")
    fig.text(0.13, 0.019, "Created with Claude Code", fontsize=7.5, color=MUTED, va="center", style="italic")
    fig.text(0.92, 0.037, right, fontsize=9.5, color=MUTED, ha="right", va="center")


def shot_chart(fig, S, rect):
    ax = chart_axes(fig, rect)
    x = np.arange(len(S.settings))
    for attack, color, label in (("FGSM", PINK, "Weak attack (FGSM)"),
                                 ("Square-1k", GOLD, "Black-box attack (Square)"),
                                 ("PGD-50x5", CYAN, "Strong attack (PGD)")):
        ax.errorbar(x, [S.vals(s, attack).mean() for s in S.settings],
                    yerr=[S.vals(s, attack).std() for s in S.settings],
                    color=color, marker="o", lw=2.6, capsize=3, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(["exact" if s == "exact" else f"{int(s.split('=')[1]):,}" for s in S.settings], fontsize=10.5)
    ax.set_xlabel("measurements the attacker gets per output")
    ax.set_ylabel(f"quantum classifier accuracy\nunder attack (ε={S.eps})")
    ax.set_ylim(-0.03, 0.75)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    leg = ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    for t in leg.get_texts():
        t.set_color(INK)
    return ax


# ---------------------------------------------------------------- single image
def build_png(S):
    fig = plt.figure(figsize=(W, H))
    fig.patch.set_facecolor(NAVY)
    gradient_bar(fig)
    fig.text(0.08, 0.925, "QUAISAR · NEW RESULT", fontsize=11, color=CYAN, fontweight="bold")
    title(fig, "A realistic quantum attacker still wins")
    shot_chart(fig, S, [0.14, 0.40, 0.78, 0.31])
    y = body(fig, f"Real quantum hardware only gives noisy averages over repeated measurements. Even with just "
                  f"{S.n_fewest} measurements per output, the strong attack still takes the quantum classifier to at "
                  f"most {S.worst_pgd():.0%} accuracy in all {S.runs} runs.", 0.335, size=13.5, width=50, gap=0.029)
    body(fig, "Measurement noise does not make the model robust. It only weakens attacks that rely on precise "
              "output scores.", y - 0.01, size=12.5, color=MUTED, width=56, gap=0.026)
    footer(fig, f"{min(S.qubits)}–{max(S.qubits)} qubits · {S.runs} runs")
    fig.savefig(PNG, dpi=DPI, facecolor=NAVY)
    plt.close(fig)


# ---------------------------------------------------------------- document post
def build_pdf(S, R):
    N, pages = 6, []
    url = repo_url()

    # 1 cover
    fig = slide(1, N)
    draw_mark(fig.add_axes([0.32, 0.58, 0.36, 0.288]))
    for i, line in enumerate(("Can hardware noise", "protect quantum AI", "from attacks?")):
        fig.text(0.5, 0.50 - i * 0.058, line, fontsize=30, fontweight="bold", ha="center", va="top")
    fig.text(0.5, 0.29, "QuAIsar · new result", fontsize=14, ha="center", color=CYAN, fontweight="bold")
    fig.text(0.5, 0.22, "Swipe  →", fontsize=14, ha="center", color=MUTED)
    pages.append(fig)

    # 2 recap
    fig = slide(2, N, "Where we left off")
    title(fig, "Quantum classifiers only look robust")
    ax = chart_axes(fig, [0.12, 0.40, 0.80, 0.30])
    w = 0.34
    for k, (vals, color, label) in enumerate((((R["vqc_f"], R["vqc_p"]), VIOLET, "Quantum (VQC)"),
                                              ((R["mlp_f"], R["mlp_p"]), GREY, "Classical network"))):
        xs = np.arange(2) + (k - 0.5) * w
        ax.bar(xs, vals, w, color=color, label=label)
        for xv, v in zip(xs, vals):
            ax.text(xv, v + 0.015, f"{v:.0%}", ha="center", fontsize=11, fontweight="bold", color=INK)
    ax.set_xticks(range(2)); ax.set_xticklabels(["Weak attack (FGSM)", "Strong attack (PGD)"], fontsize=11)
    ax.set_ylim(0, 0.7); ax.set_ylabel(f"accuracy under attack (ε={R['eps']})")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    leg = ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    for t in leg.get_texts(): t.set_color(INK)
    body(fig, "A weak attack makes the quantum model look far more robust than a classical one. A strong attack "
              "takes it to zero. The cause: angle encoding makes the model wave-like, so one big attack step "
              "overshoots.", 0.33, size=13, width=52, gap=0.028)
    pages.append(fig)

    # 3 the objection and the setup
    fig = slide(3, N, "The fair objection")
    y = title(fig, "Real hardware is noisy. Does that help?")
    y = body(fig, "Those results used exact simulation. A real quantum computer never reports an exact output, only "
                  "an average over repeated measurements (\"shots\"). Noisy outputs might hide the model's weak spots.",
             y - 0.03, size=13.5, width=50, gap=0.029)
    fig.text(0.08, y - 0.02, "THE TEST", fontsize=11, color=CYAN, fontweight="bold", va="top")
    bullets(fig, [
        f"Give the attacker only what hardware provides: "
        + ", ".join(f"{int(s.split('=')[1]):,}" for s in S.settings if s != "exact")
        + " measurements per output.",
        "Estimate gradients the way quantum hardware must: the parameter-shift rule, on the noisy averages.",
        f"Same trained models, {S.runs} runs across {', '.join(map(str, S.qubits))} qubits. Success is judged "
        "on the true model.",
    ], y - 0.06, size=13, width=50)
    pages.append(fig)

    # 4 result
    fig = slide(4, N, "The result")
    title(fig, "The strong attack still wins")
    shot_chart(fig, S, [0.14, 0.40, 0.78, 0.31])
    body(fig, f"With only {S.n_fewest} measurements per output, the strong attack (blue) still takes the quantum "
              f"classifier to at most {S.worst_pgd():.0%} accuracy in every run.", 0.335, size=13.5, width=50,
         gap=0.029)
    pages.append(fig)

    # 5 what it means
    sq_exact, sq_few = S.vals("exact", "Square-1k").mean(), S.vals(S.fewest, "Square-1k").mean()
    fg_exact, fg_few = S.vals("exact", "FGSM").mean(), S.vals(S.fewest, "FGSM").mean()
    fig = slide(5, N, "What it means")
    y = title(fig, "Noise hides the problem from weak attacks")
    y -= 0.03
    for head, text, color in (
            ("Strong attacks don't care.", f"Accuracy stays at {S.worst_pgd():.0%} or less with exact outputs or "
                                           f"{S.n_fewest} measurements.", CYAN),
            ("The illusion stays the same.", f"The weak attack leaves {fg_exact:.0%} with exact outputs and "
                                             f"{fg_few:.0%} with {S.n_fewest} measurements.", PINK),
            ("Only black-box attacks suffer.", f"Square needs precise scores: {sq_exact:.0%} → {sq_few:.0%} "
                                               "accuracy left as measurements drop.", GOLD)):
        fig.text(0.08, y, head, fontsize=15, color=color, fontweight="bold", va="top")
        y = body(fig, text, y - 0.042, size=13, width=50, gap=0.028) - 0.03
    body(fig, "Takeaway: measurement noise does not make quantum classifiers robust. Test them with strong, "
              "multi-step attacks.", y, size=13.5, width=50, gap=0.029, color=CYAN)
    pages.append(fig)

    # 6 limits, next, CTA
    fig = slide(6, N, "Honest limits and next steps")
    y = title(fig, "What's next")
    y = bullets(fig, [
        "These are simulations: shot noise is modelled for the attacker; the models themselves are exact.",
        "Next test: hardware-style noise (decoherence) inside the model itself.",
        "Stronger attacks (Auto-PGD, Square) are being extended to all qubit counts.",
        "Everything is part of my paper draft, with all code and data public.",
    ], y - 0.04, size=13.5, width=48, gap=0.030)
    draw_mark(fig.add_axes([0.40, 0.17, 0.20, 0.16]))
    if url:
        fig.text(0.5, 0.135, url, fontsize=13, ha="center", color=CYAN)
    fig.text(0.5, 0.10, "Feedback welcome. Created with Claude Code.", fontsize=11, ha="center", color=MUTED,
             style="italic")
    pages.append(fig)

    assert len(pages) == N
    images = []
    for f in pages:
        buf = io.BytesIO()
        f.savefig(buf, format="png", dpi=DPI, facecolor=NAVY)
        plt.close(f)
        buf.seek(0)
        images.append(Image.open(buf).convert("RGB"))
    images[0].save(PDF, save_all=True, append_images=images[1:], resolution=DPI)


def main():
    S = Shots()
    build_png(S)
    build_pdf(S, recap_numbers())
    print(f"Wrote {PNG.relative_to(ROOT)} and {PDF.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
