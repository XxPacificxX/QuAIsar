"""One LinkedIn image (4:5) for the hardware-realistic-attacker result.

Reads results/followups/p7/raw_shots_q4-6-8.json (p7_adversarial_qml/followups.py --exp shots).

    python report/make_weekly_post.py     # report/linkedin-shot-noise.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_carousel import (CYAN, DPI, GOLD, H, INK, MUTED, NAVY, PINK, RES, ROOT, VIOLET, W, body,  # noqa: E402
                           chart_axes, draw_mark, matplotlib, plt, title)

OUT = HERE / "linkedin-shot-noise.png"


def main():
    data = json.loads((RES / "followups" / "p7" / "raw_shots_q4-6-8.json").read_text())
    cells = data["cells"]
    first = next(iter(cells.values()))
    settings = [s for s in ("exact", "N=10000", "N=1000", "N=100") if s in first]
    eps = str(data["args"]["eps"][-1])
    vals = lambda s, a: np.array([c[s]["attacks"][a][eps] for c in cells.values()])
    fewest = settings[-1]
    n_fewest = int(fewest.split("=")[1])
    worst_pgd = max(vals(s, "PGD-50x5").max() for s in settings)

    fig = plt.figure(figsize=(W, H))
    fig.patch.set_facecolor(NAVY)
    bar = fig.add_axes([0, 0.985, 1, 0.015]); bar.axis("off")
    bar.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto",
               cmap=matplotlib.colors.LinearSegmentedColormap.from_list("g", [CYAN, VIOLET, PINK]))
    fig.text(0.08, 0.925, "QUAISAR · NEW RESULT", fontsize=11, color=CYAN, fontweight="bold")
    y = title(fig, "A realistic quantum attacker still wins")

    ax = chart_axes(fig, [0.14, 0.40, 0.78, 0.31])
    x = np.arange(len(settings))
    for attack, color, label in (("FGSM", PINK, "Weak attack (FGSM)"),
                                 ("Square-1k", GOLD, "Black-box attack (Square)"),
                                 ("PGD-50x5", CYAN, "Strong attack (PGD)")):
        m = [vals(s, attack).mean() for s in settings]
        sd = [vals(s, attack).std() for s in settings]
        ax.errorbar(x, m, yerr=sd, color=color, marker="o", lw=2.6, capsize=3, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(["exact" if s == "exact" else f"{int(s.split('=')[1]):,}" for s in settings], fontsize=10.5)
    ax.set_xlabel("measurements the attacker gets per output")
    ax.set_ylabel(f"quantum classifier accuracy\nunder attack (ε={eps})")
    ax.set_ylim(-0.03, 0.75)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    leg = ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    for t in leg.get_texts():
        t.set_color(INK)

    y = body(fig, f"Real quantum hardware only gives noisy averages over repeated measurements. Even with just "
                  f"{n_fewest} measurements per output, the strong attack still takes the quantum classifier to at "
                  f"most {worst_pgd:.0%} accuracy in all {len(cells)} runs.", 0.335, size=13.5, width=50, gap=0.029)
    body(fig, "Measurement noise does not make the model robust. It only weakens attacks that rely on precise "
              "output scores.", y - 0.01, size=12.5, color=MUTED, width=56, gap=0.026)

    mark = fig.add_axes([0.075, 0.025, 0.045, 0.036]); draw_mark(mark)
    fig.text(0.13, 0.037, "QuAIsar", fontsize=10, color=INK, fontweight="bold", va="center")
    fig.text(0.13, 0.019, "Created with Claude Code", fontsize=7.5, color=MUTED, va="center", style="italic")
    fig.text(0.92, 0.037, "4–8 qubits · 15 runs", fontsize=9.5, color=MUTED, ha="right", va="center")
    fig.savefig(OUT, dpi=DPI, facecolor=NAVY)
    plt.close(fig)
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
