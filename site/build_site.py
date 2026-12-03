"""Build the QuAIsar project website (GitHub Pages) from results/.

    python site/build_site.py        # writes docs/ (index.html, img/, og-image.png)

GitHub Pages serves docs/ on main at https://<user>.github.io/<repo>/ once enabled
(Settings > Pages > Deploy from a branch > main, /docs). Every number on the page is
computed from the results files, like the paper and reports.
"""
from __future__ import annotations

import datetime as dt
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "report"))
sys.path.insert(0, str(ROOT / "assets"))
from build_report import load_p7_study  # noqa: E402


# ---------------------------------------------------------------- repo info
def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def repo_info():
    url = git("remote", "get-url", "origin").removesuffix(".git")
    m = re.match(r"https://github\.com/([^/]+)/([^/]+)", url)
    user, repo = (m.group(1), m.group(2)) if m else ("", "")
    pages = f"https://{user.lower()}.github.io/{repo}/" if m else ""
    return url, pages, git("config", "user.name")


def blob(url, path):
    return f"{url}/blob/main/{path}" if url else path


# ---------------------------------------------------------------- numbers
def load(name):
    return json.loads((RES / name / "results.json").read_text())


def numbers():
    S = load_p7_study()
    if S is None:
        sys.exit("Run p7_adversarial_qml/masking_study.py first.")
    e, em = S["e_hi"], S["e_mid"]
    a = S["acc"]
    N = {"S": S, "e": e, "em": em, "runs": S["runs"], "qubits": S["qubits"]}
    N["bars"] = {m: (a(m, "FGSM", e), a(m, "PGD-50x5", e)) for m in ("VQC", "SinMLP", "MLP")}
    N["flip"] = (a("VQC", "FGSM", em), a("MLP", "FGSM", em), a("VQC", "PGD-50x5", em), a("MLP", "PGD-50x5", em))

    shots_path = RES / "followups" / "p7" / "raw_shots_q4-6-8.json"
    if shots_path.exists():
        d = json.loads(shots_path.read_text())
        cells = d["cells"]
        first = next(iter(cells.values()))
        settings = [s for s in ("exact", "N=10000", "N=1000", "N=100") if s in first]
        se = str(d["args"]["eps"][-1])
        v = lambda s, at: np.array([c[s]["attacks"][at][se] for c in cells.values()])
        N["shots"] = {"fewest": int(settings[-1].split("=")[1]), "runs": len(cells),
                      "levels": [int(s.split("=")[1]) for s in settings if s != "exact"],
                      "worst_pgd": max(v(s, "PGD-50x5").max() for s in settings),
                      "sq": (v("exact", "Square-1k").mean(), v(settings[-1], "Square-1k").mean())}

    r4 = load("p4_qml_ids")["results"]
    qk = next(r for r in r4 if r["model"] == "Quantum-kernel SVM")
    cl = [r for r in r4 if r["model"] not in ("Quantum-kernel SVM", "VQC")]
    N["p4_slow"] = qk["seconds"] / max(min(r["seconds"] for r in cl), 1e-3)
    N["p4_spread"] = 100 * (max(r["accuracy"] for r in r4) - min(r["accuracy"] for r in r4))

    r5 = load("p5_pqc_sidechannel")["results"]
    get5 = lambda n, j, at: next(r for r in r5 if r["noise"] == n and r["jitter"] == j and r["attack"] == at)
    sets = sorted({(r["noise"], r["jitter"]) for r in r5})
    pairs = [(get5(n, j, f"{m} direct"), get5(n, j, f"{m} intermediate")) for n, j in sets for m in ("Template", "CNN")]
    dd, ii = max(pairs, key=lambda p: p[0]["traces_to_recover"] / p[1]["traces_to_recover"])
    N["p5_gain"] = dd["traces_to_recover"] / ii["traces_to_recover"]

    r6 = load("p6_lwe_ml_attack")["results"]
    N["p6"] = (sum(r["ml_recovered"] for r in r6), len(r6), [r["n"] for r in r6])

    p8 = load("p8_rl_quantum")
    pt = p8["args"]["train_p"]
    dq = next(r for r in p8["results"] if r["decoder"].startswith("DQN"))
    mw = next(r for r in p8["results"] if r["decoder"].startswith("MWPM"))
    N["p8"] = (dq[f"p={pt}"], mw[f"p={pt}"], pt, p8["args"]["d"])
    return N


def pct(x, digits=0):
    return f"{100 * x:.{digits}f}%"


# ---------------------------------------------------------------- link-preview image (LinkedIn, 1200x630)
def og_image(N, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from make_logo import FONT, draw_mark

    plt.rcParams.update({"font.family": FONT})
    navy, ink, muted, cyan, violet, pink = "#0B1030", "#F1F5F9", "#94A3B8", "#22D3EE", "#8B5CF6", "#F472B6"
    fig = plt.figure(figsize=(12, 6.3), dpi=100)
    fig.patch.set_facecolor(navy)
    bar = fig.add_axes([0, 0.975, 1, 0.025]); bar.axis("off")
    bar.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto",
               cmap=matplotlib.colors.LinearSegmentedColormap.from_list("g", [cyan, violet, pink]))
    draw_mark(fig.add_axes([0.04, 0.2, 0.3, 0.6]))
    fig.text(0.37, 0.80, "QuAIsar", fontsize=30, fontweight="bold", color=ink)
    fig.text(0.37, 0.735, "Quantum × Cyber × AI research lab", fontsize=15, color=muted)
    fig.text(0.37, 0.58, "Quantum classifiers", fontsize=34, fontweight="bold", color=ink)
    fig.text(0.37, 0.49, "only look robust", fontsize=34, fontweight="bold", color=cyan)
    vqc_f, vqc_p = N["bars"]["VQC"]
    line = f"Weak attack: {pct(vqc_f)} accuracy left  ·  Strong attack: {pct(vqc_p)}"
    fig.text(0.37, 0.36, line, fontsize=15.5, color=ink)
    if "shots" in N:
        fig.text(0.37, 0.30, f"Even with only {N['shots']['fewest']} noisy hardware measurements", fontsize=15.5, color=ink)
    fig.text(0.37, 0.14, "Research paper · code · data", fontsize=13, color=muted)
    fig.text(0.37, 0.085, "Created with Claude Code", fontsize=11.5, color=muted, style="italic")
    fig.savefig(out, dpi=100, facecolor=navy)
    plt.close(fig)


# ---------------------------------------------------------------- phone-readable single-panel figures
def site_figures(img):
    """One panel per figure with large text, so they stay readable on a phone."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from make_logo import FONT

    plt.rcParams.update({"font.family": FONT, "font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    out = {}

    mech_path = RES / "p7_masking_study" / "mechanism.json"
    if mech_path.exists():
        rays = json.loads(mech_path.read_text())["rays"]
        t = np.array(rays["t"])
        fig, ax = plt.subplots(figsize=(8, 5.4))
        for m, color, label in (("MLP", "#64748b", "Classical network"), ("SinMLP", "#0891b2", "Classical, same encoding"),
                                ("VQC", "#7c3aed", "Quantum classifier")):
            r = rays[m]
            ax.fill_between(t, r["q25"], r["q75"], color=color, alpha=0.15)
            ax.plot(t, r["median"], color=color, lw=3, label=f"{label} (overshoots on {r['overshoot_share']:.0%})")
        ax.axvline(1.0, color="#0f172a", ls=":", lw=1.5)
        ax.text(1.02, 0.95, "full one-step\nattack", transform=ax.get_xaxis_transform(), va="top", fontsize=11)
        ax.axhline(0, color="#94a3b8", lw=1)
        ax.set_xlabel("how far the attack pushes (in units of ε)")
        ax.set_ylabel("model confidence (relative to clean)")
        ax.grid(alpha=0.25); ax.legend(fontsize=11, loc="lower left", frameon=False)
        fig.tight_layout(); fig.savefig(img / "fig_rays_site.png", dpi=150); plt.close(fig)
        out["rays"] = True

    shots_path = RES / "followups" / "p7" / "raw_shots_q4-6-8.json"
    if shots_path.exists():
        d = json.loads(shots_path.read_text())
        cells = d["cells"]
        first = next(iter(cells.values()))
        settings = [s for s in ("exact", "N=10000", "N=1000", "N=100") if s in first]
        se = str(d["args"]["eps"][-1])
        v = lambda s, at: np.array([c[s]["attacks"][at][se] for c in cells.values()])
        fig, ax = plt.subplots(figsize=(8, 5.4))
        x = np.arange(len(settings))
        for at, color, label in (("FGSM", "#db2777", "Weak attack (FGSM)"), ("Square-1k", "#b45309", "Black-box attack (Square)"),
                                 ("PGD-50x5", "#0891b2", "Strong attack (PGD)")):
            ax.errorbar(x, [v(s, at).mean() for s in settings], yerr=[v(s, at).std() for s in settings],
                        color=color, marker="o", lw=3, capsize=4, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels(["exact" if s == "exact" else f"{int(s.split('=')[1]):,}" for s in settings])
        ax.set_xlabel("measurements the attacker gets per output")
        ax.set_ylabel(f"quantum classifier accuracy (ε = {se})")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_ylim(-0.03, 0.75); ax.grid(alpha=0.25); ax.legend(fontsize=11, loc="upper left", frameon=False)
        fig.tight_layout(); fig.savefig(img / "fig_shots_site.png", dpi=150); plt.close(fig)
        out["shots"] = True
    return out


# ---------------------------------------------------------------- page
def page(N, url, pages, author):
    e, em = N["e"], N["em"]
    vqc_f, vqc_p = N["bars"]["VQC"]
    esc = html.escape
    paper = blob(url, "paper/QuAIsar-p7-paper.pdf")
    report = blob(url, "report/QuAIsar-findings.pdf")
    deep = blob(url, "report/QuAIsar-linkedin-deep-dive.pdf")
    carousel = blob(url, "report/QuAIsar-linkedin-carousel.pdf")
    update = blob(url, "report/QuAIsar-shot-noise-update.pdf")
    shots = N.get("shots")
    desc = (f"Five reproducible experiments where quantum computing, cybersecurity and AI meet. Headline: quantum "
            f"classifiers only look robust: a weak attack leaves {pct(vqc_f)} accuracy, a strong one {pct(vqc_p)}.")

    labels = {"VQC": "Quantum classifier (VQC)", "SinMLP": "Classical, same sine/cosine encoding", "MLP": "Classical network"}
    def bar_rows(i):
        return "\n".join(
            f'<div class="bar-row"><span class="bar-label">{labels[m]}</span>'
            f'<span class="bar-track"><span class="bar-fill {m.lower()}" style="width:{max(v[i], 0.004) * 100:.1f}%"></span></span>'
            f'<span class="bar-value">{pct(v[i])}</span></div>'
            for m, v in N["bars"].items())

    fl = N["flip"]
    flip_txt = (f"At a smaller budget (ε = {em}) the ranking even flips: the weak attack puts the quantum model ahead "
                f"of the classical network ({pct(fl[0])} vs {pct(fl[1])}), the strong attack puts it behind "
                f"({pct(fl[2])} vs {pct(fl[3])})." if fl[0] > fl[1] and fl[2] < fl[3] else "")
    ok, total, ns = N["p6"]
    dq, mw, pt, d = N["p8"]
    S = N["S"]
    ratios = list(S["ratio_by_n"].values())
    mech = S["mech"]

    stats = [(pct(vqc_f), f"accuracy left by a <b>weak</b> one-step attack (ε = {e})", "pink"),
             (pct(vqc_p), "accuracy left by a <b>strong</b> multi-step attack", "cyan")]
    if shots:
        stats.append((f"≤{pct(shots['worst_pgd'])}", f"even when the attacker gets only <b>{shots['fewest']} noisy "
                                                    f"measurements</b> per output, as on real hardware", "gold"))
    stat_html = "\n".join(f'<div class="stat {c}"><div class="stat-num">{n}</div><div class="stat-txt">{t}</div></div>'
                          for n, t, c in stats)

    experiments = [
        ("01", "Quantum intrusion detection", "Do quantum classifiers catch network attacks better?",
         f"Same accuracy as classical models (within {N['p4_spread']:.0f} points), but up to {N['p4_slow']:,.0f}× slower.",
         "Synthetic data, 4 qubits."),
        ("02", "AI side-channel attack on ML-KEM", "Can AI read post-quantum secret keys from power traces?",
         f"Using the public ciphertext cut the traces needed by up to {N['p5_gain']:.0f}×.",
         "Simulated traces, no countermeasures."),
        ("03", "Neural attack on lattice crypto", "Can a neural network recover an LWE secret?",
         f"Recovered the secret at {ok} of {total} toy sizes (n = {', '.join(map(str, ns))}).",
         "Brute force is still faster at these sizes."),
        ("04", "Adversarial robustness of quantum AI", "Are quantum classifiers harder to fool?",
         f"Only under weak attacks: {pct(vqc_f)} → {pct(vqc_p)} accuracy under a strong attack. Written up as a paper.",
         f"Simulated, {min(N['qubits'])}–{max(N['qubits'])} qubits, one dataset."),
        # The paired 3-seed re-check is in report/research-validation.md (DQN slightly worse than
        # MWPM in 7 of 9 shared-error comparisons), so "close to", not "matched".
        ("05", "RL for quantum error correction", "Can an AI agent decode quantum errors?",
         f"Came close to the standard decoder ({pct(dq, 1)} vs {pct(mw, 1)} logical errors at p = {pt} in the "
         f"original run). A paired re-check found it slightly worse in most comparisons.",
         f"Distance-{d} code only so far."),
    ]
    exp_html = "\n".join(
        f'<article class="card exp"><div class="exp-num">{n}</div><h3>{esc(t)}</h3><p class="q">{esc(q)}</p>'
        f'<p class="a">{esc(a)}</p><p class="caveat">{esc(c)}</p></article>' for n, t, q, a, c in experiments)

    shots_section = ""
    if shots:
        shots_section = f"""
  <section class="wrap" id="hardware">
    <h2>What about real hardware noise?</h2>
    <p>Real quantum computers never give exact outputs, only noisy averages over repeated measurements. So the attacker
    was given only {', '.join(f'{x:,}' for x in shots['levels'][:-1])} or {shots['levels'][-1]:,} measurements per output, with gradients
    estimated the way hardware requires (the parameter-shift rule).</p>
    <figure class="fig narrow"><img src="img/fig_shots_site.png" alt="Quantum classifier accuracy under the weak, strong and black-box attacks as the attacker's measurements per output drop from exact to {shots['fewest']}" loading="lazy" width="1200" height="810"></figure>
    <p><b>The strong attack still wins:</b> at most {pct(shots['worst_pgd'])} accuracy in all {shots['runs']} runs, even
    with {shots['fewest']} measurements. The weak attack's illusion doesn't change. Only the black-box attack, which needs
    precise output scores, gets weaker ({pct(shots['sq'][0])} → {pct(shots['sq'][1])}).</p>
  </section>"""

    mech_txt = (f"Turn the encoding frequency down and the illusion nearly disappears (the weak-vs-strong gap drops to "
                f"{mech['lo']:+.2f} from {mech['peak']:+.2f}). " if mech else "")
    updated = dt.date.today().strftime("%B %d, %Y").replace(" 0", " ")
    og = f"{pages}og-image.png" if pages else "og-image.png"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QuAIsar Research Lab</title>
<link rel="artifact-thumbnail" href="og-image.png">
<meta name="description" content="{esc(desc)}">
<meta name="author" content="{esc(author)}">
<link rel="icon" href="img/logo-mark.png">
<meta property="og:type" content="website">
<meta property="og:title" content="QuAIsar: quantum classifiers only look robust">
<meta property="og:description" content="{esc(desc)}">
<meta property="og:image" content="{og}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="QuAIsar: quantum classifiers only look robust. Weak attack {pct(vqc_f)}, strong attack {pct(vqc_p)}.">
{f'<meta property="og:url" content="{pages}">' if pages else ''}
<meta name="twitter:card" content="summary_large_image">
<style>
/* Light by default; dark follows the system setting unless a host (such as the claude.ai viewer)
   forces a theme with data-theme="light" or "dark" on the root element. */
:root {{
  color-scheme: light;
  --bg:#f8fafc; --surface:#ffffff; --ink:#0f172a; --muted:#475569; --border:#e2e8f0;
  --accent:#0e7490; --cyan:#0891b2; --violet:#7c3aed; --pink:#db2777; --gold:#b45309; --grey:#64748b;
  --navy:#0b1030; --hero-ink:#f1f5f9; --hero-muted:#a5b4cf;
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{ color-scheme: dark;
          --bg:#0b1030; --surface:#141a45; --ink:#f1f5f9; --muted:#a5b4cf; --border:#26305e;
          --accent:#22d3ee; --cyan:#22d3ee; --violet:#a78bfa; --pink:#f472b6; --gold:#fde68a; --grey:#94a3b8; }}
}}
:root[data-theme="dark"] {{ color-scheme: dark;
  --bg:#0b1030; --surface:#141a45; --ink:#f1f5f9; --muted:#a5b4cf; --border:#26305e;
  --accent:#22d3ee; --cyan:#22d3ee; --violet:#a78bfa; --pink:#f472b6; --gold:#fde68a; --grey:#94a3b8; }}
* {{ box-sizing: border-box; min-width: 0; }}
html {{ scroll-behavior: smooth; }}
@media (prefers-reduced-motion: reduce) {{ html {{ scroll-behavior: auto; }} }}
body {{ margin:0; background:var(--bg); color:var(--ink); line-height:1.6; overflow-x: clip;
        font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }}
a {{ color:var(--accent); }}
.wrap {{ max-width:1040px; margin:0 auto; padding:0 16px; }}
section.wrap {{ padding-top:56px; }}
h2 {{ font-size:1.7rem; line-height:1.25; margin:0 0 12px; }}
h3 {{ margin:6px 0 6px; font-size:1.1rem; }}
p {{ max-width:72ch; }}
/* hero */
.hero {{ background:var(--navy); color:var(--hero-ink); position:relative; overflow:hidden; }}
.hero::before {{ content:""; position:absolute; inset:0 0 auto 0; height:6px;
                 background:linear-gradient(90deg,#22d3ee,#8b5cf6,#f472b6); }}
.hero-inner {{ display:flex; gap:32px; align-items:center; padding:64px 16px 56px; }}
.hero img.mark {{ width:180px; height:auto; flex:none; }}
.hero h1 {{ font-size:clamp(2.2rem, 6vw, 3.4rem); margin:0; line-height:1.05; }}
.hero .tag {{ color:var(--hero-muted); font-size:1.1rem; margin:6px 0 18px; }}
.hero .lead {{ font-size:1.15rem; max-width:56ch; margin:0 0 24px; }}
.hero .lead b {{ color:#22d3ee; }}
.btns {{ display:flex; flex-wrap:wrap; gap:10px; }}
.btn {{ display:inline-block; padding:10px 18px; border-radius:999px; font-weight:600; text-decoration:none;
        border:1px solid #3b4a8a; color:var(--hero-ink); }}
.btn.primary {{ background:#22d3ee; border-color:#22d3ee; color:#0b1030; }}
.btn:hover {{ filter:brightness(1.1); }}
/* stats */
.stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin:20px 0; }}
.stat {{ background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:18px; }}
.stat-num {{ font-size:2.6rem; font-weight:800; line-height:1; }}
.stat.pink .stat-num {{ color:var(--pink); }} .stat.cyan .stat-num {{ color:var(--cyan); }}
.stat.gold .stat-num {{ color:var(--gold); }}
.stat-txt {{ color:var(--muted); margin-top:8px; }}
/* bars */
.chart {{ background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:18px; margin:18px 0; }}
.chart-cols {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:24px; }}
.chart h3 {{ margin-top:0; }}
.bar-row {{ display:grid; grid-template-columns:minmax(120px,1.3fr) 2fr 3.2em; gap:10px; align-items:center; margin:10px 0; }}
.bar-label {{ font-size:.9rem; color:var(--muted); }}
.bar-track {{ background:var(--border); border-radius:6px; height:14px; overflow:hidden; }}
.bar-fill {{ display:block; height:100%; border-radius:6px; }}
.bar-fill.vqc {{ background:var(--violet); }} .bar-fill.sinmlp {{ background:var(--cyan); }}
.bar-fill.mlp {{ background:var(--grey); }}
.bar-value {{ font-weight:700; text-align:right; font-variant-numeric:tabular-nums; }}
/* figures */
.fig {{ margin:18px 0; background:#fff; border:1px solid var(--border); border-radius:14px; padding:12px; }}
.fig img {{ width:100%; height:auto; display:block; }}
.fig.narrow {{ max-width:760px; }}
.fig figcaption {{ color:#475569; font-size:.9rem; margin-top:8px; }}
/* experiments */
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:14px; margin-top:18px; }}
.card {{ background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:18px; }}
.exp-num {{ color:var(--cyan); font-weight:800; font-size:1.2rem; }}
.exp .q {{ color:var(--muted); margin:0 0 8px; }}
.exp .a {{ margin:0 0 8px; font-weight:600; }}
.exp .caveat {{ color:var(--muted); font-size:.88rem; margin:0; }}
/* downloads */
.dl {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:12px; margin-top:16px; }}
.dl a {{ display:block; text-decoration:none; color:var(--ink); background:var(--surface); border:1px solid var(--border);
         border-radius:12px; padding:14px 16px; }}
.dl a span {{ display:block; color:var(--muted); font-size:.88rem; }}
.dl a:hover {{ border-color:var(--accent); }}
ul.limits li {{ margin:6px 0; }}
footer {{ margin-top:64px; border-top:1px solid var(--border); padding:24px 0 40px; color:var(--muted); font-size:.92rem; }}
@media (max-width:640px) {{
  .hero-inner {{ flex-direction:column; align-items:flex-start; padding-top:48px; }}
  .hero img.mark {{ width:120px; }}
  section.wrap {{ padding-top:40px; }}
  .bar-row {{ grid-template-columns:1fr 3em; }}
  .bar-label {{ grid-column:1 / -1; }}
}}
</style>
</head>
<body>
<header class="hero">
  <div class="wrap hero-inner">
    <img class="mark" src="img/logo-mark.svg" alt="QuAIsar logo: a hexagon around a Bloch sphere with a glowing core">
    <div>
      <h1>QuAIsar</h1>
      <p class="tag">Quantum × Cyber × AI research lab</p>
      <p class="lead">Five reproducible experiments where quantum computing, cybersecurity and AI meet. The headline
      finding: <b>quantum classifiers only look robust</b> to adversarial attacks.</p>
      <div class="btns">
        <a class="btn primary" href="{paper}">Read the paper</a>
        <a class="btn" href="{url}">View the code</a>
        <a class="btn" href="#experiments">See all five experiments</a>
      </div>
    </div>
  </div>
</header>

<main>
  <section class="wrap" id="result">
    <h2>Quantum classifiers only look robust</h2>
    <p>Several studies report that quantum AI models resist adversarial attacks better than classical ones. I tested
    that claim across {N['runs']} trained models ({min(N['qubits'])}–{max(N['qubits'])} qubits) using the standard
    checklist from adversarial machine learning.</p>
    <div class="stats">{stat_html}</div>
    <div class="chart">
      <div class="chart-cols">
        <div><h3>Weak attack (one step, FGSM)</h3>{bar_rows(0)}</div>
        <div><h3>Strong attack (multi-step PGD)</h3>{bar_rows(1)}</div>
      </div>
      <p style="color:var(--muted);margin:10px 0 0;font-size:.9rem">Accuracy left under attack at ε = {e}, averaged over {N['runs']} runs per model. Higher looks more robust.</p>
    </div>
    <p>{esc(flip_txt)}</p>
  </section>

  <section class="wrap" id="why">
    <h2>Why it happens</h2>
    <p>Angle encoding turns a quantum classifier into a wave-like (trigonometric) function of its input. A one-step attack
    assumes the model is roughly straight over the whole attack distance; for a wave-like model, one full-size step
    overshoots the weak spot. Multi-step attacks re-aim after every step and are unaffected.</p>
    <figure class="fig narrow"><img src="img/fig_rays_site.png" alt="Model confidence along the attack direction: the quantum model's confidence flattens and turns back, the classical network's keeps falling" loading="lazy" width="1200" height="810">
      <figcaption>Model confidence as a one-step attack pushes further (lines: median; bands: middle half of inputs). The quantum model's curve flattens and, for many inputs, turns back before the full step (dotted line).</figcaption></figure>
    <p>{esc(mech_txt)}A classical network given the same sine/cosine input encoding shows a smaller version of the same
    effect ({pct(min(ratios))}–{pct(max(ratios))} of the quantum model's). The cause is the encoding meeting a weak attack,
    not genuine robustness.</p>
  </section>
{shots_section}
  <section class="wrap" id="experiments">
    <h2>All five experiments</h2>
    <p>Each asks one question, compares against a classical baseline, and runs on a laptop in minutes.</p>
    <div class="grid">{exp_html}</div>
  </section>

  <section class="wrap" id="downloads">
    <h2>Read more</h2>
    <div class="dl">
      <a href="{paper}"><b>Research paper (draft)</b><span>Single-Step Attacks Overstate the Adversarial Robustness of Angle-Encoded Quantum Classifiers</span></a>
      <a href="{report}"><b>Findings report</b><span>All five experiments, methods and caveats</span></a>
      <a href="{deep}"><b>Deep dive (slides)</b><span>19 slides: question, method, result and caveats for each project</span></a>
      <a href="{carousel}"><b>Overview (slides)</b><span>9 slides, one takeaway per project</span></a>
      <a href="{update}"><b>Hardware-noise update (slides)</b><span>Can measurement noise protect quantum AI?</span></a>
      <a href="{blob(url, 'report/research-validation.md')}"><b>Validation report</b><span>Paired, multi-seed re-checks of the intrusion-detection and decoder experiments</span></a>
      <a href="{url}"><b>Code and data</b><span>Everything is open source (MIT) and reproducible</span></a>
    </div>
  </section>

  <section class="wrap" id="limits">
    <h2>Honest limits</h2>
    <ul class="limits">
      <li><b>Simulated.</b> Exact quantum simulation; shot noise is modelled for the attacker, hardware decoherence is not yet.</li>
      <li><b>Small.</b> {min(N['qubits'])}–{max(N['qubits'])} qubits, one main dataset, toy cryptography sizes.</li>
      <li><b>Work in progress.</b> The adversarial study uses many runs; the other four projects are single runs so far.</li>
    </ul>
  </section>
</main>

<footer>
  <div class="wrap">
    <p>{esc(author)}{' · ' if author else ''}<a href="{url}">GitHub</a> · MIT License · Created with Claude Code<br>
    Every number on this page is generated from the project's saved results. Last updated {updated}.</p>
  </div>
</footer>
</body>
</html>
"""


def main():
    url, pages, author = repo_info()
    N = numbers()
    img = DOCS / "img"
    img.mkdir(parents=True, exist_ok=True)
    for stale in ("fig_shots.png", "ray_profiles.png"):  # replaced by phone-readable versions
        (img / stale).unlink(missing_ok=True)
    for src in (ROOT / "assets" / "logo-mark.svg", ROOT / "assets" / "logo-mark.png"):
        if src.exists():
            shutil.copyfile(src, img / src.name)
    site_figures(img)
    og_image(N, DOCS / "og-image.png")
    (DOCS / ".nojekyll").write_text("")
    (DOCS / "index.html").write_text(page(N, url, pages, author), encoding="utf-8")
    print(f"Wrote {DOCS.relative_to(ROOT)}/ (index.html, og-image.png, img/)  ->  {pages or '(no GitHub remote)'}")


if __name__ == "__main__":
    main()
