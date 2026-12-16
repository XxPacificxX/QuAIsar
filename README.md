<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <img src="assets/banner-light.svg" alt="QuAIsar: Quantum × Cyber × AI research lab" width="560">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/XxPacificxX/QuAIsar/actions/workflows/tests.yml"><img src="https://github.com/XxPacificxX/QuAIsar/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.12%20%7C%203.14-3776AB" alt="Tested on Python 3.12 and 3.14">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license">
  <a href="paper/QuAIsar-p7-paper.pdf"><img src="https://img.shields.io/badge/paper-PDF-b31b1b" alt="Paper (PDF)"></a>
  <a href="CITATION.cff"><img src="https://img.shields.io/badge/cite-CITATION.cff-blue" alt="Cite this repository"></a>
</p>

# QuAIsar

**Qu**antum + **AI** + qua**sar**: a quantum × cyber × AI security research lab.

🌐 **Website:** [xxpacificxx.github.io/QuAIsar](https://xxpacificxx.github.io/QuAIsar/). It's built from the results by `python site/build_site.py` into `docs/`.

Five research starters where quantum computing, security, and machine learning meet.
Every project runs end to end on a CPU laptop in minutes and writes its results to `results/<project>/`.

| # | Folder | Question | Quantum | Cyber | AI |
|---|--------|----------|---------|-------|----|
| 4 | `p4_qml_ids` | Do quantum classifiers help intrusion detection? | quantum kernel SVM, VQC | network intrusion data | classical baselines |
| 5 | `p5_pqc_sidechannel` | Can deep learning extract ML-KEM secrets from power traces? | post-quantum crypto target | side-channel attack | 1-D CNN vs templates |
| 6 | `p6_lwe_ml_attack` | Can a neural net recover an LWE secret? | lattice crypto (PQC basis) | cryptanalysis | SALSA-style model + distinguisher |
| 7 | `p7_adversarial_qml` | Are quantum classifiers robust to adversarial inputs? | VQC | evasion attacks | FGSM, PGD, Auto-PGD, SPSA, Square |
| 8 | `p8_rl_quantum` | Can RL learn to decode quantum errors? | surface code QEC | protecting quantum info | Deep Q-Network vs MWPM |

## Headline result

<p align="center">
  <img src="paper/figures/fig_ranking.png" alt="Robust accuracy of a quantum classifier, a classical network with the same sine/cosine encoding, and a plain classical network, under a single-step attack (left) and the strongest attack (right)" width="760">
</p>

**Quantum classifiers only look robust.** Across 15 trained models (4–8 qubits), a single-step attack (FGSM) leaves an angle-encoded quantum classifier at 44% accuracy at ε = 0.3, more than a classical network keeps. A strong iterative attack takes it to 0%. That still holds when the attacker sees only noisy 100-shot measurements, as on real hardware. The cause is the periodic angle encoding, which makes one big attack step overshoot, not genuine robustness.

📝 Full write-up: [research paper](paper/QuAIsar-p7-paper.pdf).

## Get your own copy

This repository is set up as a template.

- **On GitHub:** click **Use this template → Create a new repository**. You get your own repo with a clean history.
- **Or clone it**, replacing the placeholders with your copy's owner and name:

```
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

## Setup

You need **Python 3.10 or newer** and Git. No GPU is needed; the scripts install the CPU build of PyTorch.

**Windows (PowerShell):**

```powershell
.\setup.ps1
```

**macOS / Linux:**

```bash
./setup.sh
```

Both scripts create a virtual environment in `.venv/`, install everything in `requirements.txt`, and check that the key packages import. Options:

| Want to… | Windows | macOS / Linux |
|---|---|---|
| Put the environment elsewhere | `.\setup.ps1 -VenvPath C:\venvs\quaisar` | `./setup.sh ~/venvs/quaisar` |
| Use a specific Python | `.\setup.ps1 -Python py -PythonArgs '-3.12'` | `PYTHON=python3.12 ./setup.sh` |

If Windows refuses to run the script ("running scripts is disabled"), allow it for this one run only:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

On Windows, a short environment path such as `C:\venvs\quaisar` also avoids "path too long" errors from some quantum packages.

<details>
<summary>Manual setup (any OS)</summary>

```
python -m venv .venv
<venv-python> -m pip install torch --index-url https://download.pytorch.org/whl/cpu
<venv-python> -m pip install -r requirements.txt
```

`<venv-python>` is `.venv\Scripts\python.exe` on Windows and `.venv/bin/python` on macOS / Linux. On macOS, drop the `--index-url` part.
</details>

**Reproducing the published numbers exactly:** `requirements.txt` is unpinned, so the projects install on any recent Python. [`requirements-lock.txt`](requirements-lock.txt) lists the exact versions that produced the published results, paper and reports (Python 3.14.3), with install instructions at the top.

## Run a project

Activate the environment, then run any project from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python p4_qml_ids\run.py
```

```bash
source .venv/bin/activate
python p4_qml_ids/run.py
```

You can skip activation by calling the environment's Python directly, for example `.venv\Scripts\python.exe p4_qml_ids\run.py`. That also works on machines where security policy blocks activation scripts. Every script takes `--help`, and results go to `results/<project>/`.

## Architecture

```mermaid
flowchart LR
  N["new_project.py<br/>templates/project/"] -. "scaffolds" .-> X
  subgraph X["Experiments"]
    P4["p4_qml_ids"]
    P5["p5_pqc_sidechannel"]
    P6["p6_lwe_ml_attack"]
    P7["p7_adversarial_qml<br/>run, masking_study,<br/>mechanism, followups"]
    P8["p8_rl_quantum"]
  end
  C["common/<br/>safe_run, set_seed,<br/>save_results, statistics"] --> X
  X --> R["results/&lt;project&gt;/<br/>JSON + figures"]
  R --> PA["paper/build_paper.py<br/>LaTeX, PDF, DOCX"]
  PA --> AX["tools/make_arxiv_bundle.py<br/>arXiv upload"]
  R --> RE["report/<br/>findings report, LinkedIn slides"]
  R --> SI["site/build_site.py<br/>docs/ for GitHub Pages"]
```

Every project folder is a self-contained experiment with a `run.py` entry point. Project 7 adds
the scripts behind the paper: `masking_study.py` (FGSM vs PGD across 15 models),
`mechanism.py` (loss along attack rays and the encoding-frequency sweep) and `followups.py`
(Auto-PGD, Square, finite-shot and depolarising-noise attacks).

Shared code lives in [`common/`](common):

| Module | Role |
| --- | --- |
| [`safety.py`](common/safety.py) | `safe_run()` caps CPU threads, lowers process priority, blocks outbound network connections, and pauses or stops cleanly when RAM or the time budget runs low. |
| [`utils.py`](common/utils.py) | Seeding, atomic result writes, and `results_dir()`, which honours `QUAISAR_RESULTS_DIR`. |
| [`statistics.py`](common/statistics.py) | `binomial_summary()`: counts, rates and 95% Wilson intervals used in the reports. |

Experiments save after every work unit, so an interrupted run resumes where it stopped. Nothing
downstream recomputes a number: the paper, the findings report, the LinkedIn slides and the
website all read `results/`, so rebuilding them after a new run updates every figure and table
at once.

## Tests

```
python -m pip install pytest
python -m pytest
```

The test suite covers mathematical invariants, result writing, and report tooling. The GitHub Actions workflow checks the defensive and mathematical subset on Linux and Windows. See the [research validation report](report/research-validation.md) for the commands, measured results, and scope.

For a local run that preserves the tracked results, set `QUAISAR_RESULTS_DIR` to a new directory outside the repository before starting Python. Add `--synthetic` to project 4 to force generated data even if a local dataset is present.

Project 4 records held-out counts and Wilson intervals for accuracy and intrusion recall. Project 8 evaluates all decoders on identical simulated errors at each noise level, records Wilson intervals for individual failure rates, and reports the number of trials on which exactly one of DQN and matching failed. These intervals describe sampling variability conditional on the trained model. Use multiple independent seeds to study training variability.

## Citing

If you use the code or results, please cite the paper. GitHub's **Cite this repository** button (from [`CITATION.cff`](CITATION.cff)) gives APA and BibTeX entries.

```bibtex
@misc{koppelmann2026quaisar,
  author       = {Koppelmann, Michael},
  title        = {Single-Step Attacks Overstate the Adversarial Robustness of
                  Angle-Encoded Quantum Classifiers},
  year         = {2026},
  howpublished = {\url{https://github.com/XxPacificxX/QuAIsar}},
  note         = {Version 1.0.0}
}
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests and how to submit results, and [SECURITY.md](SECURITY.md) for vulnerability reports and the responsible-use statement. Everyone taking part agrees to the [code of conduct](CODE_OF_CONDUCT.md).

## Start your own project

```
python new_project.py p9_my_idea "Your one-line research question"
```

This creates `p9_my_idea/run.py` and `p9_my_idea/README.md` from `templates/project/`. The generated script already runs: it repeats the experiment over several seeds, prints mean ± std, and saves `results/p9_my_idea/results.json`. Replace its `run_once()` function with your own experiment, then add a row to the table above.

## Publish your findings

📄 **Latest report:** [QuAIsar-findings.pdf](report/QuAIsar-findings.pdf) · [Word version](report/QuAIsar-findings.docx)

📝 **Research paper:** [Single-Step Attacks Overstate the Adversarial Robustness of Angle-Encoded Quantum Classifiers](paper/QuAIsar-p7-paper.pdf), with [LaTeX source](paper/latex/main.tex). Its experiments are `p7_adversarial_qml/masking_study.py` and `mechanism.py`; rebuild it with `python paper/build_paper.py --latex-pdf`.

📣 **LinkedIn carousel:** [QuAIsar-linkedin-carousel.pdf](report/QuAIsar-linkedin-carousel.pdf), 9 slides with one takeaway each. Rebuild it with `python report/make_carousel.py`.

📘 **LinkedIn deep dive:** [QuAIsar-linkedin-deep-dive.pdf](report/QuAIsar-linkedin-deep-dive.pdf), 19 slides covering each project's question, method, result and caveats, with four slides on the adversarial study. Rebuild it with `python report/make_deep_dive.py`.

Rebuild the report after re-running any project:

```
python report/build_report.py --pdf
```

The script reads every number from `results/`, so the report always matches your latest runs. It writes `report/QuAIsar-findings.docx`. With `--pdf` it also exports a PDF, using Microsoft Word on Windows or LibreOffice (`soffice`) on macOS / Linux. Use `--author "Your Name"` to change the cover; it defaults to your git user name.

The logo lives in `assets/` (SVG and PNG, light and dark). To change it, edit and run:

```
python assets/make_logo.py
```

## Where each project goes next

**4 · Quantum IDS** — Download UNSW-NB15 (`UNSW_NB15_training-set.csv`) into `p4_qml_ids/data/`; the script picks it up automatically. Then vary `--qubits` and `--train` and plot accuracy and runtime curves. Try projected quantum kernels, and run on IBM hardware via `qiskit` to measure how much hardware noise costs. The honest finding is usually "no quantum advantage yet", and quantifying *why* is the contribution.

**5 · PQC side channels** — The simulator leaks Hamming weights of `s mod q` and `s·c mod q`. The script runs two attack styles with both templates and a CNN. *Direct* classifies `s` from the trace alone and cannot separate s=1 from s=2, which both load with HW 1. *Intermediate* predicts the HW of each intermediate value, then scores every hypothesis `s` against the known ciphertext coefficient `c`. That is how real profiled attacks work. Next steps: capture real traces of liboqs ML-KEM on a ChipWhisperer or use public post-quantum trace sets; add first-order masking (split `s` into two random shares) and show both attacks fail until they combine the two leak points; and attack all 256 coefficients with one shared model.

**6 · ML vs LWE** — Push `--n` and `--h` up until the attack breaks, and chart where. Add BKZ lattice reduction (`fpylll`, easiest under WSL) as the real classical baseline. Then follow SALSA Picante/Verde: preprocess samples with lattice reduction before training, and use transformers.

**7 · Adversarial QML** — Compare against an MLP with matched parameter count, test whether the "concentration" of quantum models makes them more or less robust as qubits grow, and attack the p4 IDS models (evasion against a quantum IDS).

**8 · RL decoding** — Increase `--d 5`, add Y/Z noise (depolarizing) using both Hz and Hx, add measurement errors (repeated syndrome rounds), or replace the DQN with a GNN policy. A second track is RL for QKD: an agent that tunes BB84 basis bias and error-correction parameters under drifting channel noise.

## Caveats

- All quantum circuits run on simulators (PennyLane `default.qubit`). The project 7 follow-ups add finite-shot attacks and depolarising noise (`p7_adversarial_qml/followups.py`); none of the results come from quantum hardware.
- Datasets in 4 (fallback) and 5 are synthetic; label any reported results accordingly.
- Project 6 parameters are intentionally toy-sized and insecure. Nothing here threatens real ML-KEM.

---

<p align="center">
  <img src="assets/logo-mark.svg" alt="QuAIsar logo" width="56"><br>
  <sub>MIT License · Built with the help of <a href="https://claude.com/claude-code">Claude Code</a></sub>
</p>
