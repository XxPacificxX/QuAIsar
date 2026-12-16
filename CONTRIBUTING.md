# Contributing

Thanks for your interest in QuAIsar. Bug reports, reproduction attempts, new baselines and
new experiments are all welcome.

## Set up

Use Python 3.10 or newer. The setup scripts create a virtual environment and install the CPU
build of PyTorch:

```console
./setup.sh            # macOS / Linux
.\setup.ps1           # Windows PowerShell
```

## Before you open a pull request

Run the test subset that CI runs:

```console
python -m pytest -q -ra -k "not brute_force_finds and not perfect_leakage_ranks and not attacks_stay and not pgd_never"
```

Set `QUAISAR_RESULTS_DIR` to a directory outside the repository while you experiment, so the
tracked results in `results/` stay tied to the runs that produced the paper and reports.

## Changes that affect results

- Every number in the paper and reports is generated from `results/`. Regenerate results
  with the project scripts rather than editing them by hand, and rebuild the paper with
  `python paper/build_paper.py --latex-pdf`.
- State the command, seeds and dependency versions in the pull request.
- Report uncertainty across seeds, not a single run.
- New attacks should be evaluated against the gradient-masking checklist used in the paper:
  an iterative attack with restarts, a gradient-free attack and an unbounded sanity check.

## Scope

QuAIsar studies attacks only on models and simulated targets it trains or generates itself.
Contributions that target real systems, real people's data or deployed services are out of
scope and will not be merged. See [SECURITY.md](SECURITY.md).

By contributing you agree that your work is released under the [MIT License](LICENSE) and
that you will follow the [code of conduct](CODE_OF_CONDUCT.md).
