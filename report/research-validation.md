# QuAIsar engineering and scientific validation

- Validation date: December 1, 2026
- Baseline: `1a4fe3f6e284f7922890b879818dcacb2cd9cbc9`
- Platform: Windows x86-64, CPython 3.12.14, CPU only.

## Scope and automated tests

The review covered shared output code, the defensive intrusion detection pipeline (p4), the simulated surface-code decoder (p8), test discovery, report rendering, and continuous integration. Existing research results, manuscripts, and the MIT license remain in the repository. Experiments used generated data, redirected output outside the repository, and disabled Python socket connections and name resolution as a guard against accidental network access. Dependency installation and GitHub publication used the network separately.

| Revision | Passed | Deselected | Outcome |
| --- | ---: | ---: | --- |
| Baseline | 25 | 4 | Passed in 192.20 s |
| Validation branch | 43 | 4 | Passed in 20.90 s |

The four deselected cases exercise secret-recovery or evasion routines. The selected cases include p5 and p6 mathematical checks and p7 model-periodicity checks. The p5, p6, and p7 full experiments and published results were outside this validation run. The original test definitions remain in the repository.

```sh
python -m pytest -q -ra -k "not brute_force_finds and not perfect_leakage_ranks and not attacks_stay and not pgd_never"
```

Use the README's CPU environment setup. Locally, the resolved environment passed `uv pip check`. The validation run used the following application and test versions. The historical lockfile describes the separate environment used for the existing research.

| Dependency | Version | Dependency | Version |
| --- | --- | --- | --- |
| NumPy | 2.5.4 | SciPy | 1.18.1 |
| scikit-learn | 1.9.1 | pandas | 3.1.2 |
| PennyLane | 0.45.1 | PyTorch | 2.15.0+cpu |
| PyMatching | 2.4.0 | Matplotlib | 3.11.2 |
| XGBoost | 3.4.1 | pytest | 9.2.0 |
| python-docx | 1.2.0 | | |

The post-change tests and experiments set `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `MPLBACKEND=Agg`. GitHub Actions uses the same thread settings and runs the selected tests and a dependency consistency check on Linux and Windows with Python 3.12. Package resolution in CI can vary over time.

## Code findings and regression coverage

| Finding | Change and verification |
| --- | --- |
| Concurrent result writers reused one temporary pathname. | Each attempt writes through a unique file beside the target and replaces the destination atomically. Tests cover concurrent writers and cleanup after a failed replace. |
| The table helper raised an exception for zero rows. | An empty input now produces the header and rule. |
| The defensive IDS could silently use a local CSV for a simulation intended to use generated flows. | An explicit `--synthetic` option forces the generated dataset. Tests cover override, repeatability, and event denominators. |
| The decoder training reset could wait indefinitely at noise probabilities of zero or one. | The training environment rejects endpoints and limits rejection sampling near the endpoints. Evaluation still accepts both endpoints. |
| The DQN replay step relied on NumPy's platform-dependent integer type. | The gather index now explicitly uses `torch.long`. A CPU regression crosses the first replay update. |
| Decoder comparisons drew different errors for each decoder. | Evaluation uses shared draws, local seeded streams, event counts, Wilson intervals, and paired discordance. A test verifies order independence. |
| The first paired CLI run failed at the second noise level because an outcome array shadowed the matching decoder. | The array has its own name. A new end-to-end regression runs the CLI at two noise levels and verifies the saved JSON. The corrected three-level runs completed. |
| The findings generator assumed training noise was also in the evaluation grid and inferred equivalence from point estimates. | It reports the observed absolute gap, selects an available evaluation point, and uses the check count for the supplied distance. A regression exercises a grid that omits training noise. |

## Experiment methods

Each experiment used seeds 0, 1, and 2. IDS runs used fresh Python processes. The three decoder seeds ran sequentially with a new model and seeded generators for each run. Both projects repeated seed 0 in an independent Python process. Set `QUAISAR_RESULTS_DIR` to a separate absolute directory for each seed and project run group before invoking these commands. Substitute 1 and 2 to repeat the other seeds. To reproduce the network guard, invoke the module with `runpy.run_path` after calling `common.safety.block_network()`, forwarding all arguments via `sys.argv`.

```sh
python p4_qml_ids/run.py --synthetic --qubits 2 --train 60 --test 100 --epochs 8 --seed 0
python p8_rl_quantum/run.py --d 3 --train-p 0.08 --train-steps 3000 --p 0.02 0.08 0.15 --shots 1000 --seed 0
```

The IDS used a stratified split of generated flows. Scaling, PCA, and angle scaling were fit on training data. Each model received the same two features and the same held-out examples within a seed. Counts and nominal 95% Wilson intervals for accuracy and recall appear in the output JSON. The interval for recall uses the actual positive cases as its denominator. The intervals describe conditional sampling uncertainty. They do not account for fitting variability, dependence between model estimates on the same examples, or multiple comparisons. [NIST method](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm)

For the distance-3 decoder, all decoders saw the same 1,000 independently sampled nine-bit error vectors at each noise level and seed. The evaluation stream was derived from `SeedSequence([seed, 1])` with one child stream per noise level in command-line order. Failure is an uncleared syndrome or a residual logical error. The no-correction baseline applies the zero correction to the encoded block. The JSON includes marginal Wilson intervals and counts of shots on which only DQN or only minimum-weight perfect matching (MWPM) failed. Their count difference divided by the number of shots gives the paired failure-rate difference.

As a finite reference calculation, all 512 nine-bit patterns were enumerated and scored for MWPM and no correction. A weight-`w` pattern has probability `p^w (1-p)^(9-w)`. Summing those probabilities over failing patterns gives an exact model probability for the specified decoder and simulator.

## Measured results

### Synthetic intrusion detection

Each accuracy denominator was 100. The number of positive cases was 40, 40, 40 for seeds 0, 1, and 2, respectively. The three-seed means are descriptive.

| Model | Accuracy by seed (0 / 1 / 2) | Mean accuracy | Intrusion recall by seed (0 / 1 / 2) | Mean F1 |
| --- | --- | ---: | --- | ---: |
| LogisticRegression | 72% / 69% / 60% | 67.00% | 50.0% / 45.0% / 17.5% | 0.461 |
| RandomForest | 70% / 72% / 70% | 70.67% | 52.5% / 50.0% / 65.0% | 0.602 |
| SVM (RBF) | 72% / 71% / 66% | 69.67% | 42.5% / 47.5% / 40.0% | 0.533 |
| XGBoost | 70% / 66% / 63% | 66.33% | 47.5% / 52.5% / 62.5% | 0.562 |
| Quantum-kernel SVM | 66% / 69% / 68% | 67.67% | 25.0% / 40.0% / 45.0% | 0.469 |
| VQC | 78% / 70% / 63% | 70.33% | 72.5% / 40.0% / 40.0% | 0.568 |

The VQC had the highest accuracy at seed 0 and trailed both random forest and the RBF SVM at seeds 1 and 2. For seed 0, the VQC's 78/100 correct predictions gave a 95% Wilson interval of 68.9%–85.0% and its 29/40 detected positives gave 57.2%–83.9%. The independent repeat reproduced the entire seed-zero JSON after removing wall-clock timings.

### Distance-3 quantum error correction

Each cell reports failures out of 1,000 shots and a marginal 95% Wilson interval. The last two columns describe paired results.

| Seed | Physical bit-flip probability | No correction | MWPM | DQN | DQN-only / MWPM-only failures | DQN − MWPM |
| ---: | ---: | --- | --- | --- | ---: | ---: |
| 0 | 0.02 | 194 [17.1%–22.0%] | 6 [0.3%–1.3%] | 7 [0.3%–1.4%] | 1 / 0 | +0.1 pp |
| 0 | 0.08 | 530 [49.9%–56.1%] | 83 [6.7%–10.2%] | 92 [7.6%–11.2%] | 9 / 0 | +0.9 pp |
| 0 | 0.15 | 744 [71.6%–77.0%] | 227 [20.2%–25.4%] | 249 [22.3%–27.7%] | 22 / 0 | +2.2 pp |
| 1 | 0.02 | 160 [13.9%–18.4%] | 5 [0.2%–1.2%] | 6 [0.3%–1.3%] | 1 / 0 | +0.1 pp |
| 1 | 0.08 | 525 [49.4%–55.6%] | 97 [8.0%–11.7%] | 99 [8.2%–11.9%] | 4 / 2 | +0.2 pp |
| 1 | 0.15 | 737 [70.9%–76.3%] | 240 [21.5%–26.7%] | 239 [21.4%–26.6%] | 9 / 10 | -0.1 pp |
| 2 | 0.02 | 170 [14.8%–19.5%] | 6 [0.3%–1.3%] | 6 [0.3%–1.3%] | 0 / 0 | 0.0 pp |
| 2 | 0.08 | 537 [50.6%–56.8%] | 81 [6.6%–10.0%] | 93 [7.7%–11.3%] | 13 / 1 | +1.2 pp |
| 2 | 0.15 | 770 [74.3%–79.5%] | 211 [18.7%–23.7%] | 225 [20.0%–25.2%] | 21 / 7 | +1.4 pp |

| Physical bit-flip probability | Exact no-correction failure rate | Exact MWPM failure rate |
| ---: | ---: | ---: |
| 0.02 | 16.556% | 0.666% |
| 0.08 | 52.056% | 8.336% |
| 0.15 | 75.278% | 21.687% |

The failing pattern counts by weight 0 through 9 were `[0,9,34,84,121,126,76,36,9,1]` for no correction and `[0,0,18,56,57,69,28,18,9,1]` for MWPM. The exact rates fell inside 8/9 no-correction and 9/9 MWPM intervals. DQN had a higher failure rate in seven comparisons, tied in one, and had a lower rate in one. These are observed paired differences for the tested runs. All reported seed-zero decoder results matched exactly in a fresh Python process.

## Limitations

- IDS data were generated and compressed to two features. The small held-out sets, eight VQC epochs, and three seeds support a smoke validation of the pipeline. They cannot establish performance on operational traffic or on UNSW-NB15. Exact CPU circuit simulation and exploratory timings do not establish quantum advantage.
- The decoder exercise used distance 3, independent bit flips, perfect syndrome measurements, and 3,000 training steps per seed. It does not measure robustness to other noise models, a threshold, hardware performance, or equivalence between DQN and MWPM. The intervals exclude training variability. Exact enumeration uses the repository's stabilizer matrices and PyMatching and therefore independently checks Monte Carlo sampling, while sharing the code geometry and decoder implementation.
- Reproducibility was measured for seed 0 on one CPU environment. Cross-version, cross-platform, and bit-for-bit timing reproducibility were outside the local experiment. No values were substituted for deselected cases.
