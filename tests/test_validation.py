"""Regression tests for output integrity and defensive validation."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from common.statistics import binomial_summary
from common.utils import table, write_text_safe
from p4_qml_ids import run as ids
from p8_rl_quantum.run import SurfaceCodeEnv, decoder_failures, rotated_surface_code, train_dqn


def test_concurrent_writers_publish_only_complete_documents(tmp_path):
    target = tmp_path / "results.json"
    texts = ["[" + str(i) * 32_000 + "]" for i in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda value: write_text_safe(target, value), texts))
    assert target.read_text(encoding="utf-8") in texts
    assert list(tmp_path.iterdir()) == [target]


def test_failed_replace_keeps_previous_file_and_cleans_up(tmp_path, monkeypatch):
    target = tmp_path / "result.txt"
    target.write_text("original", encoding="utf-8")

    def fail(*args):
        raise PermissionError("simulated lock")

    monkeypatch.setattr("common.utils.os.replace", fail)
    with pytest.raises(PermissionError):
        write_text_safe(target, "new", tries=1)
    assert target.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.iterdir()) == [target]


def test_table_accepts_no_rows():
    assert table([], ["model", "score"]).splitlines() == ["model  score", "-----  -----"]


@pytest.mark.parametrize("events, expected", [(0, [0, 0.27753]), (5, [0.23659, 0.76341]),
                                             (10, [0.72247, 1])])
def test_wilson_intervals(events, expected):
    result = binomial_summary(events, 10)
    assert result["rate"] == events / 10
    assert result["wilson_95"] == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("events,trials", [(0, 0), (-1, 1), (2, 1)])
def test_binomial_summary_rejects_invalid_counts(events, trials):
    with pytest.raises(ValueError):
        binomial_summary(events, trials)


def test_synthetic_data_override_ignores_existing_local_file(tmp_path, monkeypatch):
    csv = tmp_path / "invalid.csv"
    csv.write_text("must not be read", encoding="utf-8")
    monkeypatch.setattr(ids, "DATA", csv)
    X, y, source = ids.load_data(7, synthetic=True)
    assert X.shape == (4000, 30) and y.shape == (4000,)
    assert source.startswith("synthetic")
    repeated, _, _ = ids.load_data(7, synthetic=True)
    np.testing.assert_array_equal(X, repeated)


def test_ids_counts_and_undefined_recall_interval():
    result = ids.metrics("baseline", [1, 1, 0], [0, 1, 0], 0)
    assert result["accuracy_binomial"]["events"] == 2
    assert result["attack_recall_binomial"]["events"] == 1
    assert result["attack_recall_binomial"]["trials"] == 2
    assert ids.metrics("baseline", [0], [0], 0)["attack_recall_binomial"] is None


@pytest.mark.parametrize("p", [0, 1, float("nan")])
def test_conditional_training_rejects_invalid_noise(p):
    with pytest.raises(ValueError, match="training noise"):
        SurfaceCodeEnv(3, p)


def test_paired_evaluation_preserves_outcomes_when_decoder_order_changes():
    Hz, _, LZ = rotated_surface_code(3)

    def no_correction(syndrome):
        return np.zeros(9, dtype=np.uint8)

    def first_qubit(syndrome):
        syndrome[:] = 0
        return np.eye(9, dtype=np.uint8)[0]

    decoders = {"none": no_correction, "first": first_qubit}
    original = decoder_failures(decoders, Hz, LZ, 0.08, 64, np.random.default_rng(8))
    reversed_order = decoder_failures(
        dict(reversed(list(decoders.items()))), Hz, LZ, 0.08, 64, np.random.default_rng(8)
    )
    assert original["none"].any()
    for name in decoders:
        np.testing.assert_array_equal(original[name], reversed_order[name])


def test_dqn_trains_past_first_replay_update_on_cpu():
    import torch

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = train_dqn(3, 0.08, 1_000, 5)
    finally:
        torch.set_num_threads(old_threads)
    assert np.isfinite(model(torch.zeros(13)).detach().numpy()).all()


def test_decoder_report_accepts_evaluation_without_training_probability(monkeypatch):
    from docx import Document
    from report import build_report

    monkeypatch.setattr(build_report, "figure", lambda *args: None)
    dqn = {"decoder": "DQN agent", "p=0.02": 0.12}
    matching = {"decoder": "MWPM (PyMatching)", "p=0.02": 0.01}
    no_correction = {"decoder": "none", "p=0.02": 0.18}
    result = {"args": {"d": 5, "train_steps": 1000, "shots": 100},
              "results": [dqn, matching, no_correction]}
    document = Document()
    build_report.p8_section(document, result, [0.02], matching, dqn, no_correction, 0.08)
    content = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "At p = 0.02" in content
    assert "11.00 percentage points" in content
    assert "12 Z-checks" in content



def test_decoder_cli_writes_all_noise_points(tmp_path, monkeypatch):
    import json

    from p8_rl_quantum import run

    monkeypatch.setattr("common.utils.RESULTS", tmp_path)
    monkeypatch.setattr("sys.argv", [
        "p8_rl_quantum/run.py", "--train-steps", "1", "--shots", "3", "--p", "0", "0.1",
    ])
    run.main()

    path = tmp_path / "p8_rl_quantum" / "results.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    assert [item["p"] for item in result["evaluation"]] == [0, 0.1]
    for comparison in result["evaluation"]:
        assert comparison["decoders"]["MWPM (PyMatching)"]["trials"] == 3
    assert result["evaluation"][0]["decoders"]["MWPM (PyMatching)"]["events"] == 0
