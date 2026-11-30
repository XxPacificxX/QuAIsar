"""Paper renderer and shared helpers."""
import pytest

from common.utils import table, write_text_safe
from render import cite_order, math_to_unicode, number_things


@pytest.mark.parametrize("tex, uni", [
    (r"y\in\{-1,+1\}", "y∈{-1,+1}"),
    (r"\varepsilon=0.3", "ε=0.3"),
    (r"\tfrac{1}{2}\Omega^2", "½Ω²"),
    (r"\langle Z_0\rangle", "⟨Z₀⟩"),
    (r"\|x'-x\|_\infty\leq\varepsilon", "‖x'-x‖∞≤ε"),
])
def test_math_renders_to_unicode_for_word(tex, uni):
    assert math_to_unicode(tex) == uni


def test_figures_tables_and_citations_are_numbered_in_order():
    blocks = [("h1", "Intro", "sec:intro"),
              ("figure", "fig:a", "a.png", "first [@k2]", 1.0),
              ("table", "tab:a", "cap", ["h"], [["cell [@k1]"]], "l"),
              ("figure", "fig:b", "b.png", "second", 1.0)]
    nums = number_things(blocks)
    assert (nums["sec:intro"], nums["fig:a"], nums["fig:b"], nums["tab:a"]) == (1, 1, 2, 1)
    assert cite_order(blocks, {"k1": "", "k2": ""}) == ["k2", "k1"]


def test_unknown_citation_is_an_error():
    with pytest.raises(KeyError):
        cite_order([("p", "see [@missing]")], {})


def test_write_text_safe_replaces_atomically(tmp_path):
    target = tmp_path / "results.json"
    write_text_safe(target, "first")
    write_text_safe(target, "second")
    assert target.read_text(encoding="utf-8") == "second"
    assert not list(tmp_path.glob("*.tmp")), "no temp files left behind"


def test_table_has_header_rule_and_rows():
    lines = table([{"model": "VQC", "acc": 0.5}], ["model", "acc"]).splitlines()
    assert lines[0].split() == ["model", "acc"] and set(lines[1].replace(" ", "")) == {"-"} and len(lines) == 3
