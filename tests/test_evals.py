"""Eval-set sanity checks and abstention-metric tests."""

from __future__ import annotations

from pathlib import Path

from regrag.config import Config
from regrag.corpus import load_documents
from evals.harness import _is_abstention, evaluate_abstention, load_jsonl

ROOT = Path(__file__).resolve().parents[1]
GOLD = load_jsonl(ROOT / "evals" / "golden" / "qa.jsonl")
TRAPS = load_jsonl(ROOT / "evals" / "traps" / "traps.jsonl")


def _corpus_text() -> dict[str, str]:
    docs = load_documents(Config().corpus_dir)
    return {d.section_id: d.text.lower() for d in docs}


def test_gold_sections_exist_in_corpus():
    ids = set(_corpus_text())
    for item in GOLD:
        for sid in item["gold_section_ids"]:
            assert sid in ids, f"{item['id']}: gold section {sid!r} not in corpus"


def test_must_include_keywords_are_actually_in_gold_sections():
    """Guards against typos: every keyword must appear in a gold section's text."""
    text = _corpus_text()
    for item in GOLD:
        joined = " ".join(text[sid] for sid in item["gold_section_ids"] if sid in text)
        for kw in item.get("must_include", []):
            assert kw.lower() in joined, f"{item['id']}: keyword {kw!r} not in its gold section(s)"


def test_golden_has_split_and_area():
    for item in GOLD:
        assert item.get("split") in {"dev", "test"}, item["id"]
        assert item.get("area"), item["id"]


def test_trap_forbidden_sections_differ_from_gold():
    for t in TRAPS:
        assert not (set(t["gold_section_ids"]) & set(t.get("forbidden_section_ids", [])))


def test_abstention_detector_precision():
    assert _is_abstention("I cannot find an answer to this in the provided extracts.")
    assert _is_abstention("The provided sources do not contain information on that.")
    # Legal phrasing with the word "not" must NOT register as abstention.
    assert not _is_abstention("A person who is not an authorised person is guilty of an offence.")
    assert not _is_abstention("The agreement may not include an application fee.")


def test_evaluate_abstention_runs_on_pipeline():
    from regrag.pipeline import load_pipeline

    pipe = load_pipeline(Config.from_env())
    res = evaluate_abstention(pipe, [{"id": "x", "question": "What is the capital of France?"}], 5)
    assert res and "abstained" in res[0]
