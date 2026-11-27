"""Smoke + behaviour tests that run fully offline (extractive answerer)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from regrag.config import Config
from regrag.pipeline import load_pipeline
from regrag.embeddings import TfidfEmbedder
from evals import metrics as metric

# Tests run against the committed synthetic fixture (stable section ids),
# independent of whichever real corpus is the default.
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "fca_sample"


def _pipeline():
    # Force the offline extractive answerer regardless of local env.
    import os
    os.environ.pop("ANTHROPIC_API_KEY", None)
    return load_pipeline(Config(corpus_dir=FIXTURE))


def test_retrieval_finds_gold_section():
    pipe = _pipeline()
    retrieved = pipe.retrieve("What are the Principles for Businesses?", top_k=5)
    ids = [r.chunk.section_id for r in retrieved]
    assert "PRIN 2.1" in ids


def test_answer_is_cited_and_grounded():
    pipe = _pipeline()
    ans = pipe.answer("How must a firm handle client money it receives?")
    assert ans.citations, "expected at least one citation"
    # No hallucinated citations: every cite was retrieved.
    assert metric.groundedness(ans.citations, ans.retrieved_section_ids) == 1.0


def test_superseded_source_is_flagged_not_asserted():
    pipe = _pipeline()
    ans = pipe.answer("Which rule governs suitability for MiFID investment advice?")
    # The current rule should be cited.
    assert "COBS 9A.2" in ans.citations
    # If the superseded rule surfaces, it must be flagged, not asserted as current.
    if "COBS 9.2" in ans.text:
        assert "supersed" in ans.text.lower()


def test_tfidf_embedder_rows_are_unit_norm():
    emb = TfidfEmbedder()
    emb.fit(["client money segregation", "senior managers regime"])
    vecs = emb.encode(["client money"])
    assert np.isclose(np.linalg.norm(vecs[0]), 1.0, atol=1e-5)


def test_bootstrap_ci_brackets_mean():
    stat = metric.bootstrap_ci([1.0, 1.0, 0.0, 1.0, 0.0])
    assert stat.lo <= stat.mean <= stat.hi
    assert stat.n == 5
