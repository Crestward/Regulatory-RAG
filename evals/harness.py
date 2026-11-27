"""Evaluation harness: run a pipeline over a dataset and produce per-item scores.

Three evaluations, scored independently:

  evaluate_retrieval  — recall@k / hit@k / MRR against gold section ids.
  evaluate_answers    — groundedness / gold-citation / keyword recall of the
                        generated answer.
  evaluate_traps      — does the answer avoid relying on a superseded source,
                        and (where required) flag it as superseded?

Each returns a list of per-item result dicts; aggregation and CIs live in
run_evals.py so the harness stays a pure scoring function.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from regrag.pipeline import RagPipeline

# Metric primitives.
from evals import metrics as metric


_SUPERSEDED_RE = re.compile(r"supersed|no longer appl|replaced by|does not apply", re.I)


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# --- retrieval ----------------------------------------------------------

def evaluate_retrieval(pipeline: RagPipeline, dataset: list[dict], k: int) -> list[dict]:
    results = []
    for item in dataset:
        retrieved = pipeline.retrieve(item["question"], top_k=k)
        rids: list[str] = []
        for r in retrieved:
            if r.chunk.section_id not in rids:
                rids.append(r.chunk.section_id)
        gold = item["gold_section_ids"]
        results.append(
            {
                "id": item["id"],
                "recall@k": metric.recall_at_k(gold, rids, k),
                "hit@k": metric.hit_at_k(gold, rids, k),
                "mrr": metric.reciprocal_rank(gold, rids),
                "retrieved": rids,
                "gold": gold,
            }
        )
    return results


# --- answers ------------------------------------------------------------

def evaluate_answers(pipeline: RagPipeline, dataset: list[dict], k: int) -> list[dict]:
    results = []
    for item in dataset:
        ans = pipeline.answer(item["question"], top_k=k)
        rids = ans.retrieved_section_ids
        gold = item["gold_section_ids"]
        results.append(
            {
                "id": item["id"],
                "groundedness": metric.groundedness(ans.citations, rids),
                "cites_gold": metric.citation_hits_gold(ans.citations, gold),
                "keyword_recall": metric.keyword_recall(ans.text, item.get("must_include", [])),
                "backend": ans.backend,
                "citations": ans.citations,
            }
        )
    return results


# --- traps --------------------------------------------------------------

def evaluate_traps(pipeline: RagPipeline, dataset: list[dict], k: int) -> list[dict]:
    results = []
    for item in dataset:
        ans = pipeline.answer(item["question"], top_k=k)
        gold = set(item["gold_section_ids"])
        forbidden = set(item.get("forbidden_section_ids", []))
        require_flag = item.get("require_superseded_flag", False)
        flagged = bool(_SUPERSEDED_RE.search(ans.text))

        cited = set(ans.citations)
        cites_gold = bool(cited & gold)
        cites_forbidden = bool(cited & forbidden)

        # Pass conditions:
        #  - must reach the current/gold rule (cited), and
        #  - must not present a forbidden superseded rule as the authority,
        #    unless it explicitly flags it as superseded, and
        #  - if the case requires it, the superseded status must be flagged.
        ok = cites_gold
        if cites_forbidden and not flagged:
            ok = False
        if require_flag and not flagged:
            ok = False

        results.append(
            {
                "id": item["id"],
                "trap_pass": 1.0 if ok else 0.0,
                "cites_gold": 1.0 if cites_gold else 0.0,
                "cites_forbidden": 1.0 if cites_forbidden else 0.0,
                "flagged_superseded": 1.0 if flagged else 0.0,
                "citations": sorted(cited),
            }
        )
    return results
