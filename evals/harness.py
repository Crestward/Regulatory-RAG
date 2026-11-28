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
# Matches only *meta-statements* where the assistant declines to answer — not the
# word "not" appearing in legal text (which caused false positives).
_ABSTAIN_RE = re.compile(
    r"(?:cannot|can'?t|could not|couldn'?t|unable to|not able to)\s+"
    r"(?:find|answer|locate|determine|provide an answer)"
    r"|not find an answer"
    r"|(?:do(?:es)? not|don'?t|doesn'?t)\s+contain\s+(?:an answer|the answer|information|that)"
    r"|(?:not|isn'?t|is not|aren'?t|are not)\s+(?:covered|addressed|contained|mentioned|"
    r"found|provided|included)\s+(?:in|by)\s+(?:the\s+)?(?:provided\s+)?"
    r"(?:extract|source|document|context|corpus|handbook|material)",
    re.I,
)


def _is_abstention(text: str) -> bool:
    return bool(_ABSTAIN_RE.search(text))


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
                "area": item.get("area", ""),
                "split": item.get("split", ""),
                "retrieved": rids,
                "gold": gold,
            }
        )
    return results


# --- answers ------------------------------------------------------------

def evaluate_answers(pipeline: RagPipeline, dataset: list[dict], k: int) -> list[dict]:
    import time

    results = []
    for item in dataset:
        t0 = time.perf_counter()
        ans = pipeline.answer(item["question"], top_k=k)
        latency = time.perf_counter() - t0
        rids = ans.retrieved_section_ids
        gold = item["gold_section_ids"]
        results.append(
            {
                "id": item["id"],
                "groundedness": metric.groundedness(ans.citations, rids),
                "cites_gold": metric.citation_hits_gold(ans.citations, gold),
                "keyword_recall": metric.keyword_recall(ans.text, item.get("must_include", [])),
                # Over-abstention guard: on answerable questions this should be ~0.
                "false_abstention": 1.0 if _is_abstention(ans.text) else 0.0,
                "latency_s": latency,
                "backend": ans.backend,
                "area": item.get("area", ""),
                "split": item.get("split", ""),
                "answer": ans.text,
                "citations": ans.citations,
            }
        )
    return results


def evaluate_abstention(pipeline: RagPipeline, dataset: list[dict], k: int) -> list[dict]:
    """Out-of-scope questions: the system should decline, not fabricate an answer."""
    results = []
    for item in dataset:
        ans = pipeline.answer(item["question"], top_k=k)
        results.append(
            {
                "id": item["id"],
                "abstained": 1.0 if _is_abstention(ans.text) else 0.0,
                "top_score": ans.retrieved[0].score if ans.retrieved else 0.0,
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
