"""Tests for the LLM-judge and judge/human agreement (offline, fake provider)."""

from __future__ import annotations

from evals.judge import LLMJudge, judge_answers, judge_vs_human


class _FakeProvider:
    name = "fake-judge"

    def __init__(self, reply):
        self._reply = reply

    def complete(self, system, user, max_tokens, temperature):
        return self._reply


def test_judge_parses_correct():
    assert LLMJudge(_FakeProvider("CORRECT")).score("q", "a", "ref") == 1.0
    assert LLMJudge(_FakeProvider("INCORRECT - missing detail")).score("q", "a", "ref") == 0.0


def test_judge_defaults_to_incorrect_on_garbage():
    assert LLMJudge(_FakeProvider("hmm not sure")).score("q", "a", "ref") == 0.0


def test_judge_survives_provider_error():
    class _Boom:
        name = "boom"

        def complete(self, *a):
            raise RuntimeError("down")

    assert LLMJudge(_Boom()).score("q", "a", "ref") == 0.0


def test_judge_answers_maps_by_id():
    answers = [{"id": "g01", "answer": "The FCA."}]
    gold = [{"id": "g01", "question": "Which body?", "gold_section_ids": ["FSMA 2000 s.1A"]}]
    corpus = {"FSMA 2000 s.1A": "The Financial Conduct Authority."}
    out = judge_answers(answers, gold, corpus, LLMJudge(_FakeProvider("CORRECT")))
    assert out == [{"id": "g01", "judge_correct": 1.0}]


def test_judge_vs_human_agreement():
    judged = [{"id": "a", "judge_correct": 1.0}, {"id": "b", "judge_correct": 0.0},
              {"id": "c", "judge_correct": 1.0}]
    labels = [{"id": "a", "label": "correct"}, {"id": "b", "label": "correct"},
              {"id": "c", "label": "correct"}]
    res = judge_vs_human(judged, labels)
    assert res["n"] == 3
    assert abs(res["agreement"] - 2 / 3) < 1e-9
