import pytest

from evaluation_lab import evaluate, ranking_metrics
from rag_lab import Document, checked_answer
from evaluation_lab import review_live


def test_live_review_cannot_score_different_outputs():
    with pytest.raises(ValueError, match="different model outputs"):
        review_live({"cases": []}, {"cases_sha256": "wrong"})


def test_recorded_live_answers_fail_support_gate():
    import json
    from pathlib import Path

    report = json.loads(Path("/evidence/live-evaluation.json").read_text())
    labels = json.loads(Path("/evidence/live-claim-review.json").read_text())
    result = review_live(report, labels)
    assert report["generated_answers"] == 6
    assert result["reviewed_claims"] == 8
    assert result["claim_support"] == 0.75
    assert result["gate_passed"] is False


def test_metric_arithmetic_and_regression():
    perfect = ranking_metrics(["AUTH", "CACHE"], ["AUTH", "CACHE"])
    assert perfect["recall_at_3"] == perfect["ndcg_at_3"] == 1
    assert perfect["precision_at_3"] == pytest.approx(2 / 3)
    assert ranking_metrics(["unrelated", "AUTH"], ["AUTH"])["reciprocal_rank"] == 0.5
    assert ranking_metrics(["unrelated"], ["AUTH"])["recall_at_3"] == 0


def test_labelled_retrieval_and_abstention():
    report = evaluate()
    assert report["queries"] == 12
    assert report["metrics"]["recall_at_3"] >= 0.9
    assert report["abstention_correct"] is True
    assert report["labelled_example_claim_support"] == 0.75
    assert report["claim_support_gate_passed"] is False


def test_valid_citation_does_not_establish_factual_support():
    document = Document(identifier="STREAM", content="Cancellation does not undo a committed side effect.")
    answer = checked_answer({"answer": "Cancellation reverses every write.", "citations": ["STREAM"]}, [document])
    assert answer.citations == ["STREAM"]