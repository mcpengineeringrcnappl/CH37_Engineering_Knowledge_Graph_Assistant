"""A small labelled regression benchmark, not an enterprise accuracy estimate."""

import json
import math
from pathlib import Path
from statistics import mean

from rag_lab import retrieve


def ranking_metrics(retrieved, relevant, cutoff=3):
    if not relevant:
        return {"abstention_correct": not retrieved}
    hits = [identifier in set(relevant) for identifier in retrieved[:cutoff]]
    discounted = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(cutoff, len(relevant))))
    first = next((1 / (rank + 1) for rank, hit in enumerate(hits) if hit), 0)
    return {"recall_at_3": sum(hits) / len(relevant), "precision_at_3": sum(hits) / cutoff,
            "ndcg_at_3": discounted / ideal, "reciprocal_rank": first}


def evaluate():
    fixture = json.loads(Path(__file__).with_name("evaluation_cases.json").read_text())
    cases = []
    for case in fixture["queries"]:
        identifiers = [document.identifier for document in retrieve(case["question"], fixture["documents"]).documents]
        if "OTHER" in identifiers:
            raise ValueError("Cross-workspace retrieval leakage")
        cases.append({**case, "retrieved": identifiers, **ranking_metrics(identifiers, case["relevant"])})
    scored = [case for case in cases if case["relevant"]]
    scores = {name: mean(case[name] for case in scored) for name in ("recall_at_3", "precision_at_3", "ndcg_at_3", "reciprocal_rank")}
    support = mean(case["supported"] for case in fixture["labelled_claims"])
    return {"dataset": "12 hand-authored regression queries; not a representative population", "queries": len(cases),
            "metrics": scores, "abstention_correct": all(case["abstention_correct"] for case in cases if not case["relevant"]),
            "labelled_example_claim_support": support, "claim_support_gate_passed": support >= 0.95,
            "claim_labels_origin": "Author-supplied examples, not scores of live model outputs", "cases": cases}


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))