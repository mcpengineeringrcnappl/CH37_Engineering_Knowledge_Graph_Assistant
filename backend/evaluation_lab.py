"""A small labelled regression benchmark, not an enterprise accuracy estimate."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import httpx

from rag_lab import answer_question, retrieve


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


async def evaluate_live():
    path = Path(__file__).with_name("evaluation_cases.json")
    fixture = json.loads(path.read_text())
    async with httpx.AsyncClient(timeout=15) as client:
        response = await client.get(os.environ.get("MODEL_URL", "http://model:11434") + "/api/tags")
        response.raise_for_status()
        models = response.json()["models"]
    cases = []
    for case in fixture["held_out_queries"]:
        started = time.monotonic()
        try:
            answer = await answer_question(case["question"], path)
            metrics = ranking_metrics(answer.get("retrieved_ids", []), case["relevant"])
            cases.append({**case, "output": answer, "retrieval": metrics, "seconds": round(time.monotonic() - started, 3)})
        except (ValueError, httpx.HTTPError) as error:
            cases.append({**case, "error": type(error).__name__, "seconds": round(time.monotonic() - started, 3)})
    return {"recorded_at": datetime.now(timezone.utc).isoformat(),
            "dataset": "Eight author-held-out synthetic questions; no tuning on these outputs; not an enterprise population estimate",
            "fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "model_inventory": models, "cases": cases,
            "generated_answers": sum(case.get("output", {}).get("generated", False) for case in cases),
            "failures": sum("error" in case for case in cases),
            "factual_support": "Requires source-grounded claim review of these actual outputs, not citation membership"}


def review_live(report, review):
    fingerprint = hashlib.sha256(json.dumps(report["cases"], sort_keys=True).encode()).hexdigest()
    if review["cases_sha256"] != fingerprint:
        raise ValueError("Claim review belongs to different model outputs")
    if len(review["cases"]) != len(report["cases"]):
        raise ValueError("Every held-out case requires review")
    claims = []
    for case, assessment in zip(report["cases"], review["cases"]):
        if assessment["question"] != case["question"]:
            raise ValueError("Claim review order changed")
        if "error" in case:
            continue
        if case["output"]["generated"] and not assessment["claims"]:
            raise ValueError("A generated answer cannot be omitted from claim review")
        for claim in assessment["claims"]:
            if claim["text"] not in case["output"]["answer"] or not isinstance(claim["supported"], bool):
                raise ValueError("Reviewed claim does not match generated answer")
            claims.append(claim["supported"])
    support = mean(claims) if claims else 0
    return {"reviewer": review["reviewer"], "reviewed_claims": len(claims), "claim_support": support,
            "support_gate": 0.95, "gate_passed": support >= 0.95 and report["failures"] == 0,
            "limitations": "Author-labelled, small synthetic sample; human completeness and independent agreement remain review gates"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--review-report", type=Path)
    parser.add_argument("--review-labels", type=Path)
    arguments = parser.parse_args()
    if arguments.review_report:
        if arguments.review_labels is None:
            parser.error("--review-report requires --review-labels")
        report = review_live(json.loads(arguments.review_report.read_text()), json.loads(arguments.review_labels.read_text()))
    else:
        report = asyncio.run(evaluate_live()) if arguments.live else evaluate()
    encoded = json.dumps(report, indent=2) + "\n"
    if arguments.output:
        arguments.output.write_text(encoded)
    else:
        print(encoded)