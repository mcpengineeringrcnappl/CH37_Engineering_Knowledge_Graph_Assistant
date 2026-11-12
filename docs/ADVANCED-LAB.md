##### Actual-output evaluation and memory lifecycle {#live-evaluation-memory}

The separate hand-authored claims in the labelled regression exercise are not scores of model answers. The new eight-question held-out run in `docs/live-evaluation.json` actually invoked qwen2.5:0.5b through Ollama 0.12.11 after MCP retrieval. It produced six answers and skipped generation for two no-evidence questions. The report records the model digest, corpus fingerprint, retrieved identifiers, timings and unedited outputs. These synthetic cases span authorization, replay, cancellation, recovery, grounding and denied/unknown evidence; they are not a representative enterprise population.

Six answerable cases had recall@3, nDCG@3 and reciprocal rank 1.0. Mean precision@3 was 7/18 (0.3889), using a fixed denominator of three. Both abstentions were correct. Nevertheless, source comparison found only six of eight reviewed claims supported: 0.75, below the 0.95 gate. The two false claims asserted that discovery could bypass authorization and that a valid citation could establish factual support. Those are model failures, not instructions to follow. Their cited identifiers were valid, demonstrating why citation membership cannot validate truth.

`docs/live-claim-review.json` contains exact claim excerpts and reasoning, bound to a hash of these outputs. The review is AI-assisted editorial comparison; independent human agreement and claim-completeness review remain required. Short answers and irrelevant extra citations are additional quality limitations. Do not tune on these eight outputs and then reuse them as an untouched test set. A follow-up needs new held-out questions, a stronger candidate model and separately assessed correctness, completeness, citation relevance and latency.

```sh
docker compose -f compose.lab.yaml up -d --wait model
docker compose -f compose.lab.yaml run --no-deps --rm lab python /project/backend/evaluation_lab.py --live --output /evidence/live-candidate.json
docker compose -f compose.lab.yaml run --no-deps --rm lab python /project/backend/evaluation_lab.py --review-report /evidence/live-evaluation.json --review-labels /evidence/live-claim-review.json --output /evidence/live-support-summary.json
docker compose -f compose.lab.yaml run --no-deps --rm lab python -m pytest -q /project/backend/test_rag_lab.py /project/backend/test_evaluation_lab.py -p no:cacheprovider -o asyncio_default_fixture_loop_scope=function
docker compose -f compose.lab.yaml run --no-deps --rm lab python /project/backend/memory_lab.py
```

Download the model through the retrieval extension instructions below if it is absent. Never disable TLS to bypass a registry certificate error. The candidate command intentionally writes a separate file: old claim labels must fail against changed outputs. Eleven deterministic tests pass, including the assertion that the recorded quality gate fails. Passing the test runner does not mean the model meets that gate.

**Memory build exercise:** inspect `MemoryStore.change`, `recall` and `cached` in `backend/memory_lab.py`. Store EUR 100/day at version 1, materialize context, correct to EUR 120/day at version 2, and verify the old context disappears before recall. Delete at version 3; both recall and cached context must be empty. Reopen SQLite and check that the tombstone remains and a stale version-0 write cannot resurrect the fact. A second workspace must not read the first workspace's memory.

The read/cache transaction and correction/delete transaction use `BEGIN IMMEDIATE`, preventing an old recall from repopulating context after invalidation. The trusted constructor binds workspace; this is not an authentication mechanism exposed to model arguments. Audit retains identifier/version/action, not deleted fact text. Deletion is logical within this database and derived-context table, not secure erasure of SQLite free pages, backups, logs, replicas, previously disclosed context or model weights. A production erasure plan must inventory and verify those stores separately.

##### Retrieval-to-generation extension {#advanced-lab-37}

The base graph exercise is not a complete RAG pipeline. The [edition lab pack](#edition-lab-pack) adds SQLite FTS5 retrieval → MCP tool result → bounded prompt context → local-model generation → structured answer and citation checks. Apply the pack to the matching pinned checkout first.

**Read:** `backend/rag_lab.py`, `backend/test_rag_lab.py`, and `compose.lab.yaml`. SQLite supplies lexical retrieval, not vector similarity. The official SDK supplies MCP, LangChain formats the prompt, and Ollama runs `qwen2.5:0.5b` locally. No paid model key is needed. Allow several gigabytes of disk space, additional model memory, and download time; inference speed depends on your machine.

The corpus contains two authorized training documents and one other-workspace sentinel. Workspace filtering happens in the retrieval query before any content reaches the model. Prompt instructions are not the access control.

```sh
docker compose build backend
docker compose -f compose.lab.yaml run --rm --no-deps lab python -m pytest -q \
  -p no:cacheprovider -o asyncio_default_fixture_loop_scope=function \
  /project/backend/test_rag_lab.py
docker compose -f compose.lab.yaml run --rm lab
docker compose -f compose.lab.yaml run --rm lab \
  python /project/backend/rag_lab.py --question "ORCHID-731"
```

**Expected behavior:** The default authorization question retrieves `MCP-101`. A successful generated answer must cite only retrieved identifiers; wording is not a golden string. The sentinel query returns no authorized evidence, empty citations, and `generated: false`, without sending another workspace's text to the model.

**Deterministic evidence:** Four tests cover source-bearing retrieval, workspace filtering, unsupported-citation rejection, and input bounds. All passed during extension verification without downloading a model. Those tests alone do not establish a successful live generation run; check the edition verification record and reproduce the model command separately.

**Live evidence:** The recorded run in `docs/rag-evidence.json` retrieved `MCP-101` and `MCP-102`, generated an answer with `qwen2.5:0.5b`, and returned citations belonging to that context. The answer stated that the server enforces authorization for each actor, workspace, action, and resource, and discovery does not grant permission. The other-workspace sentinel returned no evidence and `generated: false`. This is one observed run, not a general accuracy score.

**Networks with private certificate authorities:** The initial model download in the verification environment failed with `x509: certificate signed by unknown authority`. An explicitly mounted public CA bundle resolved it while retaining TLS verification. Obtain an approved PEM bundle from your administrator, keep it outside the repository, and add the optional override when starting the model:

```sh
RAG_CA_BUNDLE=/absolute/path/to/approved-ca.pem \
  docker compose -f compose.lab.yaml -f compose.trust.yaml run --rm lab
```

Use the same override for subsequent commands that start or recreate dependencies. The pack contains the override configuration, not machine certificates, private keys, or credentials. Do not bypass certificate checks.

**Change and explain:** Add one synthetic training document with a unique identifier and query its distinctive term. Then add a same-term document in the other workspace and verify that it never enters context. Citation membership proves only that identifiers belong to retrieved context, not that every generated claim is supported: read the cited passages.

**Limits and troubleshooting:** Fixed identity, a tiny corpus, lexical ranking, and a small model do not qualify enterprise RAG. On download failure, preserve model data and report the actual error; do not disable TLS or install a host fallback. `docker compose -f compose.lab.yaml stop` preserves the model volume. No model port is published to the host.

##### Labelled retrieval regression exercise

Read `backend/evaluation_cases.json`, `backend/evaluation_lab.py`, and `backend/test_evaluation_lab.py`. The benchmark uses 12 hand-authored queries and a separate fixture corpus; it is not a representative enterprise dataset or a score of live model answers.

```sh
docker compose -f compose.lab.yaml run --rm --no-deps lab python /project/backend/evaluation_lab.py
docker compose -f compose.lab.yaml run --rm --no-deps lab python -m pytest -q -p no:cacheprovider -o asyncio_default_fixture_loop_scope=function /project/backend/test_rag_lab.py /project/backend/test_evaluation_lab.py
```

Inspect recall@3, precision@3, nDCG@3, reciprocal rank, and correct abstention separately. Precision uses a fixed denominator of three even when fewer results are returned. A forbidden workspace identifier must never enter results. The claim-support score uses author-labelled example claims, not automatic factual verification. Its 0.95 gate is deliberately able to fail; a failed gate should lead to examining unsupported claims, not relabelling them to make the score green. Seven combined deterministic tests passed. No model download is needed for this benchmark.