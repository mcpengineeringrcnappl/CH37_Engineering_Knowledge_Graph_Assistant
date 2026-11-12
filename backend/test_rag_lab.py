from memory_lab import MemoryStore, exercise


def test_memory_correction_and_deletion_invalidate_derived_context():
    result = exercise()
    assert result["before"]["version"] == 1
    assert result["corrected"] == {"version": 2, "content": "Budget is EUR 120 per day."}
    assert result["correction_invalidated_context"]
    assert result["deleted_from_recall"] and result["deleted_from_context"]


def test_memory_scope_stale_write_and_reopen(tmp_path):
    path = tmp_path / "memory.sqlite"
    training = MemoryStore(path, "training")
    other = MemoryStore(path, "other")
    try:
        training.change("budget", "Old budget", 0)
        assert other.recall("budget") is None
        training.change("budget", "Corrected budget", 1)
        with pytest.raises(ValueError, match="Stale"):
            training.change("budget", "Overwrite with stale data", 1)
        training.change("budget", None, 2)
        with pytest.raises(ValueError, match="Stale"):
            training.change("budget", "Resurrect old data", 0)
    finally:
        training.close()
        other.close()
    reopened = MemoryStore(path, "training")
    try:
        assert reopened.recall("budget") is None
        assert reopened.cached("budget") is None
        assert reopened.database.execute("SELECT content FROM memory").fetchall() == [(None,)]
        assert reopened.database.execute("SELECT action FROM audit ORDER BY version").fetchall() == [("correct",), ("correct",), ("delete",)]
    finally:
        reopened.close()
import pytest

from rag_lab import checked_answer, retrieve


def test_retrieval_returns_source_bearing_context():
    result = retrieve("MCP authorization")
    assert "MCP-101" in {document.identifier for document in result.documents}
    assert all(document.content for document in result.documents)


def test_other_workspace_is_filtered_before_generation():
    assert retrieve("ORCHID-731").documents == []


def test_citation_must_belong_to_retrieved_context():
    documents = retrieve("MCP authorization").documents
    with pytest.raises(ValueError, match="outside the retrieved context"):
        checked_answer({"answer": "Unsupported claim", "citations": ["OTHER-001"]}, documents)
    assert checked_answer({"answer": "The server enforces authorization.", "citations": ["MCP-101"]}, documents)


def test_empty_or_oversized_questions_are_rejected():
    for question in ["", "MCP" * 200]:
        with pytest.raises(ValueError):
            retrieve(question)