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