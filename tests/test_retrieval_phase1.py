from standard_assistant.nodes.retriever_node import build_retrieval_query
from standard_assistant.rag.retriever import _rank_chunks
from standard_assistant.types import QuestionType, RetrievedChunk


def test_retrieval_query_adds_standard_aliases_and_section_hints():
    query = build_retrieval_query("What does TS 23.501 clause 6.2.1 say about AMF?", QuestionType.SECTION_LOOKUP)

    assert "TS 23.501" in query
    assert "TS_23_501" in query
    assert "23501" in query
    assert "section 6.2.1" in query
    assert "clause 6.2.1" in query


def test_rank_chunks_uses_metadata_lexical_signal_after_vector_recall():
    chunks = [
        RetrievedChunk(
            text="Generic system architecture text.",
            metadata={"section": "5.1", "section_title": "Overview"},
            distance=0.10,
        ),
        RetrievedChunk(
            text="The Access and Mobility Management Function handles AMF procedures.",
            metadata={"section": "6.2.1", "section_title": "AMF"},
            distance=0.30,
        ),
    ]

    ranked = _rank_chunks("AMF section 6.2.1", chunks, top_k=1)

    assert ranked[0].metadata["section"] == "6.2.1"
