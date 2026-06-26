from standard_assistant.rag.chunker import chunk_pages
from standard_assistant.types import DocumentPage


def test_chunks_follow_detected_sections():
    pages = [
        DocumentPage(
            page_number=1,
            text=(
                "1 Scope\n"
                "This clause defines the scope.\n"
                "2 Architecture reference model\n"
                "AMF, SMF, and UPF are described here."
            ),
        )
    ]

    chunks = chunk_pages(
        pages=pages,
        document_id="TS_23_501",
        document_title="TS 23.501",
        source_file="TS_23_501.docx",
        release="18",
        version="18.0.0",
        chunk_size_chars=500,
        chunk_overlap_chars=50,
    )

    assert [chunk.metadata["section"] for chunk in chunks] == ["1", "2"]
    assert chunks[0].metadata["section_title"] == "Scope"
    assert chunks[1].metadata["section_title"] == "Architecture reference model"


def test_chunk_overlap_is_capped_to_prevent_stalling():
    pages = [
        DocumentPage(
            page_number=1,
            text="1 Scope\n" + "a" * 160,
        )
    ]

    chunks = chunk_pages(
        pages=pages,
        document_id="TS_23_501",
        document_title="TS 23.501",
        source_file="TS_23_501.docx",
        release="18",
        version="18.0.0",
        chunk_size_chars=80,
        chunk_overlap_chars=200,
    )

    assert len(chunks) > 1
    assert all(chunk.text for chunk in chunks)
