from standard_assistant.nodes.document_router import select_document_scope


def test_selects_matching_standard_file():
    scope = select_document_scope(
        "TS 23.501 中 AMF 是什么？",
        ["TS_23_501.docx", "TS_23_502.docx"],
    )

    assert scope.mode == "selected"
    assert scope.source_files == ["TS_23_501.docx"]


def test_selects_23502_file():
    scope = select_document_scope(
        "TS 23.502 中注册流程是什么？",
        ["TS_23_501.docx", "TS_23_502.docx"],
    )

    assert scope.mode == "selected"
    assert scope.source_files == ["TS_23_502.docx"]


def test_uses_all_sources_when_question_has_no_document_hint():
    source_files = ["TS_23_501.docx", "TS_23_502.docx"]
    scope = select_document_scope("AMF 是什么？", source_files)

    assert scope.mode == "all"
    assert scope.source_files == source_files


def test_empty_source_list():
    scope = select_document_scope("AMF 是什么？", [])

    assert scope.mode == "none"
    assert scope.source_files == []
