from standard_assistant.nodes.classifier import classify_question
from standard_assistant.types import QuestionType


def test_definition_question():
    assert classify_question("AMF 是什么？") == QuestionType.DEFINITION


def test_architecture_question():
    assert classify_question("AMF 和 SMF 的接口关系是什么？") == QuestionType.ARCHITECTURE


def test_section_lookup_question():
    assert classify_question("NSSF 在哪个章节？") == QuestionType.SECTION_LOOKUP


def test_comparison_question():
    assert classify_question("AMF 和 AUSF 的区别是什么？") == QuestionType.COMPARISON


def test_procedure_question():
    assert classify_question("注册流程有哪些步骤？") == QuestionType.PROCEDURE
