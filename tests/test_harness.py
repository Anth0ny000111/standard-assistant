from standard_assistant.harness import AssistantHarness
from standard_assistant.llm.base import LLMProvider
from standard_assistant.types import RetrievedChunk


class FakeLLM(LLMProvider):
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        return "answer from fake llm"


class FakeRetriever:
    def list_source_files(self) -> list[str]:
        return ["TS_23_501.docx"]

    def retrieve(
        self,
        query: str,
        top_k: int,
        source_files: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                text="AMF is the Access and Mobility Management Function.",
                metadata={
                    "source_file": "TS_23_501.docx",
                    "section": "6.2.1",
                    "section_title": "AMF",
                    "page": 10,
                },
                distance=0.2,
            )
        ]


def test_harness_runs_pipeline_and_records_trace():
    llm = FakeLLM()
    config = {
        "runtime": {
            "provider": "api",
            "top_k": 3,
            "min_context_chars": 1,
        },
        "api": {
            "llm_model": "fake-model",
        },
        "paths": {
            "prompts_dir": "prompts",
        },
    }
    harness = AssistantHarness(
        config=config,
        llm=llm,
        retriever=FakeRetriever(),
    )

    run = harness.run("TS 23.501 clause 6.2.1 AMF 是什么？")

    assert run.result.answer == "answer from fake llm"
    assert llm.calls == 1
    assert run.metadata["provider"] == "api"
    assert run.metadata["model"] == "fake-model"
    assert run.llm_calls[0].provider == "api"
    assert run.llm_calls[0].model == "fake-model"
    assert run.llm_calls[0].response_chars == len("answer from fake llm")
    assert run.result.document_scope.mode == "selected"
    assert [step.name for step in run.trace] == [
        "classify",
        "route_documents",
        "retrieve",
        "verify_context",
        "generate_answer",
    ]
    retrieve_step = run.trace[2]
    assert "TS_23_501" in retrieve_step.inputs["query"]
    assert retrieve_step.outputs["chunks"][0]["section"] == "6.2.1"


def test_harness_retrieve_does_not_call_llm():
    llm = FakeLLM()
    config = {
        "runtime": {
            "provider": "api",
            "top_k": 3,
            "min_context_chars": 1,
        },
        "api": {
            "llm_model": "fake-model",
        },
        "paths": {
            "prompts_dir": "prompts",
        },
    }
    harness = AssistantHarness(
        config=config,
        llm=llm,
        retriever=FakeRetriever(),
    )

    retrieval = harness.retrieve("TS 23.501 clause 6.2.1 AMF 是什么？")

    assert llm.calls == 0
    assert retrieval.document_scope.mode == "selected"
    assert retrieval.chunks[0].metadata["section"] == "6.2.1"
    assert [step.name for step in retrieval.trace] == [
        "classify",
        "route_documents",
        "retrieve",
    ]
