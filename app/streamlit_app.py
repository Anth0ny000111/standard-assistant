from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.session_store import ChatSession, create_session, title_from_question
from app.ui_config import build_runtime_config
from standard_assistant.agent import StandardAssistantAgent
from standard_assistant.config import load_config
from standard_assistant.main import ingest_with_config


st.set_page_config(page_title="Standard Assistant", page_icon="SA", layout="wide")


def init_state() -> None:
    if "configured" not in st.session_state:
        st.session_state.configured = False
    if "runtime_config" not in st.session_state:
        st.session_state.runtime_config = None
    if "sessions" not in st.session_state:
        first = create_session()
        st.session_state.sessions = {first.session_id: first}
        st.session_state.current_session_id = first.session_id


def get_current_session() -> ChatSession:
    return st.session_state.sessions[st.session_state.current_session_id]


def render_setup(base_config: dict) -> None:
    st.title("Standard Assistant")
    st.caption("配置模型接入后进入 3GPP 标准问答 Demo。")

    provider_label = st.radio(
        "模型接入方式",
        ["API 接入", "本地模型"],
        horizontal=True,
    )

    if provider_label == "API 接入":
        with st.form("api_setup"):
            st.subheader("API 接入")
            api_base_url = st.text_input(
                "API Base URL",
                value=base_config["api"].get("base_url", "https://api.openai.com/v1"),
                help="支持 OpenAI-compatible /v1/chat/completions 接口。",
            )
            api_key = st.text_input("API Key", type="password")
            api_llm_model = st.text_input(
                "对话模型",
                value=base_config["api"].get("llm_model", "gpt-5-nano"),
            )
            embedding_provider_label = st.selectbox(
                "Embedding 接入",
                ["API Embedding", "本地 Embedding"],
                help="如果你的 API 不支持 /v1/embeddings，选择本地 Embedding。",
            )
            api_embedding_model = st.text_input(
                "API Embedding 模型",
                value=base_config["api"].get("embedding_model", "text-embedding-3-small"),
                disabled=embedding_provider_label == "本地 Embedding",
            )
            local_embedding_model = st.text_input(
                "本地 Embedding 模型",
                value=base_config["local"].get(
                    "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
                ),
                disabled=embedding_provider_label == "API Embedding",
            )
            submitted = st.form_submit_button("保存配置并进入聊天")
            if submitted:
                if not api_key:
                    st.error("API Key 不能为空。")
                    return
                st.session_state.runtime_config = build_runtime_config(
                    base_config=base_config,
                    provider="api",
                    api_key=api_key,
                    api_base_url=api_base_url,
                    api_llm_model=api_llm_model,
                    api_embedding_model=api_embedding_model,
                    local_embedding_model=local_embedding_model,
                    embedding_provider="api"
                    if embedding_provider_label == "API Embedding"
                    else "local",
                )
                st.session_state.configured = True
                st.rerun()
    else:
        with st.form("local_setup"):
            st.subheader("本地模型")
            local_base_url = st.text_input(
                "Ollama Base URL",
                value=base_config["local"].get("llm_base_url", "http://localhost:11434"),
            )
            local_llm_model = st.text_input(
                "本地对话模型",
                value=base_config["local"].get("llm_model", "qwen2.5:7b"),
            )
            local_embedding_model = st.text_input(
                "本地 Embedding 模型",
                value=base_config["local"].get(
                    "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
                ),
            )
            submitted = st.form_submit_button("保存配置并进入聊天")
            if submitted:
                st.session_state.runtime_config = build_runtime_config(
                    base_config=base_config,
                    provider="local",
                    local_base_url=local_base_url,
                    local_llm_model=local_llm_model,
                    local_embedding_model=local_embedding_model,
                    embedding_provider="local",
                )
                st.session_state.configured = True
                st.rerun()


@st.cache_resource(show_spinner=False)
def build_agent(config: dict) -> StandardAssistantAgent:
    return StandardAssistantAgent(config)


def render_sidebar() -> None:
    with st.sidebar:
        st.header("会话")
        if st.button("新建会话", use_container_width=True):
            session = create_session()
            st.session_state.sessions[session.session_id] = session
            st.session_state.current_session_id = session.session_id
            st.rerun()

        for session_id, session in list(st.session_state.sessions.items()):
            selected = session_id == st.session_state.current_session_id
            label = session.title if session.title else "新会话"
            if st.button(label, key=f"session-{session_id}", use_container_width=True, type="primary" if selected else "secondary"):
                st.session_state.current_session_id = session_id
                st.rerun()

        st.divider()
        provider = st.session_state.runtime_config["runtime"]["provider"]
        st.caption(f"当前接入：{provider}")
        if st.button("重建知识库索引", use_container_width=True):
            with st.spinner("正在读取 data/raw 并重建向量索引..."):
                try:
                    count = ingest_with_config(st.session_state.runtime_config)
                    build_agent.clear()
                    st.success(f"索引完成：{count} 个片段")
                except Exception as exc:
                    st.error(f"索引失败：{exc}")
        if st.button("重新配置模型", use_container_width=True):
            st.session_state.configured = False
            st.session_state.runtime_config = None
            build_agent.clear()
            st.rerun()


def render_chat() -> None:
    render_sidebar()
    session = get_current_session()

    st.title("Standard Assistant")
    st.caption("3GPP TS 23.501 / TS 23.502 标准问答 Demo")

    for message in session.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("输入你的标准问题，可以继续追问当前会话")
    if not question:
        return

    if len(session.messages) == 0:
        session.title = title_from_question(question)

    session.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("正在检索标准并生成回答..."):
            try:
                agent = build_agent(st.session_state.runtime_config)
                result = agent.ask(question, history=session.messages[:-1])
                details = [
                    f"问题类型：`{result.question_type.value}`",
                    f"检索范围：`{result.document_scope.mode}`",
                    f"范围原因：{result.document_scope.reason}",
                ]
                if result.document_scope.source_files:
                    details.append("候选文件：" + ", ".join(result.document_scope.source_files))
                answer = result.answer
                if result.warnings:
                    answer += "\n\n**提示**\n" + "\n".join(
                        f"- {warning}" for warning in result.warnings
                    )
                answer += "\n\n**本轮检索信息**\n" + "\n".join(
                    f"- {detail}" for detail in details
                )
            except Exception as exc:
                answer = f"调用失败：`{exc}`"
            st.markdown(answer)
    session.messages.append({"role": "assistant", "content": answer})


def main() -> None:
    init_state()
    base_config = load_config(PROJECT_ROOT / "config.yaml")
    if not st.session_state.configured:
        render_setup(base_config)
    else:
        render_chat()


if __name__ == "__main__":
    main()
