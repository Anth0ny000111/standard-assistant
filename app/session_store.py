from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from uuid import uuid4


@dataclass
class ChatSession:
    session_id: str
    title: str
    created_at: str
    messages: list[dict[str, str]] = field(default_factory=list)


def create_session(title: str = "新会话") -> ChatSession:
    return ChatSession(
        session_id=str(uuid4()),
        title=title,
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


def title_from_question(question: str) -> str:
    clean = " ".join(question.strip().split())
    if not clean:
        return "新会话"
    return clean[:24]
