from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    load_dotenv()
    path = Path(config_path)
    if not path.is_absolute():
        path = project_root() / path

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    config.setdefault("secrets", {})
    config["secrets"]["api_key"] = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY", "")
    config["api"]["base_url"] = os.getenv(
        "API_BASE_URL",
        config.get("api", {}).get("base_url", "https://api.openai.com/v1"),
    )
    config["local"]["llm_base_url"] = os.getenv(
        "LOCAL_LLM_BASE_URL",
        config.get("local", {}).get("llm_base_url", "http://localhost:11434"),
    )
    return config


def resolve_path(config: dict[str, Any], key: str) -> Path:
    raw_path = config["paths"][key]
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return project_root() / path
