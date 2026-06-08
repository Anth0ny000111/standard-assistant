from __future__ import annotations

from copy import deepcopy


def build_runtime_config(
    base_config: dict,
    provider: str,
    api_key: str = "",
    api_base_url: str = "",
    api_llm_model: str = "",
    api_embedding_model: str = "",
    local_base_url: str = "",
    local_llm_model: str = "",
    local_embedding_model: str = "",
    embedding_provider: str = "api",
) -> dict:
    config = deepcopy(base_config)
    config["runtime"]["provider"] = provider
    config["runtime"]["embedding_provider"] = embedding_provider

    if provider == "api":
        config["secrets"]["api_key"] = api_key
        config["api"]["base_url"] = api_base_url
        config["api"]["llm_model"] = api_llm_model
        config["api"]["embedding_model"] = api_embedding_model
        if embedding_provider == "local":
            config["local"]["embedding_model"] = local_embedding_model
    else:
        config["local"]["llm_base_url"] = local_base_url
        config["local"]["llm_model"] = local_llm_model
        config["local"]["embedding_model"] = local_embedding_model

    return config
