"""Configuration helpers for an Operation-independent AIRA-Evo Search Brain client."""

from __future__ import annotations

import os
from collections.abc import MutableMapping
from typing import Any

from dojo.config_dataclasses.client.base import ClientConfig


def build_search_brain_client_config(
    default_client: ClientConfig,
    payload: dict[str, Any] | None,
    *,
    environ: MutableMapping[str, str] | None = None,
) -> ClientConfig:
    """Build the Brain client and map a named secret into LiteLLM's model key slot."""

    config = dict(payload or {})
    if not config:
        return default_client
    environment = os.environ if environ is None else environ
    model_id = str(config.get("model_id") or default_client.model_id)
    source_key_name = str(config.get("api_key_env") or "").strip()
    target_key_name = "PRIMARY_KEY_" + model_id.replace("-", "_").upper()
    if (
        source_key_name
        and environment.get(source_key_name)
        and not environment.get(target_key_name)
    ):
        environment[target_key_name] = environment[source_key_name]
    return ClientConfig(
        api=str(config.get("api") or default_client.api),
        model_id=model_id,
        base_url=str(config.get("base_url") or default_client.base_url),
        use_azure_client=bool(
            config.get("use_azure_client", default_client.use_azure_client)
        ),
        provider=str(config.get("provider") or default_client.provider),
    )
