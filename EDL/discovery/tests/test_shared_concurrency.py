"""The launcher and its task subprocesses share a bounded pool of slots."""

import base64
import multiprocessing

from tts_search.airaevo_concurrency import (
    ENV_AUTHKEY,
    ENV_HOST,
    ENV_PORT,
    SharedConcurrencyServer,
    _SemaphoreManager,
)


def test_spawned_workers_share_limits(monkeypatch):
    # Use spawn even on Linux so the manager startup must survive serialization.
    original_init = _SemaphoreManager.__init__

    def spawn_manager(self, *args, **kwargs):
        return original_init(self, *args, ctx=multiprocessing.get_context("spawn"), **kwargs)

    monkeypatch.setattr(_SemaphoreManager, "__init__", spawn_manager)
    server = SharedConcurrencyServer(llm_concurrency=1, sandbox_concurrency=2)
    try:
        client = _SemaphoreManager(
            address=(server.env[ENV_HOST], int(server.env[ENV_PORT])),
            authkey=base64.urlsafe_b64decode(server.env[ENV_AUTHKEY]),
        )
        client.connect()
        first = client.get_llm_semaphore()
        second = client.get_llm_semaphore()
        assert first.acquire(False)
        assert not second.acquire(False)
        first.release()
        assert second.acquire(False)
        second.release()
    finally:
        server.shutdown()
