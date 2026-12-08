"""Unit-test source isolation; real Docker reconstruction is tested explicitly."""
import pytest


@pytest.fixture(autouse=True)
def isolate_bare_controller_archives(monkeypatch):
    from rsi import history_library
    real = history_library._package_source
    def source(controller, state, owner, target):
        if hasattr(controller, "runtime_overlay") and hasattr(controller, "image"):
            return real(controller, state, owner, target)
        target.mkdir(parents=True, exist_ok=True)
        (target / "unit-fixture.py").write_text("# fake image source; no training measurement\n")
        return {"available": True, "test_fixture": True}
    monkeypatch.setattr(history_library, "_package_source", source)
