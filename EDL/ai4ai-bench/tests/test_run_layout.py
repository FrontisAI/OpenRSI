"""Runtime initialization, in-place resume and public stage views."""
from types import SimpleNamespace

from rsi.run_layout import initialize_runtime, public_root, runtime_root
from rsi.stage_views import GLOBAL_FILES, refresh_stage_views


def write(path, content="scientific source"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def test_new_run_and_resume_use_the_same_runtime(tmp_path):
    public = tmp_path / "search"
    private = initialize_runtime(public, resume=False)
    write(private / "state.json", "{}")
    assert private == public / ".runtime"
    assert runtime_root(public) == runtime_root(private) == private
    assert initialize_runtime(public, resume=True) == private
    assert initialize_runtime(private, resume=True) == private
    assert public_root(private) == public


def test_resume_finds_state_stored_at_search_root(tmp_path):
    write(tmp_path / "state.json", "{}")
    assert initialize_runtime(tmp_path, resume=True) == tmp_path
    assert runtime_root(tmp_path) == tmp_path
    assert not (tmp_path / ".runtime").exists()


def test_real_controller_constructor_uses_private_runtime_and_public_return(tmp_path, monkeypatch):
    from rsi.search import SearchController
    import rsi.search as search
    spec = SimpleNamespace(name="ddpo_sd15_aesthetic", resolve_assets=lambda p: p,
                           contract=lambda p: {"image": "test-image"}, task_dir=lambda p: p)
    monkeypatch.setattr(search, "build_runtime_overlay", lambda *a: SimpleNamespace())
    controller = SearchController(spec=spec, ai4ai_root=tmp_path,
        assets=tmp_path, run_root=tmp_path / "runs", gpu=0, model="test", effort="max",
        budget=14400, source_check="warn", image_check="warn", hardware_check="warn")
    assert controller.baseline_cache_path == tmp_path / "runs/baseline-cache.json"
    assert controller.run_root == controller.public_root / ".runtime"
    assert controller.state_path == controller.run_root / "state.json"
    assert controller.nodes_dir == controller.run_root / "nodes"
    controller.save_state({"elapsed_seconds": 0, "nodes": []})
    assert (controller.public_root / ".runtime/state.json").exists()
    assert not (controller.public_root / "state.json").exists()


def test_new_layout_stage_materials_resolve_to_real_private_mounts(tmp_path):
    private = initialize_runtime(tmp_path, resume=False)
    for name in GLOBAL_FILES:
        write(private / "history" / name, "{}")
    write(private / "nodes/node-001/instruction.md", "injected prompt")
    state = {"nodes": [{"node_id": 1, "attempts": []}]}
    refresh_stage_views(private, state)
    assert (tmp_path / "meta.json").samefile(private / "history/meta.json")
    assert (tmp_path / "node-001/implement/history").samefile(private / "history")
    assert (tmp_path / "node-001/implement/prompt.md").read_text() == "injected prompt"
    assert not (tmp_path / "nodes").exists()
