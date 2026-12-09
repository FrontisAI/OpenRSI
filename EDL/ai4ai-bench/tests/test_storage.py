from __future__ import annotations

from pathlib import Path

from rsi.storage import is_generated_artifact_path, strip_generated_diffs


def test_generated_artifact_path_matches_nested_python_caches() -> None:
    assert is_generated_artifact_path("rsi_method/__pycache__/method.cpython-311.pyc")
    assert is_generated_artifact_path("nested/.pytest_cache/v/cache/nodeids")
    assert is_generated_artifact_path("rsi_method/helpers.pyc")
    assert not is_generated_artifact_path("rsi_method/method.py")


def test_strip_generated_diffs_removes_nested_cache_section(tmp_path: Path) -> None:
    patch = tmp_path / "candidate.patch"
    patch.write_text(
        "diff --git a/rsi_method/__pycache__/method.pyc b/rsi_method/__pycache__/method.pyc\n"
        "new file mode 100644\n"
        "diff --git a/rsi_method/method.py b/rsi_method/method.py\n"
        "--- a/rsi_method/method.py\n"
        "+++ b/rsi_method/method.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n",
        encoding="utf-8",
    )

    removed = strip_generated_diffs(patch)

    assert removed == ["rsi_method/__pycache__/method.pyc"]
    assert "__pycache__" not in patch.read_text(encoding="utf-8")
    assert "rsi_method/method.py" in patch.read_text(encoding="utf-8")
