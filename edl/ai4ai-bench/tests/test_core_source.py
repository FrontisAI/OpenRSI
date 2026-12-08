"""Science source policy changes context, not candidate execution or cache keys."""

import pytest

from rsi.oec.prompt import WORKER_HANDOFF, JOINT_DRAFT_HANDOFF
from test_oec import plan
from test_search import bare_controller


@pytest.mark.parametrize("mode,parents", [("draft", [0]), ("improve", [3]), ("crossover", [3, 4])])
def test_worker_prompt_links_to_archived_science_and_permits_evidenced_intent_correction(tmp_path, mode, parents):
    c = bare_controller("model_soup_clip_imagenetv2", tmp_path)
    root = c.nodes_dir / "node-005"
    root.mkdir(parents=True)
    (root / "worker-logs").mkdir()
    tree = {"nodes": [{"node_id": 5, "action_plan": plan()}], "elapsed_seconds": 0}
    text = c.make_prompt(tree, mode, parents, root, {
        "started_unix": 0, "target_deadline_unix": 600, "hard_deadline_unix": 1200,
    }).read_text()
    assert "/history/nodes/" in text
    assert "are revisable from source facts" in text
    assert "do not change the research question" not in text
    assert "its source nodes and the fixed resource/data/evaluation contract are not" in text
    assert text.startswith("# RSI NODE TIME CARD")


def test_handoff_does_not_lock_false_scientific_assumptions():
    for prompt in (WORKER_HANDOFF, JOINT_DRAFT_HANDOFF):
        assert "source" in prompt.lower()
    assert "not possibly mistaken scientific assumptions" in WORKER_HANDOFF
    assert "correcting the assigned hypothesis" in JOINT_DRAFT_HANDOFF
