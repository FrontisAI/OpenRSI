"""Inspect a synthetic Model Soup search with the AI4AI-Bench history builder."""

from rsi.oec.history import build_history


def main():
    # Two experiments branch from the same baseline. A third tries to refine the best.
    trials = [(1, 0, 0.75), (2, 0, 0.6875), (3, 1, None)]
    nodes = []
    for node_id, parent_id, accuracy in trials:
        node = {
            "node_id": node_id,
            "parent_ids": [parent_id],
            "mode": "improve",
            "status": "complete",
            "implementation_executed": True,
            "valid": accuracy is not None,
            "metric": accuracy,
        }
        if accuracy is None:
            node.update(failure_stage="evaluation", errors=["No predictions produced"])
        nodes.append(node)

    state = {
        "baseline": {"status": "complete", "valid": True, "metric": 0.625},
        "nodes": nodes,
    }
    history = build_history(state, "model_soup_clip_imagenetv2", direction="max")
    print("node  parent  accuracy  outcome     new best")
    for record in history["records"]:
        parent = record["primary_node"]
        score = record["score"]
        print(
            f"{record['node_id']:>4}  {str(parent if parent is not None else '-'):>6}  "
            f"{str(score if score is not None else '-'):>8}  {record['outcome']:<10}  "
            f"{'yes' if record['refreshed_best'] else 'no'}"
        )


if __name__ == "__main__":
    main()
