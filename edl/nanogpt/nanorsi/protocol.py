from __future__ import annotations

import ast
import difflib
import math
import re
import statistics
from pathlib import Path

from nanorsi.storage import digest

SEEDS = tuple(0xC0FFEE + i for i in range(8))
RECORD_BAR = 3.27859
SCREEN_BAR = RECORD_BAR
BASELINE_STEPS = 3290
OPTIMIZER_MARK = "########################################\n#              Optimizer               #\n########################################"
SETUP_MARK = "########################################\n#                Setup                 #\n########################################"
INIT_MARK = "    ########################################\n    #       Init & Optim Hyperparams       #\n    ########################################"
TRAIN_MARK = "    ########################################\n    #        Training and Validation       #\n    ########################################"
WANDB_START = "    # W&B run for this trial"
WANDB_END = "    # learning rate schedule:"


def regions(code):
    for marker in (OPTIMIZER_MARK, SETUP_MARK, INIT_MARK, TRAIN_MARK, WANDB_START, WANDB_END):
        if code.count(marker) != 1:
            raise ValueError("missing or duplicated frozen section marker")
    a, b = code.index(OPTIMIZER_MARK) + len(OPTIMIZER_MARK), code.index(SETUP_MARK)
    c, d = code.index(INIT_MARK) + len(INIT_MARK), code.index(TRAIN_MARK)
    w, z = code.index(WANDB_START), code.index(WANDB_END)
    if not a < b < c < w < z < d:
        raise ValueError("section order was changed")
    return [(a, b), (c, w), (z, d)]


def frozen_skeleton(code):
    cursor, out = 0, []
    for a, b in regions(code):
        out.extend([code[cursor:a], "\n<EDITABLE>\n"])
        cursor = b
    out.append(code[cursor:])
    return "".join(out)


def frozen_difference(code, reference):
    """Explain a frozen-text mismatch against a controller-owned reference."""
    try:
        if frozen_skeleton(code) == frozen_skeleton(reference):
            return None
        def blocks(text):
            start = 0
            result = []
            for a, b in regions(text):
                result.append(text[start:a])
                start = b
            return result + [text[start:]]
        for expected, actual in zip(blocks(reference), blocks(code)):
            if expected != actual:
                diff = ''.join(difflib.unified_diff(
                    expected.splitlines(True), actual.splitlines(True),
                    fromfile='trusted frozen text', tofile='candidate frozen text', n=1))
                return ('frozen architecture/data/setup/seed/train/validation/logging was modified. '
                        'Restore the trusted frozen text exactly; supporting imports must stay '
                        'inside an editable region (for example inside set_hparams).\n' + diff[:2000])
    except ValueError as error:
        return 'frozen section markers are invalid: ' + str(error)
    return 'frozen text differs from the trusted reference'


def validate_code(path, baseline):
    code = Path(path).read_text()
    original = Path(baseline).read_text()
    difference = frozen_difference(code, original)
    if difference:
        raise ValueError(difference)
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        raise ValueError(f"candidate Python syntax error at line {error.lineno}: {error.msg}") from error
    bounds = [(code[:a].count("\n") + 1, code[:b].count("\n") + 1) for a, b in regions(code)]
    editable = lambda item: hasattr(item, "lineno") and any(a <= item.lineno < b for a, b in bounds)
    protected = {"seed", "trial_idx", "num_trials", "val_loss", "val_inputs", "val_targets", "val_tokens", "batch_size", "mbs", "__builtins__", "globals", "locals", "sys", "os", "print0", "train_loader", "distributed_data_generator"}
    forbidden_calls = {"exec", "eval", "compile", "open", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "torch.manual_seed", "torch.cuda.manual_seed_all", "torch.load", "torch.save", "torch.autograd.grad"}
    steps = []
    for item in ast.walk(tree):
        if not editable(item):
            continue
        if isinstance(item, ast.Name) and item.id in protected:
            raise ValueError(f"editable region references protected name {item.id}")
        if isinstance(item, ast.Attribute) and isinstance(item.ctx, ast.Store) and ast.unparse(item.value) in {"torch", "F", "nn", "dist", "model"}:
            raise ValueError("cannot replace framework/model methods or infrastructure")
        if isinstance(item, (ast.Import, ast.ImportFrom)):
            modules = [x.name.split(".")[0] for x in item.names] if isinstance(item, ast.Import) else [str(item.module).split(".")[0]]
            if any(m not in {"math", "torch"} for m in modules):
                raise ValueError("optimizer must be self-contained; only math/torch imports allowed")
        if isinstance(item, ast.Call):
            name = ast.unparse(item.func)
            if name in forbidden_calls or name in {"print", "dist.init_process_group", "dist.destroy_process_group"} or name.endswith((".backward", ".forward", ".manual_seed", ".manual_seed_all")) or name == "model":
                raise ValueError(f"forbidden editable-region call {name}")
        if isinstance(item, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "train_steps" for t in item.targets):
            if not isinstance(item.value, ast.Constant) or type(item.value.value) is not int or item.value.value <= 0:
                raise ValueError("train_steps must be one positive literal integer")
            steps.append(item.value.value)
    if len(steps) != 1:
        raise ValueError("exactly one train_steps assignment required")
    return {"protocol_valid": True, "train_steps": steps[0], "code_sha256": digest(path), "static_audit": "frozen-text-and-editable-AST; semantic review separate"}


class NonfiniteLoss(ValueError):
    def __init__(self, seed, step, steps, token):
        self.diagnostic = {'kind': 'nonfinite_validation_loss', 'seed': seed,
                           'step': step, 'train_steps': steps, 'loss_token': token}
        super().__init__(f'nonfinite validation loss: seed={seed}, step={step}/{steps}, loss={token}')


def parse_log(text, steps, n, *, start=0):
    expected = list(SEEDS[start:n])
    trials, current, completed = [], None, False
    curve = []
    for line in text.splitlines():
        # Only runtime lines; the source preamble may contain arbitrary strings.
        seed = re.fullmatch(r"seed:(\d+)", line.strip())
        if seed:
            if current is not None and not completed:
                raise ValueError("previous seed did not complete")
            current, completed = int(seed[1]), False
            if len(trials)>=len(expected) or current!=expected[len(trials)]:
                raise ValueError('wrong or repeated canonical trial seed')
        match = re.fullmatch(r"step:(\d+)/(\d+) val_loss:(\S+) train_time:([\d.eE+\-]+)s step_avg:(\S+)ms", line.strip())
        if match:
            if current is None or int(match[2]) != steps:
                raise ValueError("wrong or missing trial seed/train_steps")
            loss = float(match[3])
            if not math.isfinite(loss):
                raise NonfiniteLoss(current, int(match[1]), steps, match[3])
            curve.append({"seed": current, "step": int(match[1]), "loss": loss, "training_seconds": float(match[4])})
            if int(match[1]) == steps:
                if completed:
                    raise ValueError("duplicate final result for seed")
                trials.append({"seed": current, "loss": loss, "training_seconds": float(match[4])})
                completed = True
    if [t["seed"] for t in trials] != expected or not completed:
        raise ValueError("incomplete or noncanonical seed set")
    losses = [t["loss"] for t in trials]
    return {"completed": True, "n": len(expected), "seeds": expected, "trials": trials, "loss_mean": statistics.mean(losses), "loss_std": statistics.stdev(losses) if len(losses) > 1 else None, "passes_record_bar": start == 0 and n == 8 and statistics.mean(losses) < RECORD_BAR, "curve": curve}


def automatic_verification(node, result, record_steps):
    """Compatibility-only: eight-seed evaluations are exclusively brain-requested."""
    return False


def require_eight_seed_candidate(node_id):
    if node_id == 0:
        raise ValueError("Baseline node 0 is the single-seed calibration reference and cannot request n=8")


def require_eight_seed_screen(node):
    """Same-code latest completed canonical n=1 is a prerequisite, never a trigger."""
    screens = [e for e in node.get("evaluations", [])
               if e.get("completed") is True and e.get("protocol_valid") is True
               and e.get("n") == 1 and e.get("seeds") == [SEEDS[0]]
               and e.get("code_sha256") == node.get("code_sha256")
               and e.get("train_steps") == node.get("train_steps")
               and e.get("revision") == node.get("revision")]
    loss = screens[-1].get("loss_mean") if screens else None
    if type(loss) not in (int, float) or not math.isfinite(loss) or loss >= RECORD_BAR:
        raise ValueError("n=8 requires the latest complete canonical n=1 for the SAME immutable code/revision/steps to have loss strictly <3.27859; equality does not qualify")
    return screens[-1]


def certify(result, code_sha256, steps, record_steps):
    return (result.get("completed") is True and result.get("protocol_valid") is True and result.get("n") == 8 and result.get("seeds") == list(SEEDS) and result.get("code_sha256") == code_sha256 and result.get("train_steps") == steps and result.get("passes_record_bar") is True and steps < record_steps)
