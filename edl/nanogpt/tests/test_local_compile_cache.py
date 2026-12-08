"""Compiler cache locality must not weaken training sandbox permissions."""
from nanorsi import sandbox
import ast
import math
from nanorsi.executor import apply_edits
from nanorsi.protocol import validate_code
from tests.oec_fixtures import BASELINE


def test_cache_is_private_tmpfs_and_logs_remain_persistent(tmp_path, monkeypatch):
    monkeypatch.setattr("nanorsi.sandbox.shutil.which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(sandbox, 'own_tree', lambda path: None)
    output = tmp_path / 'evaluation'
    argv = sandbox.namespace(tmp_path, tmp_path / 'source', gpu=True, writable=False, output=output)
    assert argv[argv.index('/cache') - 1] == '--tmpfs'
    assert str(output / 'cache') not in argv
    assert not (output / 'cache').exists()
    assert argv[argv.index(str(output / 'logs')) - 1] == '--bind'
    assert argv[argv.index(str(tmp_path / 'source')) - 1] == '--ro-bind'
    assert '--unshare-net' in argv
    assert 'TRITON_CACHE_DIR' in argv and '/cache/triton' in argv
    assert 'TORCHINDUCTOR_CACHE_DIR' in argv and '/cache/inductor' in argv


def test_cosine_schedule_accepts_scalar_progress_and_preserves_frozen_code(tmp_path):
    code = apply_edits(BASELINE.read_text(), [{
        'old': '            eta = (1 - progress) / cooldown_frac',
        'new': '            import math\n'
               '            eta = 0.5 * (1 + math.cos(math.pi * (progress - 0.3) / 0.7))',
    }])
    candidate = tmp_path / 'candidate.py'
    candidate.write_text(code)
    assert validate_code(candidate, BASELINE)['train_steps'] == 3290
    function = next(n for n in ast.walk(ast.parse(code))
                    if isinstance(n, ast.FunctionDef) and n.name == 'set_hparams')
    group = {'initial_lr': 1.0}
    opt = type('OptimizerStub', (), {'param_groups': [group]})()
    context = {'train_steps': 3290, 'optimizers': [opt]}
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<actual-cosine-schedule>', 'exec'), context)
    for step in range(3290):
        context['set_hparams'](step)
        progress = step / 3290
        expected = 1.0 if progress < 0.3 else 0.5 * (1 + math.cos(math.pi * (progress - 0.3) / 0.7))
        assert math.isfinite(group['lr']) and 0 <= group['lr'] <= 1
        assert math.isclose(group['lr'], expected, abs_tol=1e-12)
