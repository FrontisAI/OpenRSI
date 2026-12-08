"""Work counts must not silently reuse zero-based artifact identifiers."""
from copy import deepcopy

import pytest

from rsi.runtime_observations import completed_work_receipt, latest_runtime_receipt
from rsi.node_reports import execution_facts


def receipt(index):
    return {'task': 'ddpo_sd15_aesthetic', 'primary_work_unit': 'sampling_epoch',
            'authoritative_progress': index, 'completed_units': index,
            'progress_source': '/out/method-work/native-run/checkpoint/training_metadata.json:selected_upstream_checkpoint',
            'counters': {'sampling_epoch': index}, 'process': {'elapsed_seconds': 500},
            'metrics': {'work_units': {'sampling_epoch': index},
                        'throughput': index / 500, 'throughput_unit': 'sampling_epoch_per_second'}}


@pytest.mark.parametrize('index,count', [(0, 1), (3, 4), (11, 12)])
def test_counts_and_throughput_agree_without_changing_checkpoint_identity(index, count):
    original = receipt(index)
    saved = deepcopy(original)
    corrected = completed_work_receipt(original)
    assert corrected['completed_units'] == count
    assert corrected['counters']['sampling_epoch'] == count
    assert corrected['metrics']['work_units']['sampling_epoch'] == count
    assert corrected['metrics']['throughput'] == count / 500
    assert corrected['authoritative_progress'] == index
    assert original == saved
    assert completed_work_receipt(corrected) == corrected
    owner = {'attempts': [{'runtime_receipt': original}]}
    assert execution_facts(owner)['completed_units'] == count
    assert latest_runtime_receipt(owner)['completed_units'] == count


@pytest.mark.parametrize('change', [
    {'task': 'digress_qm9_graph_diffusion'},
    {'task': 'dpo_preference_alignment', 'primary_work_unit': 'optimizer_step'},
    {'task': 'opd_math_1p5b'}, {'task': 'openunlearning_tofu_npo_llama3p2_1b'},
    {'task': 'ultrafeedback_bt_rm_rewardbench'}, {'task': 'model_soup_clip_imagenetv2'},
    {'task': 'owl_wanda_opt6p7b_70pct'},
    {'progress_source': '/native/summary.json:epochs_completed'},
    {'authoritative_progress': None}, {'authoritative_progress': float('inf')},
    {'authoritative_progress': True}, {'authoritative_progress': 1.5},
])
def test_only_proven_index_semantics_are_converted(change):
    value = receipt(11)
    value.update(change)
    assert completed_work_receipt(value) == value
