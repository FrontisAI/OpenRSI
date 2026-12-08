from collections import defaultdict
from unittest.mock import patch

from nanorsi.research_index import add_cross_branch_controls, single_literal_signatures


def node(i, steps=3250, size=1, valid=True):
    return {'node_id': i, 'protocol_valid': valid, 'test_evidence': {
        size: {'train_steps': steps, 'seeds': list(range(size)),
               'finished_at': f'2026-10-14T00:{i:02d}:00+00:00'}}}


def run(nodes, texts, links=None):
    links = links if links is not None else defaultdict(set)
    with patch('nanorsi.research_index.by_n', side_effect=lambda n: n['test_evidence']):
        add_cross_branch_controls(nodes, texts, links)
    return links


def test_cross_branch_weight_decay_control():
    nodes = [node(5), node(9)]
    texts = {5: 'train_steps=3250\nlr=0.025\nwd=0.05',
             9: 'train_steps=3250\nlr=0.025\nwd=0.08'}
    assert run(nodes, texts)[5, 9] == {'matched_budget_single_literal_control'}


def test_budget_evidence_and_multiedit_mismatch_are_excluded():
    nodes = [node(1), node(2, steps=3200), node(3, size=8), node(4)]
    texts = {1: 'train_steps=3250\nlr=0.025\nwd=0.05',
             2: 'train_steps=3200\nlr=0.025\nwd=0.08',
             3: 'train_steps=3250\nlr=0.025\nwd=0.08',
             4: 'train_steps=3250\nlr=0.04\nwd=0.08'}
    assert not run(nodes, texts)


def test_exact_repeats_and_existing_lineage_not_duplicated():
    nodes = [node(1), node(2), node(3)]
    texts = {1: 'train_steps=3250\nwd=0.05', 2: 'train_steps=3250\nwd=0.05',
             3: 'train_steps=3250\nwd=0.08'}
    links = defaultdict(set, {(1, 3): {'parent'}, (2, 3): {'baseline'}})
    assert run(nodes, texts, links) == links
    assert len(links) == 2
    assert links[1, 3] == {'parent'}


def test_latest_controls_are_bounded_and_loss_blind():
    nodes = [node(i) for i in range(1, 7)]
    texts = {i: f'train_steps=3250\nwd={i / 100}' for i in range(1, 7)}
    links = run(nodes, texts)
    # One latest control on this single numeric axis, not all 15 pairs.
    assert len(links) == 5
    assert (5, 6) in links and (1, 6) not in links
    assert all(sum(b == i for a, b in links) <= 2 for i in range(1, 7))


def test_comments_ignored_but_structural_rewrites_not_masked():
    a = dict(single_literal_signatures('train_steps=3250\nwd=0.05 # comment'))
    b = dict(single_literal_signatures('train_steps=3250\nwd=0.08'))
    c = dict(single_literal_signatures('train_steps=3250\nwd=transform(0.08)'))
    assert a.keys() & b.keys()
    assert not a.keys() & c.keys()


def test_invalid_sources_excluded():
    assert single_literal_signatures(None) == []
    assert single_literal_signatures('not valid python !!') == []
    assert not run([node(1), node(2, valid=False)],
                   {1: 'wd=0.05', 2: 'wd=0.08'})
