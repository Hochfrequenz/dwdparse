import datetime

import numpy as np
import pytest

from tests.snapshot_utils import (
    canonical,
    digest,
    is_grid,
    snapshot_form,
    summarise_grid,
)


def test_canonical_basic_types():
    dt = datetime.datetime(2023, 5, 8, 13, 30, tzinfo=datetime.timezone.utc)
    assert canonical(dt) == '2023-05-08T13:30:00+00:00'
    assert canonical((1, 2)) == [1, 2]
    assert canonical({3, 1, 2}) == [1, 2, 3]
    assert canonical(b'\x01\xff') == 'bytes:01ff'


def test_canonical_rejects_unknown_type():
    with pytest.raises(TypeError, match='object'):
        canonical(object())


def test_canonical_numpy_values():
    record = {'a': np.float64(1.5), 'b': np.arange(4).reshape(2, 2)}
    assert canonical(record) == {'a': 1.5, 'b': [[0, 1], [2, 3]]}
    plain = {'a': 1.5, 'b': [[0, 1], [2, 3]]}
    assert digest([record]) == digest([plain])


def test_summarise_grid():
    grid = summarise_grid([[1.0, None], [3.0, 2.0]])['grid']
    assert grid['shape'] == [2, 2]
    assert grid['non_null'] == 3
    assert grid['min'] == 1.0
    assert grid['max'] == 3.0
    assert len(grid['sha256']) == 64


def test_is_grid():
    assert is_grid([[1]])
    assert not is_grid([])
    assert not is_grid([1, 2])
    assert not is_grid('ab')


def test_digest_counts_and_samples():
    records = [{'i': i} for i in range(10)]
    d = digest(iter(records), sample=3)
    assert d['count'] == 10
    assert len(d['first']) == len(d['last']) == 3
    assert d['first'][0] == {'i': 0}
    assert d['last'][-1] == {'i': 9}
    d = digest(iter(records[:4]), sample=3)
    assert len(d['first']) == 3
    assert d['last'] == [{'i': 3}]


def test_digest_hash_is_order_and_value_sensitive():
    a, b = {'x': 1, 'y': 2}, {'x': 3, 'y': 4}
    base = digest([a, b])['sha256']
    assert digest([a, {'x': 3, 'y': 5}])['sha256'] != base
    assert digest([b, a])['sha256'] != base
    assert digest([{'y': 2, 'x': 1}, b])['sha256'] == base


def test_digest_hash_covers_grids_and_opaque_fields():
    base = digest([{'g': [[1, 2], [3, 4]], 'o': 'abc'}])['sha256']
    changed_grid = {'g': [[1, 2], [3, 5]], 'o': 'abc'}
    changed_opaque = {'g': [[1, 2], [3, 4]], 'o': 'abd'}
    assert digest([changed_grid], opaque_fields=('o',))['sha256'] != base
    assert digest([changed_opaque], opaque_fields=('o',))['sha256'] != base


def test_digest_mixed_types_and_nan():
    records = [
        {'f': v} for v in (1, 'x', None, float('nan'), 2.5)
    ]
    f = digest(records)['fields']['f']
    assert f['non_null'] == 4
    assert f['num'] == {'min': 1, 'max': 2.5, 'nan': 1}
    assert f['str'] == {'min': 'x', 'max': 'x', 'distinct': 1}


def test_digest_opaque_fields():
    records = [{'headline_de': f'text {i}', 'n': i} for i in range(5)]
    d = digest(records, opaque_fields=('headline_de',))
    assert d['fields']['headline_de'] == {'non_null': 5}
    assert d['first'][0]['headline_de'].startswith('sha256:')
    assert snapshot_form(records[0])['headline_de'] == 'text 0'


def test_digest_opaque_fields_predicate():
    records = [{'headline_de': 'a', 'headline_en': 'b', 'n': 1}]
    d = digest(records, opaque_fields=lambda n: n.startswith('headline_'))
    assert d['fields']['headline_en'] == {'non_null': 1}
    assert d['first'][0]['headline_en'].startswith('sha256:')
    assert d['first'][0]['n'] == 1


def test_digest_is_single_pass():
    gen = (r for r in [{'i': i} for i in range(5)])
    assert digest(gen)['count'] == 5
    assert list(gen) == []
