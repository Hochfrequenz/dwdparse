import datetime
import json
import zoneinfo

import numpy as np
import pytest
from syrupy.extensions.amber.serializer import AmberDataSerializer

from tests.snapshot_utils import (
    RESERVED_KEY,
    GridSummary,
    canonical,
    digest,
    is_grid,
    snapshot_form,
    summarise_grid,
    typed_json,
)


def test_canonical_keeps_plain_values():
    record = {'a': [1, 2.5, None, True, 'x'], 'b': {'c': -0.0}}
    assert canonical(record) == record
    assert typed_json(record) == (
        '{"a":[1,2.5,null,true,"x"],"b":{"c":-0.0}}')


def test_summarise_grid():
    grid = summarise_grid([[1.0, None], [3.0, 2.0]])
    assert grid.type == 'list'
    assert grid.dtype is None
    assert grid.shape == [2, 2]
    assert grid.non_null == 3
    assert grid.min == 1.0
    assert grid.max == 3.0
    assert len(grid.sha256) == 64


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


UTC = datetime.timezone.utc
DT = datetime.datetime(2026, 12, 9, 13, 0, tzinfo=UTC)

# Pairs of field values that differ in type or value and must therefore
# differ both in the small snapshot and in the digest hash
TYPE_PAIRS = [
    pytest.param(DT, DT.isoformat(), id='datetime-vs-iso-string'),
    pytest.param(
        DT, DT.replace(tzinfo=zoneinfo.ZoneInfo('UTC')),
        id='timezone.utc-vs-zoneinfo-utc'),
    pytest.param(DT, DT.replace(tzinfo=None), id='aware-vs-naive'),
    pytest.param(
        DT, DT.astimezone(datetime.timezone(datetime.timedelta(hours=1))),
        id='same-instant-other-offset'),
    pytest.param(DT.date(), DT.date().isoformat(), id='date-vs-iso-string'),
    pytest.param(DT.date(), DT.replace(hour=0), id='date-vs-midnight'),
    pytest.param((1, 2), [1, 2], id='tuple-vs-list'),
    pytest.param(
        np.array([1.0, 2.0]), [1.0, 2.0], id='ndarray-vs-list'),
    pytest.param(
        np.array([1.0, 2.0]), np.array([1.0, 2.0], dtype=np.float32),
        id='ndarray-dtype'),
    pytest.param(
        np.zeros((0, 2)), np.zeros((0,)), id='ndarray-shape'),
    pytest.param(np.int64(3), 3, id='np.int64-vs-int'),
    pytest.param(np.int64(3), np.int32(3), id='np.int64-vs-np.int32'),
    pytest.param(np.float64(1.5), 1.5, id='np.float64-vs-float'),
    pytest.param(np.bool_(True), True, id='np.bool-vs-bool'),
    pytest.param(b'\x01\xff', 'bytes:01ff', id='bytes-vs-prefixed-string'),
    pytest.param(b'\x01\xff', '01ff', id='bytes-vs-hex-string'),
    pytest.param(-0.0, 0.0, id='negative-vs-positive-zero'),
    pytest.param(1, 1.0, id='int-vs-float'),
    pytest.param(1, True, id='int-vs-bool'),
    pytest.param(1.0, True, id='float-vs-bool'),
    pytest.param(float('nan'), None, id='nan-vs-none'),
    pytest.param(float('nan'), float('inf'), id='nan-vs-inf'),
    pytest.param(float('inf'), float('-inf'), id='inf-vs-minus-inf'),
    pytest.param(
        np.arange(4.0).reshape(2, 2), [[0.0, 1.0], [2.0, 3.0]],
        id='ndarray-grid-vs-list-grid'),
    pytest.param(
        [(0.0, 1.0), (2.0, 3.0)], [[0.0, 1.0], [2.0, 3.0]],
        id='grid-of-tuples-vs-grid-of-lists'),
    pytest.param(
        {'k': DT}, {'k': DT.isoformat()}, id='nested-datetime'),
]


def _amber(value):
    return AmberDataSerializer.serialize(value)


def _assert_distinguished(record_a, record_b):
    assert _amber(snapshot_form(record_a)) != _amber(snapshot_form(record_b))
    assert typed_json(record_a) != typed_json(record_b)
    assert digest([record_a])['sha256'] != digest([record_b])['sha256']
    assert _amber(digest([record_a])) != _amber(digest([record_b]))


@pytest.mark.parametrize('a, b', TYPE_PAIRS)
def test_values_of_different_type_or_value_are_distinguished(a, b):
    _assert_distinguished({'v': a}, {'v': b})


def test_none_is_distinguished_from_missing_key():
    _assert_distinguished({'v': None, 'w': 1}, {'w': 1})


@pytest.mark.parametrize('a, b', TYPE_PAIRS)
def test_equal_values_are_stable(a, b):
    # Same input twice gives the same form, NaN included
    for value in (a, b):
        assert _amber(snapshot_form({'v': value})) == _amber(
            snapshot_form({'v': value}))
        assert digest([{'v': value}])['sha256'] == digest(
            [{'v': value}])['sha256']


def test_special_floats_have_a_fixed_encoding():
    assert typed_json([float('nan'), float('inf'), float('-inf'), -0.0]) == (
        '[NaN,Infinity,-Infinity,-0.0]')
    assert _amber(snapshot_form({'v': -0.0})) != _amber(
        snapshot_form({'v': 0.0}))


class _MyFloat(float):
    pass


class _MyDatetime(datetime.datetime):
    pass


class _MyTZ(datetime.tzinfo):
    def utcoffset(self, dt):
        return datetime.timedelta(0)


@pytest.mark.parametrize('value', [
    pytest.param(object(), id='object'),
    pytest.param({1, 2}, id='set'),
    pytest.param(1j, id='complex'),
    pytest.param(_MyFloat(1.5), id='float-subclass'),
    pytest.param(_MyDatetime(2026, 1, 1), id='datetime-subclass'),
    pytest.param(
        datetime.datetime(2026, 1, 1, tzinfo=_MyTZ()), id='unknown-tzinfo'),
    pytest.param(datetime.timedelta(1), id='timedelta'),
    pytest.param(np.complex128(1j), id='numpy-complex'),
    pytest.param(np.ma.masked_array([1.0]), id='ndarray-subclass'),
])
def test_canonical_rejects_unknown_type(value):
    with pytest.raises(TypeError, match=r'Cannot canonicalise type \w+'):
        canonical({'v': value})


def test_canonical_rejects_non_str_dict_keys():
    with pytest.raises(TypeError, match='key'):
        canonical({'m': {1: 'a'}})


def test_canonical_rejects_reserved_dict_key():
    with pytest.raises(ValueError, match='reserved'):
        canonical({'m': {RESERVED_KEY: 'datetime'}})


def test_typed_forms_are_short_and_readable():
    assert repr(canonical(DT)) == (
        "datetime('2026-12-09T13:00:00+00:00', timezone('UTC'))")
    assert repr(canonical(DT.replace(tzinfo=None))) == (
        "datetime('2026-12-09T13:00:00')")
    assert repr(canonical(DT.replace(tzinfo=zoneinfo.ZoneInfo('UTC')))) == (
        "datetime('2026-12-09T13:00:00+00:00', ZoneInfo('UTC'))")
    assert repr(canonical(np.int64(3))) == 'numpy.int64(3)'
    assert repr(canonical(b'\x01\xff')) == "bytes('01ff')"
    assert canonical((1, 2)) == (1, 2)
    assert _amber(snapshot_form({'t': DT})).count('\n') == 2


def test_typed_json_tags_cannot_be_forged_by_plain_values():
    # The tagged hash encoding of a datetime is a dict with the reserved
    # key, which no plain record may contain
    encoded = json.loads(typed_json(DT))
    assert set(encoded) == {RESERVED_KEY, 'args'}
    with pytest.raises(ValueError, match='reserved'):
        typed_json(encoded)


def test_ndarray_grid_is_summarised_with_its_type():
    form = snapshot_form({'g': np.arange(4.0).reshape(2, 2)})['g']
    assert isinstance(form, GridSummary)
    assert form.type == 'ndarray'
    assert form.dtype == 'float64'
    assert form.shape == [2, 2]
    plain = snapshot_form({'g': [[0.0, 1.0], [2.0, 3.0]]})['g']
    assert plain.type == 'list'
    assert plain.sha256 != form.sha256
