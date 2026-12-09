"""Helpers that turn parser records into a canonical, hashable form.

The canonical form keeps every value's type. Plain values (exact `str`,
`int`, `float`, `bool`, `None`, `list` and `dict` with `str` keys) stay as
they are; everything else becomes a value no plain value can equal:

- `tuple` stays a tuple (of canonical items)
- datetimes, dates, bytes and numpy scalars become `Typed`, whose repr is a
  short line such as `datetime('2026-12-09T13:00:00+00:00', timezone('UTC'))`
- numpy arrays become `NDArray` (dtype, shape and canonical data)

Syrupy renders these forms type-faithfully in the small snapshots. The
digest hashes use `typed_json`, which tags the same values with
`RESERVED_KEY`, a key that no canonical dict may contain. Unknown types
(and subclasses of the supported types) raise `TypeError`.
"""

import collections
import datetime
import hashlib
import json
import math
import sys
import zoneinfo


DISTINCT_LIMIT = 1000

# Tags non-plain values in `typed_json`; rejected in real dicts
RESERVED_KEY = '$type'

_PLAIN_SCALARS = (type(None), str, int, float, bool)


class Typed:
    """A non-plain scalar: a tag and plain (or `Typed`) arguments."""

    __slots__ = ('tag', 'args')

    def __init__(self, tag, *args):
        self.tag = tag
        self.args = args

    def __eq__(self, other):
        return type(other) is Typed and _key(self) == _key(other)

    __hash__ = None

    def __repr__(self):
        return f"{self.tag}({', '.join(map(repr, self.args))})"


class NDArray:
    """A numpy array: dtype name, shape and canonical nested data."""

    __slots__ = ('dtype', 'shape', 'data')

    def __init__(self, dtype, shape, data):
        self.dtype = dtype
        self.shape = shape
        self.data = data

    def __eq__(self, other):
        return type(other) is NDArray and _key(self) == _key(other)

    __hash__ = None


class GridSummary:
    """Shape, value range and hash of a grid, in place of its cells."""

    __slots__ = ('type', 'dtype', 'shape', 'non_null', 'min', 'max', 'sha256')

    def __init__(self, **fields):
        for name in self.__slots__:
            setattr(self, name, fields[name])

    def __eq__(self, other):
        return type(other) is GridSummary and _key(self) == _key(other)

    __hash__ = None


# Already canonical (or summarised); passed through unchanged
_FORMS = (Typed, NDArray, GridSummary)


def _key(value):
    """Comparison key that also tells 1, 1.0 and True apart."""
    return typed_json(value)


def _reject(value):
    raise TypeError(f'Cannot canonicalise type {type(value).__qualname__}')


def _tz(tzinfo):
    if tzinfo is None:
        return None
    if type(tzinfo) is datetime.timezone:
        return Typed('timezone', tzinfo.tzname(None))
    if type(tzinfo) is zoneinfo.ZoneInfo:
        return Typed('ZoneInfo', tzinfo.key)
    _reject(tzinfo)


def _numpy(value):
    np = sys.modules.get('numpy')
    if np is None:
        return None
    if type(value) is np.ndarray:
        return NDArray(
            value.dtype.name, list(value.shape), canonical(value.tolist()))
    if isinstance(value, np.generic):
        item = canonical(value.item())
        if type(item) not in _PLAIN_SCALARS and type(item) is not Typed:
            _reject(value)
        return Typed(f'numpy.{value.dtype.name}', item)
    return None


def canonical(value):
    """Convert `value` into its type-faithful canonical form."""
    kind = type(value)
    if kind in _PLAIN_SCALARS or kind in _FORMS:
        return value
    if kind is dict:
        out = {}
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError(
                    f'Cannot canonicalise dict key of type '
                    f'{type(key).__qualname__}')
            if key == RESERVED_KEY:
                raise ValueError(f'{RESERVED_KEY!r} is a reserved dict key')
            out[key] = canonical(item)
        return out
    if kind is list:
        return [canonical(v) for v in value]
    if kind is tuple:
        return tuple(canonical(v) for v in value)
    if kind is datetime.datetime:
        tz = _tz(value.tzinfo)
        args = (value.isoformat(),) + ((tz,) if tz is not None else ())
        if value.fold:
            args += ('fold=1',)
        return Typed('datetime', *args)
    if kind is datetime.date:
        return Typed('date', value.isoformat())
    if kind is bytes:
        return Typed('bytes', value.hex())
    result = _numpy(value)
    if result is None:
        _reject(value)
    return result


def _encode(value):
    """JSON-able, tagged form of a canonical (or snapshot) value."""
    kind = type(value)
    if kind in _PLAIN_SCALARS:
        return value
    if kind is dict:
        for key in value:
            if type(key) is not str:
                raise TypeError(f'dict key of type {type(key).__qualname__}')
            if key == RESERVED_KEY:
                raise ValueError(f'{RESERVED_KEY!r} is a reserved dict key')
        return {k: _encode(v) for k, v in value.items()}
    if kind is list:
        return [_encode(v) for v in value]
    if kind is tuple:
        return {RESERVED_KEY: 'tuple', 'items': [_encode(v) for v in value]}
    if kind is Typed:
        return {
            RESERVED_KEY: value.tag, 'args': [_encode(a) for a in value.args]}
    if kind in _FORMS:
        out = {n: _encode(getattr(value, n)) for n in kind.__slots__}
        out[RESERVED_KEY] = kind.__name__
        return out
    raise TypeError(f'Not a canonical value: {kind.__qualname__}')


def _dumps(value, **kwargs):
    return json.dumps(value, separators=(',', ':'), **kwargs)


def typed_json(value):
    """Deterministic, type-tagged JSON text of `value`."""
    return _dumps(
        _encode(canonical(value)), sort_keys=True, ensure_ascii=False)


def is_grid(value):
    """Check whether canonical `value` is a non-empty 2+-dimensional grid."""
    if type(value) is NDArray:
        return len(value.shape) >= 2 and all(value.shape)
    return type(value) is list and bool(value) and type(value[0]) in (
        list, tuple)


def _sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _flatten(grid):
    for row in grid:
        if type(row) in (list, tuple):
            yield from _flatten(row)
        else:
            yield row


def summarise_grid(grid):
    """Summarise a grid into its type, shape, value range and hash."""
    grid = canonical(grid)
    if type(grid) is NDArray:
        kind, dtype, shape, cells = (
            'ndarray', grid.dtype, grid.shape, grid.data)
    else:
        kind, dtype, shape, cells = (
            'list', None, [len(grid), len(grid[0])], grid)
    nums = [
        c for c in _flatten(cells)
        if type(c) in (int, float) and not math.isnan(c)
    ]
    return GridSummary(
        type=kind,
        dtype=dtype,
        shape=shape,
        non_null=sum(1 for c in _flatten(cells) if c is not None),
        min=min(nums) if nums else None,
        max=max(nums) if nums else None,
        sha256=_sha256(_dumps(_encode(grid), ensure_ascii=False)),
    )


def _opaque_predicate(opaque_fields):
    if callable(opaque_fields):
        return opaque_fields
    names = frozenset(opaque_fields)
    return names.__contains__


def _form(canon, is_opaque):
    out = {}
    for name, value in canon.items():
        if type(value) is str and is_opaque(name):
            value = 'sha256:' + _sha256(value)
        elif is_grid(value):
            value = summarise_grid(value)
        out[name] = value
    return out


def snapshot_form(record, opaque_fields=()):
    """Canonical record with grids summarised and opaque strings hashed.

    `opaque_fields` is either a collection of field names or a predicate
    taking a field name.
    """
    return _form(canonical(record), _opaque_predicate(opaque_fields))


class _Range:
    """Count, min, max and number of distinct values of comparable keys."""

    def __init__(self):
        self.count = 0
        self.min = self.max = None
        self.distinct = set()
        self.overflow = False

    def add(self, value):
        self.count += 1
        if self.min is None:
            self.min = self.max = value
        else:
            self.min = min(self.min, value)
            self.max = max(self.max, value)
        if not self.overflow:
            self.distinct.add(value)
            if len(self.distinct) > DISTINCT_LIMIT:
                self.overflow = True
                self.distinct = set()

    def result(self, with_count):
        out = {
            'min': self.min,
            'max': self.max,
            'distinct': (
                f'>{DISTINCT_LIMIT}' if self.overflow else len(self.distinct)),
        }
        if with_count:
            out['count'] = self.count
        return out


class _FieldStats:
    def __init__(self):
        self.non_null = 0
        self.num = None
        self.nan = 0
        self.str = None
        self.typed = {}
        self.grid = 0
        self.other = 0

    def add(self, value, opaque):
        if value is None:
            return
        self.non_null += 1
        if opaque:
            return
        kind = type(value)
        if kind in (int, float):
            if kind is float and math.isnan(value):
                self.nan += 1
            elif self.num is None:
                self.num = [value, value]
            else:
                self.num = [min(self.num[0], value), max(self.num[1], value)]
        elif kind is str:
            if self.str is None:
                self.str = _Range()
            self.str.add(value)
        elif kind is Typed:
            # Ranges over the repr: chronological for datetimes that share
            # an offset, deterministic in any case
            if value.tag not in self.typed:
                self.typed[value.tag] = _Range()
            self.typed[value.tag].add(repr(value))
        elif is_grid(value):
            self.grid += 1
        else:
            self.other += 1

    def result(self):
        out = {'non_null': self.non_null}
        if self.num is not None or self.nan:
            num = {}
            if self.num is not None:
                num = {'min': self.num[0], 'max': self.num[1]}
            if self.nan:
                num['nan'] = self.nan
            out['num'] = num
        if self.str is not None:
            out['str'] = self.str.result(with_count=False)
        if self.typed:
            out['typed'] = {
                tag: self.typed[tag].result(with_count=True)
                for tag in sorted(self.typed)
            }
        if self.grid:
            out['grid'] = self.grid
        if self.other:
            out['other'] = self.other
        return out


def digest(records, *, sample=3, opaque_fields=()):
    """Summarise an iterable of records in a single pass."""
    is_opaque = _opaque_predicate(opaque_fields)
    overall = hashlib.sha256()
    stats = collections.defaultdict(_FieldStats)
    first = []
    last = collections.deque(maxlen=sample)
    count = 0
    for record in records:
        canon = canonical(record)
        overall.update(
            _dumps(_encode(canon), sort_keys=True, ensure_ascii=False)
            .encode() + b'\n')
        count += 1
        for name, value in canon.items():
            stats[name].add(value, is_opaque(name))
        if len(first) < sample:
            first.append(canon)
        else:
            last.append(canon)
    return {
        'count': count,
        'sha256': overall.hexdigest(),
        'fields': {n: stats[n].result() for n in sorted(stats)},
        'first': [_form(c, is_opaque) for c in first],
        'last': [_form(c, is_opaque) for c in last],
    }
