"""Helpers that turn parser records into a canonical, hashable form."""

import collections
import datetime
import hashlib
import json
import math
import pathlib


DISTINCT_LIMIT = 1000


def canonical(value):
    """Convert `value` into a JSON-able structure, rejecting unknown types."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(k): canonical(v) for k, v in value.items()}
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, (set, frozenset)):
        return sorted(canonical(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    if isinstance(value, bytes):
        return 'bytes:' + value.hex()
    if isinstance(value, pathlib.PurePath):
        return str(value)
    # numpy types, duck-typed so that numpy is not imported here
    if hasattr(value, 'tolist') and hasattr(value, 'ndim'):
        return canonical(value.tolist())
    if hasattr(value, 'item') and hasattr(value, 'dtype'):
        return canonical(value.item())
    raise TypeError(f'Cannot canonicalise type {type(value).__name__}')


def is_grid(value):
    """Check whether `value` is a non-empty list of lists, once canonical."""
    value = canonical(value)
    return isinstance(value, list) and bool(value) and isinstance(
        value[0], list)


def _dumps(value, **kwargs):
    return json.dumps(value, separators=(',', ':'), **kwargs)


def _sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _flatten(grid):
    for row in grid:
        if isinstance(row, list):
            yield from _flatten(row)
        else:
            yield row


def summarise_grid(grid):
    """Summarise a (canonical) grid into shape, value range and hash."""
    grid = canonical(grid)
    cells = [
        c for c in _flatten(grid)
        if c is not None and not isinstance(c, bool)
        and isinstance(c, (int, float)) and not math.isnan(c)
    ]
    non_null = sum(1 for c in _flatten(grid) if c is not None)
    return {'grid': {
        'shape': [len(grid), len(grid[0])],
        'non_null': non_null,
        'min': min(cells) if cells else None,
        'max': max(cells) if cells else None,
        'sha256': _sha256(_dumps(grid)),
    }}


def _opaque_predicate(opaque_fields):
    if callable(opaque_fields):
        return opaque_fields
    names = frozenset(opaque_fields)
    return names.__contains__


def _form(canon, is_opaque):
    out = {}
    for name, value in canon.items():
        if isinstance(value, str) and is_opaque(name):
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


class _FieldStats:
    def __init__(self):
        self.non_null = 0
        self.num = None
        self.nan = 0
        self.str_min = self.str_max = None
        self.distinct = set()
        self.distinct_overflow = False
        self.grid = 0
        self.other = 0

    def add(self, value, opaque):
        if value is None:
            return
        self.non_null += 1
        if opaque:
            return
        if isinstance(value, bool):
            self.other += 1
        elif isinstance(value, (int, float)):
            if isinstance(value, float) and math.isnan(value):
                self.nan += 1
            elif self.num is None:
                self.num = [value, value]
            else:
                self.num = [min(self.num[0], value), max(self.num[1], value)]
        elif isinstance(value, str):
            if self.str_min is None:
                self.str_min = self.str_max = value
            else:
                self.str_min = min(self.str_min, value)
                self.str_max = max(self.str_max, value)
            if not self.distinct_overflow:
                self.distinct.add(value)
                if len(self.distinct) > DISTINCT_LIMIT:
                    self.distinct_overflow = True
                    self.distinct = set()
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
        if self.str_min is not None:
            out['str'] = {
                'min': self.str_min,
                'max': self.str_max,
                'distinct': (
                    '>1000' if self.distinct_overflow
                    else len(self.distinct)),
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
            _dumps(canon, sort_keys=True, ensure_ascii=False).encode()
            + b'\n')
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
