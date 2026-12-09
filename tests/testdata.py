"""Download, verify and cache the large real DWD files used by tests.

The files are release assets of a separate repository and are pinned
by URL and SHA-256 in ``testdata_manifest.json``.
"""
import contextlib
import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path


MANIFEST_PATH = Path(__file__).with_name('testdata_manifest.json')
STATION_LIST = 'station_list.html'
CHUNK_SIZE = 1024 * 1024
OPT_OUT = (
    'Large-file tests need this file; '
    'run pytest -m "not large" to leave them out.')


class TestDataError(Exception):
    __test__ = False


def load_manifest(path=MANIFEST_PATH):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def cache_dir():
    env = os.environ.get('DWDPARSE_TESTDATA_DIR')
    if env:
        return Path(env)
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / '.cache' / 'testdata'


def _sha256_of(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _is_valid(path, entry):
    try:
        return _sha256_of(path) == entry['sha256']
    except OSError:
        return False


def _download(url, entry, target, timeout):
    """Download, verify and move into place at ``target``."""
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent, prefix='.download-', suffix='.tmp')
    try:
        digest = hashlib.sha256()
        size = 0
        with os.fdopen(fd, 'wb') as out:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                while chunk := response.read(CHUNK_SIZE):
                    out.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
        if size != entry['size']:
            raise ValueError(
                f'size mismatch: expected {entry["size"]} bytes, '
                f'got {size}')
        if digest.hexdigest() != entry['sha256']:
            raise ValueError(
                f'SHA-256 mismatch: expected {entry["sha256"]}, '
                f'got {digest.hexdigest()}')
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def fetch_file(entry, base_url, cache, *, timeout=60):
    cache = Path(cache)
    target = cache / entry['filename']
    if target.is_file() and _is_valid(target, entry):
        return target

    url = base_url + entry['asset']
    try:
        cache.mkdir(parents=True, exist_ok=True)
        _download(url, entry, target, timeout)
    except Exception as exc:
        raise TestDataError(
            f'Cannot provide test file {entry["filename"]} from {url}: '
            f'{exc}. {OPT_OUT}') from exc
    return target


@contextlib.contextmanager
def frozen_stations(path):
    """Use the station list at `path` for the ID mapping inside the block."""
    from dwdparse.stations import _converter

    saved = dict(_converter.dwd_to_wmo), dict(_converter.wmo_to_dwd)
    try:
        _converter.load(path)
        yield
    finally:
        _converter.dwd_to_wmo, _converter.wmo_to_dwd = saved
