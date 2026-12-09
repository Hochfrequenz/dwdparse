import hashlib
import http.server
import re
import threading

import pytest

from tests import testdata
from tests.testdata import TestDataError, fetch_file


CONTENT = b'dwd test content\n' * 1000
NAME = 'file.csv'


class _Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class _Server:
    def __init__(self, directory):
        handler = lambda *a, **kw: _Handler(  # noqa: E731
            *a, directory=str(directory), **kw)
        self.httpd = http.server.ThreadingHTTPServer(
            ('127.0.0.1', 0), handler)
        self.port = self.httpd.server_address[1]
        self.url = f'http://127.0.0.1:{self.port}/'
        self.thread = threading.Thread(target=self.httpd.serve_forever)
        self.thread.start()
        self.running = True

    def stop(self):
        if self.running:
            self.running = False
            self.httpd.shutdown()
            self.httpd.server_close()
            self.thread.join()


@pytest.fixture
def file_server(tmp_path):
    served = tmp_path / 'served'
    served.mkdir()
    (served / NAME).write_bytes(CONTENT)
    (served / 'a.b').write_bytes(CONTENT)
    server = _Server(served)
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def cache(tmp_path):
    path = tmp_path / 'cache'
    path.mkdir()
    return path


def _entry(**kwargs):
    entry = {
        'asset': NAME,
        'filename': NAME,
        'sha256': hashlib.sha256(CONTENT).hexdigest(),
        'size': len(CONTENT),
    }
    entry.update(kwargs)
    return entry


def test_downloads_verifies_and_caches(file_server, cache):
    path = fetch_file(_entry(), file_server.url, cache)
    assert path == cache / NAME
    assert path.read_bytes() == CONTENT
    file_server.stop()
    assert fetch_file(_entry(), file_server.url, cache) == path


def test_checksum_mismatch_fails(file_server, cache):
    entry = _entry(sha256='0' * 64)
    with pytest.raises(TestDataError, match='SHA-256 mismatch'):
        fetch_file(entry, file_server.url, cache)
    assert list(cache.iterdir()) == []


def test_failing_rename_removes_temporary_file(file_server, cache):
    (cache / NAME).mkdir()
    with pytest.raises(TestDataError, match=NAME):
        fetch_file(_entry(), file_server.url, cache)
    assert [p.name for p in cache.iterdir()] == [NAME]


def test_size_mismatch_fails(file_server, cache):
    with pytest.raises(TestDataError, match='size'):
        fetch_file(_entry(size=1), file_server.url, cache)
    assert list(cache.iterdir()) == []


def test_corrupt_cached_file_is_replaced(file_server, cache):
    (cache / NAME).write_bytes(CONTENT[:10])
    path = fetch_file(_entry(), file_server.url, cache)
    assert path.read_bytes() == CONTENT
    assert list(cache.iterdir()) == [path]


def test_corrupt_cached_file_and_no_server_fails(file_server, cache):
    (cache / NAME).write_bytes(CONTENT[:10])
    file_server.stop()
    with pytest.raises(TestDataError):
        fetch_file(_entry(), file_server.url, cache)


def test_download_failure_names_file_and_opt_out(file_server, cache):
    url = file_server.url
    file_server.stop()
    with pytest.raises(TestDataError) as excinfo:
        fetch_file(_entry(), url, cache)
    message = str(excinfo.value)
    assert NAME in message
    assert url + NAME in message
    assert '-m "not large"' in message
    assert list(cache.iterdir()) == []


def test_cache_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv('DWDPARSE_TESTDATA_DIR', str(tmp_path))
    assert testdata.cache_dir() == tmp_path


def test_cache_dir_default(monkeypatch):
    monkeypatch.delenv('DWDPARSE_TESTDATA_DIR', raising=False)
    path = testdata.cache_dir()
    assert path.parts[-2:] == ('.cache', 'testdata')
    assert (path.parent.parent / 'pyproject.toml').is_file()


def test_cached_name_is_original_filename(file_server, cache):
    entry = _entry(asset='a.b', filename='a,b')
    assert fetch_file(entry, file_server.url, cache).name == 'a,b'


def test_load_manifest_points_at_a_versioned_release():
    manifest = testdata.load_manifest()
    assert re.search(
        r'/releases/download/v\d+\.\d+\.\d+/$', manifest['base_url'])
    assert isinstance(manifest['files'], list)


def test_testdata_file_fixture_unknown_name(testdata_file):
    with pytest.raises(KeyError, match='nope.csv'):
        testdata_file('nope.csv')


def test_frozen_stations_restores_previous_mapping(data_dir):
    from dwdparse.stations import _converter

    before = dict(_converter.dwd_to_wmo), dict(_converter.wmo_to_dwd)
    path = data_dir / 'station_list.html'
    with testdata.frozen_stations(path):
        assert _converter.dwd_to_wmo != before[0]
        assert _converter.wmo_to_dwd != before[1]
    assert (_converter.dwd_to_wmo, _converter.wmo_to_dwd) == before

    with pytest.raises(RuntimeError, match='boom'):
        with testdata.frozen_stations(path):
            raise RuntimeError('boom')
    assert (_converter.dwd_to_wmo, _converter.wmo_to_dwd) == before
