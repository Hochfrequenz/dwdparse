import importlib
import json
import sys

import pytest

from dwdparse import parsers
from dwdparse.parsers import (
    CAPParser,
    CloudCoverObservationsParser,
    CurrentObservationsParser,
    DewPointObservationsParser,
    MOSMIXParser,
    PrecipitationObservationsParser,
    PressureObservationsParser,
    RadarParser,
    RADOLANParser,
    SolarRadiationObservationsParser,
    SunshineObservationsParser,
    SYNOPParser,
    TemperatureObservationsParser,
    VisibilityObservationsParser,
    WindGustsObservationsParser,
    WindObservationsParser,
    get_parser,
)

from .snapshot_utils import digest, snapshot_form, typed_json
from .testdata import STATION_LIST, load_manifest


CAP_TEXT_PREFIXES = ('headline', 'description', 'instruction')

# Keyword arguments that name files are resolved against `data_dir`
PATH_KWARGS = ('meta_path',)

SMALL_CASES = [
    pytest.param(
        MOSMIXParser, 'MOSMIX_L_LATEST.kmz', {}, id='mosmix'),
    pytest.param(
        SYNOPParser, 'synop.json.bz2', {}, id='synop'),
    pytest.param(
        CurrentObservationsParser, '10315-BEOB.csv',
        {'lat': 10.1, 'lon': 20.2, 'height': 30.3,
         'station_name': 'Muenster'},
        id='current'),
    # Without station keyword arguments, to pin their defaults
    pytest.param(
        CurrentObservationsParser, '10315-BEOB.csv', {},
        id='current-defaults'),
    pytest.param(
        WindObservationsParser, 'observations_recent_FF_akt.zip', {},
        id='wind'),
    pytest.param(
        WindObservationsParser,
        'observations_recent_FF_location_change_akt.zip', {},
        id='wind-location-change'),
    pytest.param(
        CloudCoverObservationsParser, 'observations_recent_N_akt.zip', {},
        id='cloud-cover'),
    pytest.param(
        DewPointObservationsParser, 'observations_recent_TD_akt.zip', {},
        id='dew-point'),
    pytest.param(
        TemperatureObservationsParser, 'observations_recent_TU_akt.zip', {},
        id='temperature'),
    pytest.param(
        PrecipitationObservationsParser, 'observations_recent_RR_akt.zip', {},
        id='precipitation'),
    pytest.param(
        VisibilityObservationsParser, 'observations_recent_VV_akt.zip', {},
        id='visibility'),
    pytest.param(
        WindGustsObservationsParser,
        'observations_recent_extrema_wind_akt.zip',
        {'meta_path': 'observations_recent_extrema_wind_akt_meta.zip'},
        id='wind-gusts'),
    pytest.param(
        SunshineObservationsParser, 'observations_recent_SD_akt.zip', {},
        id='sunshine'),
    pytest.param(
        PressureObservationsParser, 'observations_recent_P0_hist.zip', {},
        id='pressure'),
    pytest.param(
        SolarRadiationObservationsParser,
        '10minutenwerte_SOLAR_01766_now.zip',
        {'meta_path': 'Meta_Daten_zehn_min_sd_01766.zip'},
        id='solar'),
    pytest.param(
        RADOLANParser, 'DE1200_RV2305081330.tar.bz2', {}, id='radolan'),
    pytest.param(
        RadarParser, 'composite_rv_20250923_0855.tar', {}, id='radar'),
    pytest.param(
        CAPParser,
        'Z_CAP_C_EDZW_LATEST_PVW_STATUS_PREMIUMDWD_COMMUNEUNION_MUL.zip', {},
        id='cap'),
    pytest.param(
        CAPParser, 'Z_CAP_with_test.zip', {}, id='cap-test-status'),
]

SMALL_EXEMPT = {
    parsers.ObservationsParser: (
        'abstract base of the observation parsers, no fixture parses with it '
        'directly'),
    parsers.TenMinutesObservationsParser: (
        'abstract base of the 10-minute parsers, exercised through '
        'WindGusts and SolarRadiation'),
}


def all_parser_classes():
    result = set()
    todo = parsers.Parser.__subclasses__()
    while todo:
        cls = todo.pop()
        if cls not in result:
            result.add(cls)
            todo.extend(cls.__subclasses__())
    return result


def _resolve(kwargs, data_dir):
    return {
        k: data_dir / v if k in PATH_KWARGS else v
        for k, v in kwargs.items()
    }


def _parse(parser_cls, filename, kwargs, data_dir):
    return [
        snapshot_form(r)
        for r in parser_cls().parse(
            data_dir / filename, **_resolve(kwargs, data_dir))
    ]


def _case(case_id):
    for param in SMALL_CASES:
        if param.id == case_id:
            return param.values
    raise KeyError(case_id)


@pytest.mark.parametrize('parser_cls, filename, kwargs', SMALL_CASES)
def test_small_fixture_snapshot(
        parser_cls, filename, kwargs, data_dir, snapshot):
    records = _parse(parser_cls, filename, kwargs, data_dir)
    assert records == snapshot


def test_synop_json_fallback_matches_default_path(data_dir, monkeypatch):
    args = (*_case('synop'), data_dir)
    # Fail loudly if the default path cannot use ijson
    importlib.import_module('ijson')
    default = _parse(*args)
    with monkeypatch.context() as m:
        m.setitem(sys.modules, 'ijson', None)
        with pytest.raises(ImportError):
            import ijson  # noqa: F401
        fallback = _parse(*args)
    # Compared as typed JSON, so that 1, 1.0 and True differ as well
    assert typed_json(fallback) == typed_json(default)


def test_radar_pyfive_fallback_matches_default_path(data_dir, monkeypatch):
    args = (*_case('radar'), data_dir)
    # Fail loudly if the default path cannot use h5py, or the fallback
    # cannot use pyfive
    importlib.import_module('h5py')
    importlib.import_module('pyfive')
    default = _parse(*args)
    with monkeypatch.context() as m:
        m.setitem(sys.modules, 'h5py', None)
        with pytest.raises(ImportError):
            import h5py  # noqa: F401
        fallback = _parse(*args)
    # Compared as typed JSON, so that 1, 1.0 and True differ as well
    assert typed_json(fallback) == typed_json(default)


def test_every_parser_has_a_small_case():
    covered = {param.values[0] for param in SMALL_CASES}
    assert all_parser_classes() - covered - set(SMALL_EXEMPT) == set()
    assert set(SMALL_EXEMPT) <= all_parser_classes()
    assert not set(SMALL_EXEMPT) & covered


def _large(case_id, parser_cls, filename, kwargs=None, extra=None):
    """A large case; `extra` maps keyword arguments to manifest files."""
    return pytest.param(
        parser_cls, filename, kwargs or {}, extra or {},
        id=case_id, marks=pytest.mark.large)


# Same synthetic station parameters as the small `current` case
CURRENT_KWARGS = _case('current')[2]

LARGE_CASES = [
    _large('mosmix-l', MOSMIXParser, 'MOSMIX_L_2026120909.kmz'),
    _large('mosmix-s', MOSMIXParser, 'MOSMIX_S_2026120913_240.kmz'),
    _large(
        'synop', SYNOPParser,
        'Z__C_EDZW_20261209130000_bda01,'
        'synop_bufr_GER_999999_999999__MW_741.json.bz2'),
    _large('radar', RadarParser, 'composite_rv_20261209_1335.tar'),
    _large(
        'cap', CAPParser,
        'Z_CAP_C_EDZW_20261209133906_PVW_STATUS_PREMIUMDWD_'
        'COMMUNEUNION_MUL.zip'),
    _large(
        'current-10315', CurrentObservationsParser, '10315-BEOB.csv',
        CURRENT_KWARGS),
    _large(
        'current-10788', CurrentObservationsParser, '10788-BEOB.csv',
        CURRENT_KWARGS),
    # All values were missing ('---') at retrieval time; kept to pin the
    # non-numeric station ID and all-missing paths
    _large(
        'current-A191', CurrentObservationsParser, 'A191_-BEOB.csv',
        CURRENT_KWARGS),
    _large(
        'current-A226', CurrentObservationsParser, 'A226_-BEOB.csv',
        CURRENT_KWARGS),
    _large(
        'wind', WindObservationsParser,
        'stundenwerte_FF_01766_19820101_20251231_hist.zip'),
    _large(
        'cloud-cover', CloudCoverObservationsParser,
        'stundenwerte_N_01766_19891001_20251231_hist.zip'),
    _large(
        'pressure', PressureObservationsParser,
        'stundenwerte_P0_01766_19891001_20251231_hist.zip'),
    _large(
        'precipitation', PrecipitationObservationsParser,
        'stundenwerte_RR_01766_19950901_20251231_hist.zip'),
    _large(
        'sunshine', SunshineObservationsParser,
        'stundenwerte_SD_01766_19891001_20250223_hist.zip'),
    _large(
        'dew-point', DewPointObservationsParser,
        'stundenwerte_TD_01766_19891001_20251231_hist.zip'),
    _large(
        'temperature', TemperatureObservationsParser,
        'stundenwerte_TU_01766_19891001_20251231_hist.zip'),
    _large(
        'visibility', VisibilityObservationsParser,
        'stundenwerte_VV_01766_19891001_20251231_hist.zip'),
    _large(
        'wind-gusts', WindGustsObservationsParser,
        '10minutenwerte_extrema_wind_01766_akt.zip',
        extra={'meta_path': 'Meta_Daten_zehn_min_fx_01766.zip'}),
    # Station 01766 has had no solar data since 2025-02, so 04911 is used
    _large(
        'solar', SolarRadiationObservationsParser,
        '10minutenwerte_SOLAR_04911_akt.zip',
        extra={'meta_path': 'Meta_Daten_zehn_min_sd_04911.zip'}),
]

LARGE_EXEMPT = {
    RADOLANParser: 'DWD no longer publishes DE1200_RV (checked 2026-12-09)',
    **SMALL_EXEMPT,
}


def _is_cap_text(name):
    return name.startswith(CAP_TEXT_PREFIXES)


def _large_digest(parser_cls, filename, kwargs, extra, testdata_file):
    kwargs = {
        **kwargs, **{k: testdata_file(v) for k, v in extra.items()}}
    opaque = _is_cap_text if parser_cls is CAPParser else ()
    records = parser_cls().parse(testdata_file(filename), **kwargs)
    return digest(records, opaque_fields=opaque)


@pytest.mark.parametrize('parser_cls, filename, kwargs, extra', LARGE_CASES)
def test_large_file_digest(
        parser_cls, filename, kwargs, extra, testdata_file, real_stations,
        snapshot):
    result = _large_digest(
        parser_cls, filename, kwargs, extra, testdata_file)
    assert result == snapshot


def _strings(value):
    """Every string in plain `value`, unescaped, keys included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


@pytest.mark.large
def test_large_cap_snapshot_contains_no_warning_text(testdata_file):
    (case,) = [p for p in LARGE_CASES if p.id == 'cap']
    parser_cls, filename, kwargs, extra = case.values
    records = parser_cls().parse(testdata_file(filename))
    first = next(records)
    records.close()
    texts = [
        value for name, value in first.items()
        if _is_cap_text(name) and value
    ]
    assert texts
    # Through the typed JSON, so that strings inside typed values count
    serialised = '\n'.join(_strings(json.loads(typed_json(
        _large_digest(parser_cls, filename, kwargs, extra, testdata_file)))))
    for text in texts:
        assert text not in serialised


def test_every_parser_has_a_large_case():
    covered = {param.values[0] for param in LARGE_CASES}
    assert all_parser_classes() - covered - set(LARGE_EXEMPT) == set()
    assert set(LARGE_EXEMPT) <= all_parser_classes()
    assert not set(LARGE_EXEMPT) & covered


# Large cases whose file name does not resolve through `get_parser`: none
LARGE_NOT_BY_FILENAME = frozenset()


@pytest.mark.parametrize(
    'parser_cls, filename',
    [
        pytest.param(case.values[0], case.values[1], id=case.id)
        for case in LARGE_CASES
        if case.id not in LARGE_NOT_BY_FILENAME
    ])
def test_large_case_parser_is_the_one_the_library_picks(
        parser_cls, filename):
    # A frozen file must be parsed by the class `get_parser` chooses for
    # its name
    assert get_parser(filename) is parser_cls


def test_manifest_files_are_all_used():
    used = {STATION_LIST}
    for param in LARGE_CASES:
        _, filename, _, extra = param.values
        used.add(filename)
        used.update(extra.values())
    manifest = {entry['filename'] for entry in load_manifest()['files']}
    assert manifest == used


def _assert_mock_stations():
    from dwdparse.stations import _converter

    assert set(_converter.dwd_to_wmo) == {
        'XXX', 'YYY', '01766', '04911', '05484'}
    assert _converter.convert_to_dwd('10315') == '01766'


# The three tests below check that `real_stations` does not leak into
# other tests, whichever runs first
def test_mock_stations_before_real_stations():
    _assert_mock_stations()


@pytest.mark.large
def test_real_stations_loads_real_list(real_stations):
    from dwdparse.stations import _converter

    assert len(_converter.dwd_to_wmo) > 1000
    assert _converter.convert_to_wmo('04896') == 'A191'


def test_mock_stations_after_real_stations():
    _assert_mock_stations()
