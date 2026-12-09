import importlib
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
)

from .snapshot_utils import snapshot_form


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
    assert fallback == default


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
    assert fallback == default


def test_every_parser_has_a_small_case():
    covered = {param.values[0] for param in SMALL_CASES}
    assert all_parser_classes() - covered - set(SMALL_EXEMPT) == set()
    assert set(SMALL_EXEMPT) <= all_parser_classes()
    assert not set(SMALL_EXEMPT) & covered
