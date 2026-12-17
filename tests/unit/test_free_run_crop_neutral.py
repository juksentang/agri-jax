"""The crop part of the free run (:class:`agrijax.sites.dssat_free_run.FreeRunCrop`): the maize inputs are
bit-identical to the ones built before the crop part existed, and the crop-neutral helpers run with a
stub crop part.

What "crop-neutral" covers: no CERES-Maize function is called on those paths, and the FileX helpers
(:func:`simulation_start`, :func:`harvest_option`, :func:`check_harvest`, :func:`spam_extinction`) do
not import the CERES-Maize package either (checked in a fresh interpreter). :func:`table_series`,
:func:`native_soil_series` and :class:`FreeRunInputs` still import it: they build the site record
:class:`~agrijax.models.day_dssat486.DssatSite`, whose module imports CERES-Maize at its top; the
import check of :func:`table_series` is a strict expected failure until ``DssatSite`` and
``dssat_soil_values`` live in a crop-neutral module.

* data-free: the maize defaults (:data:`CERES_FREE_RUN`, the record's ``c4``), the day's params, morning
  state and forcing of a synthetic maize treatment equal the old construction (``day_params``,
  ``initial_state`` with ``CeresMaizeState.initial``, the crop forcing with NaN soil water / ``EOP`` /
  ``TRWUP``) leaf for leaf; a stub crop part receives every call :class:`FreeRunInputs` makes of the
  crop; :func:`table_series` on synthetic tables and :func:`simulation_start`, :func:`harvest_option`,
  :func:`check_harvest`, :func:`spam_extinction`, :func:`dssat_data_dir` take no crop model at all;
* with the DSSAT example data (``AGRI_JAX_DSSAT``): the DSSAT-free maize inputs of example treatments
  (:func:`dssat_free_inputs` through ``free_run_inputs(..., ref_out=None)``) have the fingerprints of
  the inputs built before the change (sha256 of every leaf of the params, the morning state, the forcing,
  the series, the extension, the site, the crop's params and forcing, and of two simulations; measured on
  the reference cluster, the simulations with and without ``AGRI_JAX_CHECK``), and :func:`native_soil_series` on the soil values alone gives :func:`native_series` without
  the extinction coefficients.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.crops import MAIZE
from agrijax.models.day_dssat486 import DssatSite, day_params, initial_state
from agrijax.port.run_fortran import DSSAT_ENGINE
from agrijax.processes.crop.ceres_maize import CeresMaizeState
from agrijax.sites import dssat_free_run as fr
from agrijax.sites.dssat_free_run import (
    CERES_FREE_RUN,
    SOIL_VALUES,
    CropPart,
    FreeRunCrop,
    FreeRunInputs,
    check_harvest,
    dssat_data_dir,
    harvest_option,
    simulation_start,
    spam_extinction,
    table_series,
)
from agrijax.testing.conformance._builtin import crop as crop_case

KEP = 0.6854839
N_DAYS = 4
NL = 3


def _site() -> DssatSite:
    ds = np.asarray([10.0, 30.0, 60.0])
    return DssatSite(
        dlayr=np.diff(np.concatenate([[0.0], ds])),
        ds=ds,
        ll=np.full(NL, 0.05),
        dul=np.full(NL, 0.15),
        sat=np.full(NL, 0.35),
        swcn=np.full(NL, 5.0),
        cn=70.0,
        swcon=0.5,
        salb=0.15,
        u=6.0,
    )


def _series(n: int) -> dict[str, np.ndarray]:
    r = np.arange(n, dtype=float)
    return {
        "rain": 2.0 * r,
        "tmax": 25.0 + r,
        "irrigation": np.zeros(n),
        "m_mass": np.zeros(n),
        "m_cover": np.zeros(n),
        "m_new": np.zeros(n),
        "m_watfac": np.full(n, 3.8),
        "mulch_am": np.full(n, 0.8),
        "mulch_extfac": np.full(n, 0.75),
        "tavg": 18.0 + r,
        "wind_run": np.full(n, 150.0),
        "co2": np.full(n, 330.0),
        "srad": 20.0 - r,
        "tmax_w": 25.0 + r,
        "tmin_w": 12.0 + r,
    }


def _forcing_crop(n: int):
    days = np.asarray([1982100 + i for i in range(n)], dtype=np.int64)
    return fr._ceres_weather_forcing(_series(n), days, 29.6, NL)


def _inputs(**kw) -> FreeRunInputs:
    base = {
        "key": "SYNTH_t01",
        "exp": "SYNTH",
        "trno": 1,
        "out": None,
        "cultivar": "IB0035",
        "params_crop": crop_case.params(jnp.float64, crop_case.START + 5),
        "forcing_crop": _forcing_crop(N_DAYS),
        "summary": {},
        "nl": NL,
        "mesev": "R",
        "site": _site(),
        "soildyn": False,
        "series": _series(N_DAYS),
        "sw0": np.asarray([0.1, 0.12, 0.14]),
        "snow0": 0.0,
        "mulch0": 0.0,
        "mulch_evap0": 0.0,
        "ksevap": KEP,
    }
    return FreeRunInputs(**{**base, **kw})


def _same(a, b) -> None:
    la, ta = jax.tree.flatten(a)
    lb, tb = jax.tree.flatten(b)
    assert ta == tb
    for x, y in zip(la, lb, strict=True):
        x, y = np.asarray(x), np.asarray(y)
        assert x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y, equal_nan=True)


# ------------------------------------------------------------------------------ maize: as before
def test_maize_is_the_default_crop_part():
    x = _inputs()
    assert x.crop is CERES_FREE_RUN and x.part is CERES_FREE_RUN and x.record is MAIZE
    assert MAIZE.free_run_crop is CERES_FREE_RUN and fr.FREE_RUN_CROP is CERES_FREE_RUN
    assert x.c4 is MAIZE.c4 is True and x.ktrans == KEP
    assert CERES_FREE_RUN.params_class() is type(x.params_crop)
    assert CERES_FREE_RUN.stage_output == "istage"
    assert dict(CERES_FREE_RUN.end_values) == {"HWAM": "gwad", "CWAM": "cwad", "H#AM": "g_ad"}
    assert CERES_FREE_RUN.hourly is None
    assert CERES_FREE_RUN.model("R") is fr._season_model("R") and fr.season_model("R") is fr._season_model(
        "R"
    )
    # the former private names stay
    assert fr._CropPart is CropPart and fr._table_series is table_series
    assert fr._sim_start is simulation_start and fr._crop_part is fr.reference_crop_part


def test_maize_params_state_and_forcing_are_the_old_ones():
    x = _inputs()
    p = x.params()
    old_p = day_params(x.site, x.params_crop, ksevap=KEP, ktrans=KEP, soil_values=SOIL_VALUES, c4=True)
    _same(p, old_p)
    # the old FreeRunInputs.state: the soil parts and CERES-Maize's morning state
    from agrijax.models.day_dssat486 import dssat_soil_values, site_soil_record
    from agrijax.processes.soil_water.bucket import BucketState
    from agrijax.processes.soil_water.bucket_evap import SoilEvapState
    from agrijax.processes.water_supply import RootwuState

    sw0 = jnp.asarray(dssat_soil_values(x.sw0, SOIL_VALUES))
    b = BucketState.initial(
        sw0,
        soil_prop=site_soil_record(x.site, SOIL_VALUES),
        snow=0.0,
        mulch_wat=0.0,
        mulch_evap_prev=0.0,
        dtype=jnp.float64,
    )
    soil = p["soil"].soil
    se = SoilEvapState.initial(sw0, soil.dlayr, soil.ds, soil.dul, soil.ll, p["evap"].u)
    old_s = initial_state(
        bucket=b,
        soil_evap=se,
        crop=CeresMaizeState.initial(p["crop"], 1),
        rootwu=RootwuState.initial(1, NL, jnp.float64),
        salb=p["albedo"].salb,
        storage0=jnp.sum(sw0 * soil.dlayr),
    )
    _same(x.state(), old_s)
    _same(x.state(p), old_s)
    # the forcing: the crop entry is the padded crop forcing with the day's own water terms
    f = x.forcing(N_DAYS + 3)
    assert list(f) == ["crop", "soil", "spam", "soil_dyn"]
    fc = jax.tree.map(lambda a: jnp.asarray(fr._pad(np.asarray(a), N_DAYS + 3)), x.forcing_crop)
    fc = fc.replace(
        sw=jnp.full_like(fc.sw, jnp.nan),
        eop=jnp.full_like(fc.eop, jnp.nan),
        trwup=jnp.full_like(fc.trwup, jnp.nan),
    )
    _same(f["crop"], fc)
    assert x.published() == {
        n: float(np.asarray(getattr(x.params_crop.cultivar, fr.CULTIVAR_FIELDS[n]))) for n in MAIZE.cultivar
    }


def test_maize_weather_forcing_equals_the_extension_forcing():
    """The two CERES-Maize crop forcings from the series (the DSSAT-free season, the reference run's
    extension days) are the same tree for the same days."""
    days = np.asarray([1982100 + i for i in range(N_DAYS)], dtype=np.int64)
    a = fr._ceres_weather_forcing(_series(N_DAYS), days, 29.6, NL)
    b = fr.crop_extension(_forcing_crop(2), _series(N_DAYS), days.tolist(), 29.6)
    _same(a, b)


# ------------------------------------------------------------------------------ a stub crop part
class _Calls(list):
    def mark(self, name, value):
        self.append(name)
        return value


def _stub(calls: _Calls) -> FreeRunCrop:
    def boom(*_a, **_k):
        raise AssertionError("not on this path")

    return FreeRunCrop(
        record=dataclasses.replace(MAIZE, code="ZZ", c4=False),
        params_type="builtins.dict",
        reference=boom,
        read_inp=boom,
        native_cultivar=boom,
        native_params=boom,
        extinction=boom,
        weather_forcing=boom,
        extension=boom,
        forcing=lambda base, fc: calls.mark("forcing", {"stub_crop": fc, **base}),
        day_params=lambda site, pc, **kw: calls.mark(
            "day_params", {**day_params(site, crop_case.params(jnp.float64, crop_case.START + 5), **kw)}
        ),
        initial_state=lambda p, soil: calls.mark("initial_state", {"soil": soil}),
        model=boom,
        build_model=boom,
        published=lambda pc: calls.mark("published", {"A": 1.0}),
        with_cultivar=lambda p, v: calls.mark("with_cultivar", p),
        unsupported=boom,
        stage_output="stage",
        end_values={},
    )


def test_free_run_inputs_route_every_crop_call_to_the_crop_part():
    calls = _Calls()
    x = _inputs(crop=_stub(calls), params_crop={"a": 1}, ksevap=-99.0, ktrans=0.5)
    assert x.c4 is False  # the stub record's
    assert x.part.params_class() is dict
    p = x.params()
    assert p["spam"].c4 is False and float(p["spam"].ktrans) == 0.5 and float(p["spam"].ksevap) == -99.0
    s = x.state(p)
    assert set(s["soil"]) == {"bucket", "soil_evap", "rootwu", "salb", "storage0"}
    f = x.forcing(N_DAYS + 2)
    assert set(f) == {"stub_crop", "soil", "spam", "soil_dyn"} and f["stub_crop"].yrdoy.shape == (N_DAYS + 2,)
    assert x.published() == {"A": 1.0}
    assert calls == ["day_params", "initial_state", "forcing", "published"]


# ------------------------------------------------------------------------------ crop-neutral helpers
def _save(path: Path, dates: np.ndarray, **values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = dates.shape[0]
    np.savez(
        path,
        **{"meta.routine": "X", "meta.phase": 0, "meta.which": "in", "meta.json": json.dumps({})},
        date=dates,
        call=np.zeros(n, np.int64),
        seq=np.arange(n),
        n_calls=np.ones(n, np.int64),
        **{f"v.{k}": np.asarray(v) for k, v in values.items()},
    )


def _tables(root: Path, key: str, dates: np.ndarray) -> None:
    n = dates.shape[0]
    st = _site()
    lay = lambda v: np.broadcast_to(np.asarray(v, dtype=np.float32), (n, NL)).copy()  # noqa: E731
    sca = lambda v: np.full(n, v, dtype=np.float32)  # noqa: E731
    soil = {f"SP_{k.upper()}": lay(getattr(st, k)) for k in fr.SOILPROP}
    d = root / fr.DSW_TABLES / key
    _save(
        d / "wb_rate_in.npz",
        dates,
        SP_NLAYR=np.full(n, NL),
        SP_CN=sca(st.cn),
        SP_SWCON=sca(st.swcon),
        MEINF=np.full(n, "R"),
        ACTWTD=sca(1000.0),
        RAIN=sca(1.5),
        TMAX=sca(28.0),
        IRRAMT=sca(0.0),
        M_MASS=sca(0.0),
        M_COVER=sca(0.0),
        M_NEW=sca(0.0),
        M_WATFAC=sca(3.8),
        SW=lay([0.1, 0.12, 0.14]),
        SNOW=sca(0.0),
        **soil,
    )
    # WATBAL INTEGR's SOILPROP, every field (the day's record at the INTEGR exit is read from it)
    _save(d / "wb_integr_in.npz", dates, **soil, SP_CN=sca(st.cn), SP_SWCON=sca(st.swcon))
    _save(d / "mulch_rate_in.npz", dates, MULCHWAT=sca(0.0), MULCHEVAP=sca(0.0))
    _save(d / "wb_seasinit_in.npz", dates[:1], **{k: v[:1] for k, v in soil.items()}, SP_CN=sca(st.cn)[:1],
          SP_SWCON=sca(st.swcon)[:1])  # fmt: skip
    _save(
        root / fr.SPAM_TABLES / f"{key}_spam_in.npz",
        dates,
        MESEV=np.full(n, "S"),
        SALB_S=sca(st.salb),
        U_S=sca(st.u),
        MULCH_AM=sca(0.8),
        MUL_EXTFAC=sca(0.75),
        TAVG_W=sca(20.0),
        WINDSP_W=sca(150.0),
        CO2_W=sca(330.0),
        SRAD_W=sca(18.0),
        TMAX_W=sca(28.0),
        TMIN_W=sca(14.0),
        KSEVAP=sca(-99.0),
        KTRANS=sca(0.5),
    )


def test_table_series_takes_a_stub_crop_part(tmp_path):
    """No crop parameters at all (``params=None``): the tables and the days and layers of the crop part."""
    dates = np.asarray([1982100 + i for i in range(N_DAYS)], dtype=np.int64)
    _tables(tmp_path, "SYNTH_t01", dates)
    part = CropPart(None, None, None, {}, dates, tmp_path / "x.WTH", tmp_path / "x.INP", 29.6, NL)
    t = table_series("SYNTH_t01", part, tmp_path)
    assert (t["nl"], t["mesev"], t["soildyn"]) == (NL, "S", False)
    assert (t["ksevap"], t["ktrans"]) == (-99.0, 0.5)
    np.testing.assert_array_equal(t["series"]["rain"], np.full(N_DAYS, 1.5))
    assert t["site"].cn == 70.0 and t["notes"]["source"] == "tables"
    with pytest.raises(ValueError, match=r"2 in DSSAT48\.INP"):
        table_series("SYNTH_t01", dataclasses.replace(part, nl=2), tmp_path)
    with pytest.raises(ValueError, match="KSEVAP"):
        spam_extinction("SYNTH_t01", {"KSEVAP": np.asarray([-99.0, 0.6]), "KTRANS": np.asarray([0.5, 0.5])})


def test_filex_helpers_take_no_crop(tmp_path):
    x = {
        "TREATMENTS": [
            {"N": 1, "CU": 1, "FL": 1, "MP": 1, "SM": 1},
            {"N": 2, "CU": 1, "FL": 1, "MP": 1, "SM": 2},
        ],
        "PLANTING DETAILS": {1: {"PDATE": 82057}},
        "SIMULATION CONTROLS": {
            1: {"GENERAL": {"SDATE": 82056}, "MANAGEMENT": {"HARVS": "R"}},
            2: {"GENERAL": {"SDATE": 82050}, "MANAGEMENT": {"HARVS": ""}},
        },
    }
    assert simulation_start(x, 1, 1982001) == 1982056 and simulation_start(x, 2, 1982001) == 1982050
    assert harvest_option(x, 1) == "R" and harvest_option(x, 2) == "M"
    days = np.asarray([1982056, 1982057])
    check_harvest("K", "R", {"HDAT": 1982057.0}, days)
    check_harvest("K", "M", {}, days)
    with pytest.raises(ValueError, match="HARVS = R"):
        check_harvest("K", "R", {"HDAT": 1982100.0}, days)
    (tmp_path / "Data" / "Genotype").mkdir(parents=True)
    assert dssat_data_dir(tmp_path) == tmp_path / "Data"


# ------------------------------------------------------------------------------ the imports of the helpers
_CERES = "agrijax.processes.crop.ceres_maize"


def _imports_ceres(code: str, *args: str) -> bool:
    """Whether ``code`` (run in a fresh interpreter, ``sys.argv[1:]`` = ``args``) imports CERES-Maize."""
    import subprocess
    import sys

    probe = f"{code}\nimport sys\nprint('CERES' if {_CERES!r} in sys.modules else 'NONE')"
    r = subprocess.run(
        [sys.executable, "-c", probe, *args], capture_output=True, text=True, check=False, timeout=300
    )
    assert r.returncode == 0, r.stderr
    return r.stdout.strip().splitlines()[-1] == "CERES"


def test_filex_helpers_do_not_import_ceres_maize():
    code = """
import numpy as np
from agrijax.sites.dssat_free_run import check_harvest, harvest_option, simulation_start, spam_extinction
x = {"TREATMENTS": [{"N": 1, "SM": 1}], "PLANTING DETAILS": {1: {"PDATE": 82057}},
     "SIMULATION CONTROLS": {1: {"GENERAL": {"SDATE": 82056}, "MANAGEMENT": {"HARVS": "R"}}}}
assert simulation_start(x, 1, 1982001) == 1982056 and harvest_option(x, 1) == "R"
check_harvest("K", "R", {"HDAT": 1982057.0}, np.asarray([1982056, 1982057]))
spam_extinction("K", {"KSEVAP": np.asarray([-99.0, -99.0]), "KTRANS": np.asarray([0.5, 0.5])})
"""
    assert not _imports_ceres(code)


@pytest.mark.xfail(
    strict=True, reason="DssatSite lives in models.day_dssat486, which imports CERES-Maize at its top"
)
def test_table_series_does_not_import_ceres_maize(tmp_path):
    dates = np.asarray([1982100 + i for i in range(N_DAYS)], dtype=np.int64)
    _tables(tmp_path, "SYNTH_t01", dates)
    code = f"""
import sys
from pathlib import Path
import numpy as np
from agrijax.sites.dssat_free_run import CropPart, table_series
root = Path(sys.argv[1])
dates = np.asarray({dates.tolist()}, dtype=np.int64)
part = CropPart(None, None, None, {{}}, dates, root / "x.WTH", root / "x.INP", 29.6, {NL})
assert table_series("SYNTH_t01", part, root)["nl"] == {NL}
"""
    assert not _imports_ceres(code, str(tmp_path))


# ------------------------------------------------------------------------------ data: the fingerprints
#: fingerprints of the DSSAT-free maize inputs measured on the code before the crop part;
#: default tier the first two runs, the slow tier all. Re-measured when the soil record moved into the
#: state and the soil-dynamics series into the forcing (the end-of-day thickness series left the
#: forcing) and the site took the soil file's BD and OC: with those leaves left out, the trees and
#: simulations hash as before, run by run
FINGERPRINTS: dict[str, dict[str, str]] = {
    "IUAF9901_t01": {
        "params": "fa997c02d3ab4469",
        "state": "1f5243cdfa35009f",
        "forcing": "d5d5ab857727ba32",
        "series": "eec23e0f254589f6",
        "extension": "18e0af6529e80b71",
        "site": "53b5fc6924d4f044",
        "crop": "367b73e3b477bf06",
        "simulate": "75f396c20b590e69",
        "simulate_cul": "1aed3321bd30b055",
    },
    "SIAZ9501_t01": {
        "params": "d4872b3d721f36e3",
        "state": "227372b7820cd797",
        "forcing": "fd12c151049e7857",
        "series": "445db506e31e750b",
        "extension": "c1fcca343640c8f7",
        "site": "8c5b1bce9bd2f029",
        "crop": "5c7218813dea1f96",
        "simulate": "2fdb06138aebb631",
        "simulate_cul": "52908e96a5746c6f",
    },
    "UFGA8201_t03": {
        "params": "8f7d89bd42644660",
        "state": "57d5a328131fde56",
        "forcing": "875c1ab0ed7afc39",
        "series": "eaabe296df4843a2",
        "extension": "8d05c23b28d3ef24",
        "site": "3ac07f0fc2f0abf8",
        "crop": "362706f7f9866c0e",
        "simulate": "234d6be32260088c",
        "simulate_cul": "5602140de233cb57",
    },
    "IBWA8301_t01": {
        "params": "146579e1dd0cee83",
        "state": "6766110408682cac",
        "forcing": "a16221bfc92c2af5",
        "series": "36a401f5cfdf9b7e",
        "extension": "5afe17ea29706637",
        "site": "702a0ed0ce72eefb",
        "crop": "abe76de74ecd4230",
        "simulate": "7b77fccd6f7cc9a9",
        "simulate_cul": "ffc527f09ff0aad0",
    },
}
#: the simulation fingerprints under ``AGRI_JAX_CHECK=1`` where they differ from the ones above (the
#: runtime write check changes the compiled program, and with it the last bits of a SALUS season),
#: measured on the code before the crop part with the check on; the other runs keep their fingerprints
CHECKED_SIMULATIONS: dict[str, dict[str, str]] = {
    "SIAZ9501_t01": {"simulate": "041bda8151858cc6", "simulate_cul": "8d260911772d8f74"},
}
#: the scalar fields and summaries of the same runs
SCALARS = {
    "IUAF9901_t01": [11, "R", False, 0.6854838728904724, 0.6854838728904724, True, "R", "IB1052", 190, 60],
    "SIAZ9501_t01": [7, "S", False, 0.6854838728904724, 0.6854838728904724, True, "M", "ZA0002", 143, 60],
    "UFGA8201_t03": [9, "R", False, 0.6854838728904724, 0.6854838728904724, True, "M", "IB0035", 130, 60],
    "IBWA8301_t01": [9, "R", False, 0.6854838728904724, 0.6854838728904724, True, "M", "IB0063", 145, 8],
}
_EXAMPLES = DSSAT_ENGINE / "example_data"


def _digest(tree) -> str:
    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    h = hashlib.sha256()
    for p, v in flat:
        a = np.asarray(v)
        h.update(jax.tree_util.keystr(p).encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def _free(key: str) -> FreeRunInputs:
    exp, t = key.split("_t")
    return fr.free_run_inputs(
        _EXAMPLES / "Maize" / f"{exp}.MZX",
        int(t),
        None,
        source="native",
        extend_days=60,
        weather_dir=_EXAMPLES / "Weather",
        soil_dirs=[_EXAMPLES / "Maize", _EXAMPLES / "Soil"],
    )


_DATA = [
    pytest.mark.allow_skip(reason="needs the DSSAT example data of the engine (AGRI_JAX_DSSAT)"),
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the free-run inputs are float64"),
]


@pytest.mark.parametrize(
    "key",
    [
        "IUAF9901_t01",
        "SIAZ9501_t01",
        pytest.param("UFGA8201_t03", marks=pytest.mark.slow),
        pytest.param("IBWA8301_t01", marks=pytest.mark.slow),
    ],
)
@_DATA[0]
@_DATA[1]
def test_maize_dssat_free_inputs_are_bit_identical(key):
    if not (_EXAMPLES / "Maize").is_dir():
        pytest.skip(f"no DSSAT example data under {DSSAT_ENGINE}")
    x = _free(key)
    assert x.crop is CERES_FREE_RUN
    got = {
        "params": _digest(x.params()),
        "state": _digest(x.state()),
        "forcing": _digest(x.forcing(x.n_days + 70)),
        "series": _digest(x.series),
        "extension": _digest(x.extension),
        "site": _digest(x.site.__dict__),
        "crop": _digest((x.params_crop, x.forcing_crop, x.extension_crop)),
        "simulate": _digest(x.simulate(pad_days=20)),
        "simulate_cul": _digest(x.simulate({"G2": 700.0, "P1": 200.0})),
    }
    want = dict(FINGERPRINTS[key])
    if os.environ.get("AGRI_JAX_CHECK", "").strip() not in ("", "0"):
        want.update(CHECKED_SIMULATIONS.get(key, {}))
    assert got == want
    scalars = [x.nl, x.mesev, x.soildyn, x.ksevap, x.ktrans, x.c4, x.harvest, x.cultivar, x.n_days, x.n_ext]
    assert scalars == SCALARS[key]


@_DATA[0]
@_DATA[1]
def test_native_soil_series_needs_only_the_soil_values():
    if not (_EXAMPLES / "Maize").is_dir():
        pytest.skip(f"no DSSAT example data under {DSSAT_ENGINE}")
    from agrijax.io.dssat import read_filex

    fx = _EXAMPLES / "Maize" / "UFGA8201.MZX"
    x = read_filex(fx)
    soil_dirs = [_EXAMPLES / "Maize", _EXAMPLES / "Soil"]
    gen = dssat_data_dir(DSSAT_ENGINE) / "Genotype"
    inp = fr.native_inp(x, 1, soil_dirs, gen / MAIZE.cul)
    days = np.asarray([1982056 + i for i in range(10)], dtype=np.int64)
    wth = _EXAMPLES / "Weather" / "UFGA8201.WTH"
    std = dssat_data_dir(DSSAT_ENGINE) / "StandardData"
    full = fr.native_series(fx, 1, days, inp, wth, soil_dirs, std, gen / MAIZE.eco)
    soil_only = {k: inp[k] for k in ("ds", "ll", "dul", "sat")}  # no cultivar: nothing of the crop
    neutral = fr.native_soil_series(fx, 1, days, soil_only, wth, soil_dirs, std)
    assert set(full) - set(neutral) == {"ksevap", "ktrans"}
    arrays = ["series", "sw0"]
    _same({k: full[k] for k in arrays}, {k: neutral[k] for k in arrays})
    for k in set(neutral) - {*arrays, "site", "notes"}:
        assert full[k] == neutral[k], k
    assert full["notes"] == neutral["notes"] and _digest(full["site"].__dict__) == _digest(
        neutral["site"].__dict__
    )
