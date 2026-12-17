"""The crop threaded through the facade (no data, no DSSAT): every former maize site reads the crop
record of its experiment, season, scenario set or run, and the maize record gives the same objects as
the constants it replaces (identity tests, as for ``agrijax.dssat.CULTIVAR``).

* the stage table (:attr:`agrijax.crops.CropModel.stage_table`) is today's ``facade_weather.STAGE_NAMES``
  / ``_ISTAGE_FIRST`` and ``facade_export._EMERGENCE_STAGE``, and the silking / maturity codes of the
  record and of the season readout;
* the derivative-free set (``facade_grad.EXPERIMENTAL``) is the maize adapter's ``DERIVATIVE_FREE``;
* the export's run header, crop code, model, source text and the columns not written are the run's
  crop's (maize: the former constants);
* a made-up crop record reaches each site: the morning stage, the emergence date, the run header, the
  derivative-free labels and the units of the gradient, the cultivar point and samples.
"""

from __future__ import annotations

import dataclasses
import sys
import types

import numpy as np
import pandas as pd
import pytest

from agrijax import dssat as ajd
from agrijax import facade_export as fx
from agrijax import facade_grad as fg
from agrijax import facade_swap as fs
from agrijax import facade_weather as fw
from agrijax.calib.space import ParamSpace, ParamSpec
from agrijax.calib.trust import gradient_plan as trust_plan
from agrijax.crops import MAIZE, Stage

#: the constants the stage table replaces, as they were (facade_weather, facade_export)
OLD_STAGE_NAMES = {
    7: "before sowing / sowing day",
    8: "sowing to germination",
    9: "germination to emergence",
    1: "emergence to end of juvenile",
    2: "end of juvenile to tassel initiation",
    3: "tassel initiation to silking",
    4: "silking to beginning of grain fill",
    5: "effective grain filling",
    6: "end of grain fill to maturity",
    10: "after maturity",
}
OLD_ISTAGE_FIRST, OLD_EMERGENCE_STAGE = 7, 1
OLD_EXPERIMENTAL = ("P1", "P2", "P5", "PHINT")
OLD_OUT_NOT_WRITTEN = {
    "PlantGro.OUT": tuple(
        "VWAD GWGD HIAD P#AD NSTD PST1A PST2A KSTD LN%D SH%D HIPD PWDD PWTD SLAD CHTD CWID RL1D RL2D RL3D "
        "RL4D RL5D RL6D RL7D RL8D RL9D CDAD LDAD SDAD SNW0C SNW1C".split()
    ),
    "SoilWat.OUT": tuple(
        "SWXD ROFC DRNC PREC IR#C IRRC LATFC DTWT DTWTM MWTD TDFD TDFC ROFD ROSD SW1D SW2D SW3D SW4D SW5D "
        "SW6D SW7D SW8D SW9D".split()
    ),
}
OLD_AGRIJAX_SOURCE = (
    "Agri-JAX, translated from the DSSAT-CSM v4.8.6 source code (BSD-3; notice retained) into pure JAX "
    "process functions, and validated against DSSAT-CSM outputs; the DSSAT-CSM v4.8.6 maize model "
    "(CERES-Maize), nitrogen off"
)


# ------------------------------------------------------------------------------ maize: the same objects
def test_maize_stage_table_is_the_old_constants():
    assert MAIZE.stage_names == OLD_STAGE_NAMES and list(MAIZE.stage_names) == list(OLD_STAGE_NAMES)
    assert fw.STAGE_NAMES == OLD_STAGE_NAMES and list(fw.STAGE_NAMES) == list(OLD_STAGE_NAMES)
    assert MAIZE.first_stage == OLD_ISTAGE_FIRST
    assert MAIZE.stage("EDAT") == OLD_EMERGENCE_STAGE == fx._EMERGENCE_STAGE
    assert (MAIZE.stage("ADAT"), MAIZE.stage("MDAT")) == MAIZE.stages == (ajd._SILKING, ajd._MATURITY)
    from agrijax.calib import ceres, dssat_day

    assert (dssat_day.ISTAGE_EMERGENCE, dssat_day.ISTAGE_SILKING, dssat_day.ISTAGE_MATURITY) == (
        MAIZE.stage("EDAT"),
        MAIZE.stage("ADAT"),
        MAIZE.stage("MDAT"),
    )
    assert MAIZE.stages == (ceres.ISTAGE_SILKING_OUT, ceres.ISTAGE_MATURITY_OUT)
    with pytest.raises(KeyError, match="HDAT"):
        MAIZE.stage("HDAT")
    np.testing.assert_array_equal(fw._morning_stage(np.asarray([7, 8, 1])), [7, 7, 8])


def test_stage_table_is_checked():
    with pytest.raises(ValueError, match="repeat"):
        dataclasses.replace(MAIZE, stage_table=(*MAIZE.stage_table, Stage(7, "again")))
    with pytest.raises(ValueError, match="ADAT / MDAT"):
        dataclasses.replace(MAIZE, stages=(5, 10))
    with pytest.raises(ValueError, match="two stages"):
        dataclasses.replace(MAIZE, stage_table=(*MAIZE.stage_table, Stage(11, "x", "MDAT")))


def test_maize_derivative_free_set_is_the_adapter_s():
    from agrijax.calib.ceres import CERES_DERIVATIVE_FREE, DERIVATIVE_FREE

    assert fg.EXPERIMENTAL == OLD_EXPERIMENTAL
    assert fg.EXPERIMENTAL is MAIZE.derivative_free is DERIVATIVE_FREE is CERES_DERIVATIVE_FREE
    assert fg._note(MAIZE) == (
        "Derivatives through phenology events (P1, P2, P5, PHINT) are experimental; "
        "'validated gradient' holds at this point and at the scan's resolution."
    )
    with pytest.raises(AttributeError):
        fg.NOT_A_NAME  # noqa: B018


def test_maize_export_constants_are_the_old_ones():
    assert (
        fx.OUT_NOT_WRITTEN == OLD_OUT_NOT_WRITTEN and fx.OUT_NOT_WRITTEN is fx.OUT_NOT_WRITTEN_BY_CROP["MZ"]
    )
    assert fx._AGRIJAX_SOURCE == OLD_AGRIJAX_SOURCE == fx._agrijax_source(MAIZE)
    assert (fx._CROP, fx._MODEL, fx._CROP_NAME) == ("MZ", "MZCER048", "Maize")
    assert fx._not_written(MAIZE, "PlantGro.OUT") is fx.OUT_NOT_WRITTEN["PlantGro.OUT"]


def test_maize_soil_evaporation_keys_are_the_day_s():
    from agrijax.models import day_dssat486

    assert (
        fs._evaporation_keys() is MAIZE.day_model.SOIL_EVAPORATION_KEYS is day_dssat486.SOIL_EVAPORATION_KEYS
    )
    assert [a.key for a in fs.ALTERNATIVES] == [day_dssat486.SOIL_EVAPORATION_KEYS[m] for m in ("R", "S")]


def test_maize_record_is_every_default():
    from agrijax.calib import dssat_day
    from agrijax.sites.dssat_free_run import CERES_FREE_RUN

    for cls in (ajd.Season, ajd.Scenarios, ajd.Reference, ajd.BatchResult, ajd.DssatBatch, fx._Run):
        assert {f.name: f.default for f in dataclasses.fields(cls)}["crop"] is MAIZE, cls
    for cls in (fg.Gradient, fg.Sensitivity):
        assert {f.name: f.default for f in dataclasses.fields(cls)}["crop"] is MAIZE, cls
    assert MAIZE.readout is dssat_day and MAIZE.day_simulator is dssat_day.DaySimulator
    assert MAIZE.free_run_crop is CERES_FREE_RUN and CERES_FREE_RUN.record is MAIZE


# ------------------------------------------------------------------------------ a made-up crop reaches each site
_ADAPTER = "agrijax_test_stub_adapter"


@pytest.fixture
def zz(monkeypatch):
    """A made-up crop: its own codes, names, stage table, two cultivar coefficients and an adapter."""
    specs = {
        "AA": ParamSpec("cultivar.aa", 0.0, 10.0, "d", "test", label="AA"),
        "BB": ParamSpec("cultivar.bb", 1.0, 3.0, "g m-2", "test", label="BB"),
    }
    mod = types.ModuleType(_ADAPTER)
    mod.DEFAULT = ("AA", "BB")
    mod.DERIVATIVE_FREE = ("AA",)
    mod.space = lambda names=None: ParamSpace([specs[n] for n in (names or mod.DEFAULT)])
    mod.gradient_plan = lambda report, treatments=None, *, allow_gradient=(): trust_plan(
        report, treatments, derivative_free=[n for n in mod.DERIVATIVE_FREE if n not in allow_gradient]
    )
    monkeypatch.setitem(sys.modules, _ADAPTER, mod)
    return dataclasses.replace(
        MAIZE,
        code="ZZ",
        name="Zea",
        model="ZZGRO048",
        implementation="ZZ-model",
        cultivar=("AA", "BB"),
        stages=(51, 59),
        stage_table=(Stage(40, "before sowing"), Stage(41, "emerged", "EDAT"), Stage(51, "R1", "ADAT"),
                     Stage(59, "R7", "MDAT")),
        calibration=_ADAPTER,
        c4=False,
    )  # fmt: skip


def test_weather_calendar_reads_the_crop_stage_table(zz):
    np.testing.assert_array_equal(fw._morning_stage(np.asarray([41, 51, 59]), zz), [40, 41, 51])
    assert zz.stage_names == {40: "before sowing", 41: "emerged", 51: "R1", 59: "R7"}


def test_export_reads_the_run_crop(zz):
    daily = pd.DataFrame({"yrdoy": [1982100, 1982101, 1982102]})
    season = types.SimpleNamespace(
        crop=zz, outputs={"istage": np.asarray([40, 41, 41])}, inputs=types.SimpleNamespace(summary={})
    )
    assert fx._season_dates(season, daily)[1] == 1982101  # the first day of zz's EDAT stage
    r = fx._Run("Agri-JAX", "X_t01", "X", 1, None, {}, {}, daily, crop=zz)
    block = fx._run_block(1, r)
    assert (
        block[1] == " MODEL          : ZZGRO048 - Zea"
        and "ZZGRO048" in block[0]
        and block[4].endswith("ZZGRO048")
    )
    assert (
        fx._season_summary_rows([r])[0]["CR"] == "ZZ"
        and fx._season_summary_rows([r])[0]["MODEL"] == "ZZGRO048"
    )
    assert "zea model (ZZ-model)" in fx._source_line([r])
    assert fx._cultivar_names([r]) == ["AA", "BB"]
    assert fx._cul_names([zz]) == "AA ... BB are the cultivar coefficients (names of MZCER048.CUL)"
    with pytest.raises(ValueError, match="no DSSAT output layout for crop ZZ"):
        fx._not_written(zz, "PlantGro.OUT")
    # a crop with its own output layout and its own meaning of a series (as a second crop would add)
    yy = dataclasses.replace(zz, code="YY")
    layout = {"PlantGro.OUT": ("NWAD",), "SoilWat.OUT": ()}
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(fx.OUT_NOT_WRITTEN_BY_CROP, "YY", layout)
        mp.setitem(fx.SERIES_NAMES_BY_CROP, "YY", {"gwad": "seed weight (SDWT)"})
        assert fx._not_written(yy, "PlantGro.OUT") == ("NWAD",)
        ry = fx._Run("Agri-JAX", "X_t01", "X", 1, None, {}, {}, daily, crop=yy)
        assert (
            fx._long_name("gwad", [ry]) == "seed weight (SDWT)"
            and fx._long_name("gwad", [r]) == "grain weight"
        )


def test_gradient_reads_the_crop_adapter(zz):
    # point and samples: the crop's cultivar names
    np.testing.assert_array_equal(fg._point({"AA": 1.0, "BB": 2.0}, {"BB": 2.5}, zz), [1.0, 2.5])
    with pytest.raises(ValueError, match=r"known: \['AA', 'BB'\]"):
        fg._point({"AA": 1.0, "BB": 2.0}, {"P1": 1.0}, zz)
    np.testing.assert_array_equal(
        ajd._samples({"BB": [2.0, 3.0]}, {"AA": 1.0, "BB": 2.0}, zz.cultivar), [[1, 2], [1, 3]]
    )
    # labels: the adapter's derivative-free set and plan; units: the adapter's specs
    shape = (1, 1, 2)
    raw = {
        "class": np.full(shape, "smooth", dtype=object),
        "level": np.full(shape, 3),
        "n_jumps": np.zeros(shape, dtype=int),
    }
    lab, trust, _ = fg._labels(raw, ["AA", "BB"], ["HWAM"], ["season"], zz)
    assert trust == {"AA": fg.LABEL_EXPERIMENTAL, "BB": fg.LABEL_VALIDATED}
    assert list(lab[0, 0]) == [fg.LABEL_EXPERIMENTAL, fg.LABEL_VALIDATED]
    assert fg._note(zz).startswith("Derivatives through phenology events (AA) are experimental")
    assert zz.derivative_free == ("AA",)


# ------------------------------------------------------------------------------ the weather hook and P16
@dataclasses.dataclass(frozen=True)
class _Rec:
    """A stand-in forcing record: named arrays with ``replace``."""

    tmax: object = None
    tmin: object = None
    srad: object = None
    rain: object = None
    irrigation: object = None
    tavg: object = None

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)


def _day_forcing(t: int):
    """One day's forcing of one sample (shape ``[1]``) of a P16 day, laid out as the contract binds it:
    ``"hourly"`` is the :class:`~agrijax.iface.surface.DssatHourlyWeather` record (here HMET on the
    day's unperturbed weather), ``"hourly_inputs"`` the weather-independent HMET inputs."""
    import jax.numpy as jnp

    from agrijax.forcing.dssat_hourly import dssat_hourly_weather, hourly_geometry
    from agrijax.sites.dssat_free_run import hourly_entry

    g = hourly_geometry(np.asarray([100, 101, 102]), 29.6)
    geom_t = type(g)(**{k: np.asarray(getattr(g, k))[t] if np.ndim(getattr(g, k)) else getattr(g, k) for k in g.__dataclass_fields__})  # fmt: skip
    a = lambda v: jnp.asarray([v], dtype=jnp.float64)  # noqa: E731
    wx = _Rec(tmax=a(28.0 + t), tmin=a(14.0), srad=a(18.0 + t), tavg=a(21.0))
    inputs = hourly_entry(geom_t, a(np.nan), a(12.0), a(150.0))
    hw = dssat_hourly_weather(
        geom_t, wx.tmax, wx.tmin, wx.srad, inputs["par"], inputs["tdew"], inputs["windsp"]
    )
    return {
        "soil": _Rec(rain=a(0.0), irrigation=a(0.0), tmax=a(28.0 + t)),
        "spam": {"weather": wx},
        "crop": _Rec(tmax=a(28.0 + t), tmin=a(14.0), srad=a(18.0 + t)),
        "hourly": hw,
        "hourly_inputs": inputs,
    }


@pytest.mark.allow_skip(reason="the central differences are taken in float64 (CI float32 pass)")
@pytest.mark.skipif(not __import__("jax").config.jax_enable_x64, reason="central differences in float64")
def test_the_weather_hook_reaches_the_hourly_weather_of_a_p16_day():
    """With the crop part's ``hourly`` (:func:`~agrijax.sites.dssat_free_run.reevaluate_hourly`) the hook
    recomputes ``HMET`` from the perturbed daily weather: the derivative of the hourly drivers with
    respect to a day's ``TMAX`` / ``SRAD`` delta equals central differences; the maize hook is
    :func:`facade_weather._hook` itself and leaves the hourly entry as it was."""
    import jax
    import jax.numpy as jnp

    from agrijax.forcing.dssat_hourly import dssat_hourly_weather
    from agrijax.iface.surface import DssatHourlyWeather
    from agrijax.sites.dssat_free_run import reevaluate_hourly

    t = 1
    f = _day_forcing(t)
    wts = jnp.full((1, 3, 2), 0.5)
    hook = fw.hourly_hook(reevaluate_hourly)

    def out(delta, h=hook):
        g = h(f, t, jnp.asarray([0]), delta, wts)["hourly"]
        return jnp.sum(g.tairhr) + jnp.sum(g.radhr) + jnp.sum(g.parhr)

    zero = jnp.zeros((1, 3, len(fw.VARIABLES)))
    # unperturbed: HMET on the day's own weather
    hi = f["hourly_inputs"]
    ref = dssat_hourly_weather(hi["geometry"], f["spam"]["weather"].tmax, f["spam"]["weather"].tmin,
                               f["spam"]["weather"].srad, hi["par"], hi["tdew"], hi["windsp"])  # fmt: skip
    got = hook(f, t, jnp.asarray([0]), zero, wts)
    assert isinstance(got["hourly"], DssatHourlyWeather) and set(got) == set(f)
    np.testing.assert_array_equal(np.asarray(got["hourly"].tairhr), np.asarray(ref.tairhr))
    grad = jax.grad(out)(zero)
    for v in ("TMAX", "TMIN", "SRAD"):
        k = list(fw.VARIABLES).index(v)
        e = zero.at[0, t, k].set(1.0)
        h = 1e-4
        fd = (out(zero + h * e) - out(zero - h * e)) / (2 * h)
        assert abs(float(grad[0, t, k]) - float(fd)) <= 1e-6 * max(1.0, abs(float(fd))), v
        assert float(grad[0, t, k]) != 0.0, v
        assert float(grad[0, t - 1, k]) == 0.0  # another day's delta does not reach this day
    # the maize hook: the hourly entry is not recomputed
    m = fw._hook(f, t, jnp.asarray([0]), zero.at[0, t, 1].set(1.0), wts)
    assert m["hourly"] is f["hourly"] and float(m["spam"]["weather"].tmax[0]) == 30.0


def test_source_line_names_the_nitrogen_of_each_run():
    def run(nitrogen):
        return fx._Run("Agri-JAX", "UFGA8201_t04", "UFGA8201", 4, None, {}, {}, None, nitrogen=nitrogen)

    off = fx._source_line([run("off")])
    on = fx._source_line([run("ceres")])
    assert off == f"SOURCE Agri-JAX: {OLD_AGRIJAX_SOURCE}"
    assert "nitrogen off" not in on and "nitrogen on (CERES soil nitrogen" in on
    assert "translated from the DSSAT-CSM v4.8.6 source code" in on
    both = fx._source_line([run("off"), run("ceres")])
    assert both.count("SOURCE Agri-JAX") == 2 and "nitrogen off" in both and "nitrogen on" in both
