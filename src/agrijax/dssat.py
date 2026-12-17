"""DSSAT-CSM maize experiments in a few calls: run a season, batch, calibrate, compare with DSSAT.

::

    import agrijax as aj

    exp = aj.dssat.experiment("UFGA8201")   # DSSAT's example experiment (its public files, cached)
    season = exp.run(treatment=4)           # the Agri-JAX DSSAT-CSM v4.8.6 maize day, one season
    scen = exp.scenarios(treatment=4, years=range(1978, 1988), sowing_shift=[-14, 0, 14])
    batch = scen.run(cultivar={"G2": g2_samples})   # every sample on every scenario, batched
    res = aj.calibrate(exp, treatments=[4], holdout=[6])

    ref = exp.reference(treatment=4)        # the original DSSAT program on the same treatment
    season.compare_daily(ref)               # daily LAI, weights, soil water: differences
    aj.plot.season(season, reference=ref)
    res.check_dssat()                       # the calibrated .CUL row run in DSSAT

    n_season = exp.run(treatment=1, nitrogen="ceres")      # nitrogen on (agrijax.facade_nitrogen)
    n_season.compare_summary(exp.reference(treatment=1, nitrogen="ceres"))

**What runs.** Agri-JAX's re-implementation of the DSSAT-CSM v4.8.6.0 maize model
(:mod:`agrijax.models.day_dssat486`: the soil water, evaporation, transpiration, root water uptake
and CERES-Maize), **nitrogen off**, on inputs built from DSSAT's own experiment files without
running DSSAT (:func:`agrijax.sites.dssat_free_run.dssat_free_inputs`: the FileX, ``.SOL``,
``.WTH``, ``.CUL`` / ``.ECO`` / ``.SPE`` and DSSAT's standard data; the season ends at the model's
own maturity). Treatments that need a DSSAT process Agri-JAX does not implement are refused with
the reason (:class:`~agrijax.sites.dssat_free_run.NativeInputError`); a treatment where DSSAT's
yield changes by more than 2 % with nitrogen on runs with a :class:`NitrogenWarning`. The day runs
in float64 (it is validated against DSSAT in float64): each call switches ``jax_enable_x64`` on for
its own duration and puts your setting back after it (results that compute later, such as
:meth:`Scenarios.run`, do the same on each call); the compiled programs are kept in a persistent
compilation cache unless your JAX configuration names its own or ``AGRI_JAX_COMPILE_CACHE=0``. Opt-in
float32, the choice of device (``run(..., precision="float32", device="gpu")``, ``with
aj.options(...)``) and the details of both are in :mod:`agrijax.facade_execution`.

**DSSAT itself** (``dscsm048`` v4.8.6.0) is only the reference to compare with: :meth:`Experiment.reference`,
:meth:`Experiment.dssat_batch`, :meth:`Scenarios.reference` and the calibration's DSSAT check run it,
and get it on first use (:func:`install_reference`: a prebuilt build of the validated version).
DSSAT's data files come from DSSAT's public repositories (:func:`agrijax.io.examples.fetch_dssat_data`,
BSD-3). Runs are staged under ``AGRI_JAX_RUN_ROOT`` (default: the system temporary directory).

**Nitrogen on.** ``nitrogen="ceres"`` (:meth:`Experiment.run`, :meth:`Experiment.scenarios`,
:meth:`Experiment.run_batch`) runs the day with nitrogen on, the CERES soil nitrogen and CERES-Maize's
plant nitrogen, from the same public files; the season of :meth:`Experiment.run` then also has the
nitrogen series (:data:`~agrijax.facade_nitrogen.DAILY_N`) and end values
(:data:`~agrijax.facade_nitrogen.SUMMARY_N`); a batch (:meth:`Scenarios.run`,
:meth:`Experiment.run_batch`) returns the yield and the dates only, with or without nitrogen.
Its soil properties (bulk density, layer thickness, water limits, ``KG2PPM``) move every day with the
soil organic matter as DSSAT's ``SOILDYN`` moves them (``soil="computed"``, the default);
``soil="static"`` holds them at the soil file's values, a labelled deviation that warns with its
measured spread. A season outside the measured treatments warns too
(:class:`~agrijax.facade_nitrogen.NitrogenSoilWarning`). Details, the measurement and what is refused:
:mod:`agrijax.facade_nitrogen`.
"""

from __future__ import annotations

import datetime as _dt
import os
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from agrijax.crops import MAIZE, CropModel, crop_of_filex, free_run_part
from agrijax.facade_execution import facade_call, warn_caller

__all__ = [
    "BatchResult",
    "DssatBatch",
    "DssatNotFoundError",
    "Experiment",
    "NitrogenWarning",
    "Reference",
    "Scenarios",
    "Season",
    "alternatives",
    "calibrate",
    "data",
    "engine",
    "experiment",
    "install_reference",
]

#: the cultivar coefficients of ``MZCER048.CUL`` (column order; :attr:`agrijax.crops.MAIZE.cultivar`)
CULTIVAR = MAIZE.cultivar
#: the daily series of a season (column: meaning [unit]); the same names in :attr:`Reference.daily`
DAILY = {
    "lai": "leaf area index [m2 m-2]",
    "cwad": "tops weight [kg ha-1]",
    "gwad": "grain weight [kg ha-1]",
    "swtd": "soil water in the profile [mm]",
}
#: the DSSAT output columns of the daily series (``PlantGro.OUT``, ``SoilWat.OUT``)
_DSSAT_DAILY = {"lai": "LAID", "cwad": "CWAD", "gwad": "GWAD", "swtd": "SWTD"}
#: the end-of-season values (``Summary.OUT`` names): silking and maturity dates (``YYYYDDD``), grain
#: yield and tops weight at maturity [kg ha-1]
SUMMARY = ("ADAT", "MDAT", "HWAM", "CWAM")
#: stage codes (CERES-Maize ``ISTAGE`` output) of the first day of silking and of maturity (the maize
#: record's; a season reads its own crop's, :attr:`agrijax.crops.CropModel.stages`)
_SILKING, _MATURITY = MAIZE.stages
#: days simulated past the reference season when the cultivar changes (a later-maturing candidate)
PAD_DAYS = 60


class NitrogenWarning(UserWarning):
    """The model runs nitrogen off, and on this treatment DSSAT's yield changes with nitrogen on."""


class DssatNotFoundError(FileNotFoundError):
    """No ``dscsm048`` where one was asked for: :func:`install_reference` gets the reference program."""


def install_reference(
    root: str | os.PathLike[str] | None = None, *, build: bool = False, verbose: bool = True
) -> Path:
    """Get the DSSAT-CSM v4.8.6.0 reference program ``dscsm048`` to compare with
    (:func:`agrijax.io.examples.install_reference`: the prebuilt validated build, or built from
    source with ``build=True``); Agri-JAX's own runs do not need it."""
    from agrijax.io import examples

    return examples.install_reference(root, build=build, verbose=verbose)


def data(root: str | os.PathLike[str] | None = None) -> Path:
    """The root of DSSAT's public data files (:func:`agrijax.io.examples.fetch_dssat_data`: the example
    experiments, weather and soil, the maize genotype and standard data; downloaded once)."""
    from agrijax.io import examples

    return examples.fetch_dssat_data(root)


def engine(root: str | os.PathLike[str] | None = None) -> Path:
    """The root of the DSSAT reference program: ``root`` (must hold ``dscsm048``, else
    :class:`DssatNotFoundError`), else ``AGRI_JAX_DSSAT`` when it holds one (also when set after
    :func:`install_reference` ran), else the one :func:`install_reference` installed in this process,
    else :func:`install_reference` (downloads the prebuilt reference program on first use)."""
    from agrijax.port import run_fortran

    if root is not None:
        exe, _ = run_fortran.dscsm_paths(Path(root))
        if not exe.is_file():
            raise DssatNotFoundError(
                f"dscsm048 not found at {exe}: call agrijax.dssat.install_reference() to get the DSSAT "
                "reference program, or pass the root of an engine that has it"
            )
        return Path(root)
    from agrijax.io.examples import installed_reference

    for cand in (os.environ.get("AGRI_JAX_DSSAT"), installed_reference(), run_fortran.DSSAT_ENGINE):
        if cand and run_fortran.dscsm_paths(Path(cand))[0].is_file():
            return Path(cand)
    return install_reference()


def _work_dir(prefix: str) -> Path:
    root = Path(os.environ.get("AGRI_JAX_RUN_ROOT") or tempfile.gettempdir())
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))


def _yrdoy_add(yrdoy: int, days: int) -> int:
    d = _dt.date(yrdoy // 1000, 1, 1) + _dt.timedelta(days=yrdoy % 1000 - 1 + int(days))
    return d.year * 1000 + d.timetuple().tm_yday


def _dates(yrdoy: Sequence[float]) -> Any:
    import pandas as pd

    return pd.to_datetime([f"{int(d)}" if np.isfinite(d) else None for d in yrdoy], format="%Y%j")


def _first(stage: np.ndarray, code: int) -> int | None:
    hit = np.nonzero(stage == code)[0]
    return int(hit[0]) if hit.size else None


# ------------------------------------------------------------------ one season
@dataclass
class Season:
    """One season simulated by Agri-JAX: :attr:`daily` (one row per day: ``date``, ``yrdoy`` and the
    series of :data:`DAILY`), :attr:`summary` (:data:`SUMMARY`), the cultivar used and the inputs."""

    treatment: str
    daily: Any
    summary: dict[str, float]
    cultivar: dict[str, float]
    inputs: Any = field(repr=False)
    outputs: dict[str, np.ndarray] = field(repr=False)
    #: the precision the season was simulated in (``"float64"``, or ``"float32"`` when asked for)
    precision: str = "float64"
    #: the experiment's own names, for the run header of the DSSAT-format files
    #: (:meth:`write_dssat_out`): ``"experiment"`` (the ``*EXP.DETAILS`` text) and ``"treatment"`` (TNAME)
    labels: dict[str, str] = field(default_factory=dict, repr=False)
    #: how the season ended (season readout, :mod:`agrijax.calib.dssat_day`): ``"matured"``,
    #: ``"failed"`` (a crop failure set the end), ``"harvested"`` (not mature by the harvest day) or
    #: ``"censored"`` (not mature by the last day of real weather; :data:`SUMMARY`'s ``MDAT`` is then NaN)
    end: str = "matured"
    #: the crop record of the season (:attr:`Experiment.crop`)
    crop: CropModel = field(default=MAIZE, repr=False)
    #: the nitrogen of the run (``"off"``, or ``"ceres"``: :attr:`daily` and :attr:`summary` then hold
    #: the nitrogen series and end values too, :mod:`agrijax.facade_nitrogen`)
    nitrogen: str = "off"

    def __repr__(self) -> str:
        d = self.daily
        span = f"{int(d['yrdoy'].iloc[0])}-{int(d['yrdoy'].iloc[-1])}, {len(d)} days" if len(d) else "no days"
        sm = self.summary

        def date(k: str) -> str:
            v = sm.get(k, np.nan)
            return str(int(v)) if np.isfinite(v) else "-"

        n_on = "" if self.nitrogen == "off" else f", NUCM {sm.get('NUCM', np.nan):.0f} kg N/ha"
        return (
            f"Season({self.treatment}: {span}, {self.end}; ADAT {date('ADAT')}, MDAT {date('MDAT')}, "
            f"HWAM {sm.get('HWAM', np.nan):.0f}, CWAM {sm.get('CWAM', np.nan):.0f} kg/ha{n_on}; "
            f"{self.precision}{'' if self.nitrogen == 'off' else '; nitrogen ' + self.nitrogen})"
        )

    def compare_daily(self, reference: Reference) -> Any:
        """Daily differences to ``reference`` (the DSSAT run) on the days both report, per series:
        days compared, RMSE, largest absolute difference, the reference's largest value and the
        RMSE relative to it (pandas). With nitrogen on in both (``run(..., nitrogen="ceres")``,
        ``reference(..., nitrogen="ceres")``) also the nitrogen series
        (:data:`~agrijax.facade_nitrogen.DAILY_N`)."""
        import pandas as pd

        from agrijax.facade_nitrogen import DAILY_N

        m = self.daily.merge(reference.daily, on="yrdoy", suffixes=("", "_dssat"))
        rows = []
        n_on = {k: v for k, v in DAILY_N.items() if k in self.daily.columns and k in reference.daily.columns}
        for k, what in {**DAILY, **n_on}.items():
            a, b = m[k].to_numpy(float), m[f"{k}_dssat"].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b)
            d = a[ok] - b[ok]
            top = float(np.max(np.abs(b[ok]))) if ok.any() else float("nan")
            rmse = float(np.sqrt(np.mean(d * d))) if ok.any() else float("nan")
            rows.append(
                {
                    "series": k,
                    "meaning": what,
                    "days": int(ok.sum()),
                    "RMSE": rmse,
                    "max |diff|": float(np.max(np.abs(d))) if ok.any() else float("nan"),
                    "DSSAT max": top,
                    "RMSE / max": rmse / top if top else float("nan"),
                }
            )
        return pd.DataFrame(rows).set_index("series")

    def compare_summary(self, reference: Reference) -> Any:
        """End-of-season values of Agri-JAX and DSSAT (dates as ``YYYYDDD``; the difference is in days
        for the dates, relative for the weights and, with nitrogen on in both, the nitrogen values
        :data:`~agrijax.facade_nitrogen.SUMMARY_N`) (pandas)."""
        import pandas as pd

        from agrijax.facade_nitrogen import SUMMARY_N

        rows = []
        n_on = tuple(k for k in SUMMARY_N if k in self.summary and k in reference.summary)
        for k in (*SUMMARY, *n_on):
            a, b = float(self.summary.get(k, np.nan)), float(reference.summary.get(k, np.nan))
            both = np.isfinite(a) and np.isfinite(b)
            if k in ("ADAT", "MDAT"):
                diff = float((_dates([a])[0] - _dates([b])[0]).days) if both else np.nan
            else:
                diff = (a - b) / b if both and b else np.nan
            if k in ("ADAT", "MDAT"):  # dates stay YYYYDDD integers in the table
                a, b = (int(v) if np.isfinite(v) else None for v in (a, b))
            rows.append({"value": k, "Agri-JAX": a, "DSSAT": b, "difference": diff})
        return pd.DataFrame(rows, dtype=object).set_index("value")

    def plot(self, reference: Reference | None = None, **kw: Any) -> Any:
        """:func:`agrijax.report.plot.season`."""
        from agrijax.report import plot

        return plot.season(self, reference=reference, **kw)

    def to_frame(self, *, full: bool = False, dssat_names: bool = False) -> Any:
        """:func:`agrijax.facade_export.to_frame`: the daily table (pandas); ``full=True`` adds the other
        ``PlantGro.OUT`` quantities, ``dssat_names=True`` the DSSAT column names."""
        from agrijax import facade_export

        return facade_export.to_frame(self, full=full, dssat_names=dssat_names)

    def to_pandas(self, *, full: bool = False, dssat_names: bool = False) -> Any:
        """:meth:`to_frame` (the same table)."""
        return self.to_frame(full=full, dssat_names=dssat_names)

    def to_xarray(self, *, full: bool = False) -> Any:
        """:func:`agrijax.facade_export.to_xarray`: an ``xarray.Dataset`` with the dimensions ``season``
        (one) x ``day``."""
        from agrijax import facade_export

        return facade_export.to_xarray(self, full=full)

    def write_csv(
        self, directory: str | os.PathLike[str], *, name: str | None = None, full: bool = True
    ) -> dict[str, Path]:
        """:func:`agrijax.facade_export.write_csv`: the daily and the summary CSV files in ``directory``
        (DSSAT's column names; these CSV files are not DSSAT-format ``.OUT`` files, which
        :meth:`write_dssat_out` writes)."""
        from agrijax import facade_export

        return facade_export.write_csv(self, directory, name=name, full=full)

    def write_dssat_out(self, directory: str | os.PathLike[str]) -> dict[str, Path]:
        """:func:`agrijax.facade_export.write_dssat_out`: ``PlantGro.OUT``, ``SoilWat.OUT`` and
        ``Summary.OUT`` of this season in ``directory``, in DSSAT-CSM v4.8.6's fixed-width layout and
        with the columns Agri-JAX simulates. The files say in their header that Agri-JAX wrote them and
        that the DSSAT program did not."""
        from agrijax import facade_export

        return facade_export.write_dssat_out(self, directory)


@dataclass
class Reference:
    """One ``dscsm048`` run (nitrogen off unless asked): :attr:`daily` (same columns as
    :attr:`Season.daily`, from ``PlantGro.OUT`` and ``SoilWat.OUT``; with nitrogen on also the
    nitrogen series of ``PlantGro.OUT``, ``PlantN.OUT`` and ``SoilNi.OUT``,
    :data:`~agrijax.facade_nitrogen.DAILY_N`), :attr:`summary` (``Summary.OUT``), the output directory
    and the wall time of the run (staging included)."""

    treatment: str
    daily: Any
    summary: dict[str, float]
    out: Path
    elapsed_s: float
    cultivar: dict[str, float] | None = None
    #: the crop record of the run (:attr:`Experiment.crop`)
    crop: CropModel = field(default=MAIZE, repr=False)
    #: the nitrogen of the run: ``"off"`` (``NITRO = N``) or ``"ceres"`` (``NITRO = Y``)
    nitrogen: str = "off"


def _reference_daily(out: Path, trno: int | None = None) -> Any:
    from agrijax.io.dssat import read_plantgro, read_soilwat

    pg, sw = read_plantgro(out / "PlantGro.OUT"), read_soilwat(out / "SoilWat.OUT")
    if trno is not None:
        pg = pg[pg["TRNO"] == trno] if "TRNO" in pg.columns else pg
        sw = sw[sw["TRNO"] == trno] if "TRNO" in sw.columns else sw
    key = lambda df: (df["YEAR"].astype(int) * 1000 + df["DOY"].astype(int)).to_numpy()  # noqa: E731
    a = pg.assign(yrdoy=key(pg))[["yrdoy", "LAID", "CWAD", "GWAD"]]
    b = sw.assign(yrdoy=key(sw))[["yrdoy", "SWTD"]]
    d = a.merge(b, on="yrdoy", how="outer").sort_values("yrdoy").reset_index(drop=True)
    d = d.rename(columns={v: k for k, v in _DSSAT_DAILY.items()})
    d.insert(0, "date", _dates(d["yrdoy"].tolist()))
    return d


def _summary_row(row: Any) -> dict[str, float]:
    return {k: float(row[k]) for k in (*SUMMARY, "SDAT", "PDAT", "EDAT", "HDAT") if k in row.index}


# ------------------------------------------------------------------ batches
@dataclass
class BatchResult:
    """A batch of seasons: :attr:`table` (one row per season: the scenario, the cultivar sample,
    :data:`SUMMARY` read on the season's real days and ``end``, how the season ended: ``"matured"``,
    ``"failed"``, ``"harvested"`` or ``"censored"`` as :attr:`Season.end`; ``MDAT`` is NaN when the
    crop has not ended by the harvest day / the last day of real weather) and :attr:`timing`
    (``compile_s``: compiling the batched program, 0 when it was compiled before; ``run_s``: running
    it, results on the host; ``seasons``; ``devices``; ``precision``; ``mesev``; ``nitrogen``)."""

    table: Any
    timing: dict[str, Any]
    #: the treatment key the batch ran (``UFGA8201_t04``), for the run identifiers of
    #: :meth:`write_dssat_out`; empty when not known
    treatment: str = ""
    #: the crop record of the batch (the crop code and model of :meth:`write_dssat_out`)
    crop: CropModel = field(default=MAIZE, repr=False)

    def __repr__(self) -> str:
        t = self.timing
        return (
            f"BatchResult({t['seasons']} seasons; compile {t['compile_s']:.2f} s, run {t['run_s']:.3f} s "
            f"= {1e3 * t['run_s'] / max(t['seasons'], 1):.3f} ms per season on {t['devices']})"
        )

    def to_frame(self) -> Any:
        """:func:`agrijax.facade_export.to_frame`: :attr:`table` as a pandas table (a copy)."""
        from agrijax import facade_export

        return facade_export.to_frame(self)

    def to_pandas(self) -> Any:
        """:meth:`to_frame` (the same table)."""
        return self.to_frame()

    def to_xarray(self) -> Any:
        """:func:`agrijax.facade_export.to_xarray`: an ``xarray.Dataset`` with the dimension ``season`` and
        the scenario fields as coordinates (a batch keeps end-of-season values, no daily series)."""
        from agrijax import facade_export

        return facade_export.to_xarray(self)

    def write_csv(self, directory: str | os.PathLike[str], *, name: str | None = None) -> dict[str, Path]:
        """:func:`agrijax.facade_export.write_csv`: the summary CSV file in ``directory`` (DSSAT's column
        names where they map; this CSV file is not a DSSAT-format ``.OUT`` file, which
        :meth:`write_dssat_out` writes)."""
        from agrijax import facade_export

        return facade_export.write_csv(self, directory, name=name)

    def write_dssat_out(self, directory: str | os.PathLike[str]) -> dict[str, Path]:
        """:func:`agrijax.facade_export.write_dssat_out`: ``Summary.OUT`` in ``directory`` in DSSAT-CSM
        v4.8.6's fixed-width layout, one run (row) per season of the batch. A batch keeps no daily
        series, so it has no ``PlantGro.OUT`` or ``SoilWat.OUT``."""
        from agrijax import facade_export

        return facade_export.write_dssat_out(self, directory)


def _samples(cultivar: Any, published: Mapping[str, float], names: Sequence[str] = CULTIVAR) -> np.ndarray:
    """``[K, len(names)]`` cultivar samples (``names``: the crop's cultivar coefficients, default the
    maize record's) from ``None`` (the published one), a mapping of arrays / values or a DataFrame
    (missing coefficients at the published values)."""
    if cultivar is None:
        return np.asarray([[published[n] for n in names]])
    cols = {str(k): np.atleast_1d(np.asarray(cultivar[k], dtype=float)) for k in cultivar}
    bad = sorted(set(cols) - set(names))
    if bad:
        raise ValueError(f"unknown cultivar coefficients {bad}; known: {list(names)}")
    k = max(len(v) for v in cols.values())
    if any(len(v) not in (1, k) for v in cols.values()):
        raise ValueError(f"cultivar samples of different lengths: { {n: len(v) for n, v in cols.items()} }")
    return np.stack([np.broadcast_to(cols.get(n, np.asarray([published[n]])), (k,)) for n in names], 1)


@dataclass
class Scenarios:
    """One treatment on several weather years and sowing dates (:meth:`Experiment.scenarios`):
    :attr:`table` (one row per scenario: year, sowing shift, planting date and Agri-JAX's season at
    the published cultivar, :data:`SUMMARY`) and the inputs of each. :meth:`run` simulates cultivar
    samples on all of them in one batched program (compiled on the first call); :meth:`reference`
    runs DSSAT on each scenario to compare with."""

    treatment: str
    table: Any
    runs: list[Any] = field(repr=False)
    published: dict[str, float]
    filex: list[Path] = field(default_factory=list, repr=False)
    #: wall time of each DSSAT run of :meth:`reference` [s]
    dssat_s: list[float] = field(default_factory=list)
    _exp: Any = field(default=None, repr=False)
    _sim: Any = field(default=None, repr=False)
    #: the crop record of the scenarios (:attr:`Experiment.crop`)
    crop: CropModel = field(default=MAIZE, repr=False)
    #: the nitrogen of the scenarios (``"off"``, or ``"ceres"``: :mod:`agrijax.facade_nitrogen`; the
    #: :attr:`table` then holds no season values, :meth:`run` gives them)
    nitrogen: str = "off"
    #: the soil properties of the scenarios with nitrogen on (:data:`agrijax.facade_nitrogen.SOILS`)
    soil: str = "computed"

    def to_frame(self) -> Any:
        """:func:`agrijax.facade_export.to_frame`: :attr:`table` as a pandas table (a copy)."""
        from agrijax import facade_export

        return facade_export.to_frame(self)

    def to_pandas(self) -> Any:
        """:meth:`to_frame` (the same table)."""
        return self.to_frame()

    def to_xarray(self) -> Any:
        """:func:`agrijax.facade_export.to_xarray`: an ``xarray.Dataset`` with the dimension ``season``
        (one per scenario) and the scenario fields as coordinates."""
        from agrijax import facade_export

        return facade_export.to_xarray(self)

    def reference(self) -> Any:
        """``dscsm048`` on every scenario (published cultivar, nitrogen off, or on for scenarios with
        ``nitrogen="ceres"``; one process per scenario; the wall time of each run, staging and DSSAT's
        output files included, in :attr:`dssat_s`): one row per scenario with DSSAT's :data:`SUMMARY`
        (and :data:`~agrijax.facade_nitrogen.SUMMARY_N` with nitrogen on) (pandas)."""
        import pandas as pd

        from agrijax.facade_nitrogen import SUMMARY_N
        from agrijax.io.dssat import read_summary

        exp = self._exp
        trno = self.runs[0].trno
        n_on = self.nitrogen != "off"
        cols = (*SUMMARY, *SUMMARY_N) if n_on else SUMMARY
        rows, secs = [], []
        for i, fx in enumerate(self.filex):
            kw = {"nitrogen": True} if n_on else {}
            out, sec = exp._run_ref(trno, f"scn_ref_{i}{'_n' if n_on else ''}", filex=fx, **kw)
            row = read_summary(out / "Summary.OUT").iloc[0]
            secs.append(sec)
            rows.append(
                {
                    "year": int(self.table.loc[i, "year"]),
                    "sowing_shift": int(self.table.loc[i, "sowing_shift"]),
                    **{k: float(row[k]) for k in cols if k in row.index},
                    "seconds": sec,
                }
            )
        self.dssat_s = secs
        return pd.DataFrame(rows)

    @facade_call
    def run(
        self, cultivar: Any = None, *, precision: str | None = None, device: str | None = None
    ) -> BatchResult:
        """Every cultivar sample on every scenario (``cultivar``: ``None`` = the published one; a
        mapping ``{"G2": [...], ...}`` of equal-length samples, coefficients left out at the
        published value; or a DataFrame with those columns).

        ``precision`` (``"float64"``, the validated default, or ``"float32"``) and ``device``
        (``"cpu"``, ``"gpu"``, ``"gpu:<index>"``; default JAX's own) are the execution options of
        :func:`agrijax.options`: the compiled programs are kept per option, and your JAX settings are
        put back after the call (accuracy of float32: :mod:`agrijax.facade_execution`). Scenarios with
        ``nitrogen="ceres"`` run the nitrogen day (:class:`agrijax.calib.dssat_day_n.NDaySimulator`),
        in float64 only; the table holds the same columns as with nitrogen off (yield and dates, no
        nitrogen values: run one season with :meth:`Experiment.run` for those)."""
        if precision is not None or device is not None:
            from agrijax.facade_execution import options

            with options(precision, device):
                return self.run(cultivar)
        import pandas as pd

        from agrijax.facade_execution import active, simulator

        if self.nitrogen != "off" and active().precision != "float64":
            from agrijax.facade_nitrogen import refuse

            refuse("float32")
        crop = self.crop
        # the season readout of the crop's day simulator (agrijax.calib.dssat_day for maize)
        ro = crop.readout
        end_values = free_run_part(self.runs[0]).end_values
        t0 = time.perf_counter()
        theta = _samples(cultivar, self.published, crop.cultivar)
        k, n_s = theta.shape[0], len(self.runs)
        ents = [
            ro.Entry(ro.E_DATE, crop.stage("ADAT")),
            ro.Entry(ro.E_DATE, ro.CROP_END),
            ro.Entry(ro.E_FINAL, ro.OUT_NAMES.index(end_values["HWAM"])),
            ro.Entry(ro.E_FINAL, ro.OUT_NAMES.index(end_values["CWAM"])),
            ro.Entry(ro.E_STATUS, 0),
        ]
        if self.nitrogen != "off":
            from agrijax.calib.dssat_day_n import NDaySimulator as day_simulator
        else:
            day_simulator = crop.day_simulator
        sim = simulator(self, lambda **kw: day_simulator(self.runs, [ents] * n_s, **kw))
        s0 = sim.stats()
        tid = np.repeat(np.arange(n_s), k)
        y = sim(np.tile(theta, (n_s, 1)), tid)
        s1 = sim.stats()
        last = sim.last_days  # each scenario's last real day: a date after it is censored
        rows = []
        for j in range(y.shape[0]):
            i = int(tid[j])
            r = self.runs[i]
            ad, md = (int(v) for v in y[j, :2])
            rows.append(
                {
                    "scenario": i,
                    "year": int(self.table.loc[i, "year"]),
                    "sowing_shift": int(self.table.loc[i, "sowing_shift"]),
                    "sample": j % k,
                    **dict(zip(crop.cultivar, theta[j % k].tolist(), strict=True)),
                    "ADAT": _yrdoy_add(int(r.days[0]), ad) if ad <= last[i] else np.nan,
                    "MDAT": _yrdoy_add(int(r.days[0]), md) if md <= last[i] else np.nan,
                    "HWAM": float(y[j, 2]),
                    "CWAM": float(y[j, 3]),
                    "end": ro.END_NAMES[int(y[j, 4])],
                }
            )
        timing = {
            "compile_s": s1["compile_s"] - s0["compile_s"],
            "run_s": s1["call_s"] - s0["call_s"],
            "wall_s": time.perf_counter() - t0,
            "seasons": int(y.shape[0]),
            "devices": f"{sim.ndev} x {sim.devs[0].device_kind}",
            "precision": active().precision,
            "mesev": str(getattr(self.runs[0], "mesev", "")),  # the soil evaporation (a swap shows here)
            "nitrogen": self.nitrogen,
        }
        return BatchResult(pd.DataFrame(rows), timing, self.treatment, crop)

    @facade_call
    def sensitivity(
        self,
        outputs: Sequence[str] | str = ("HWAM", "CWAM"),
        params: Sequence[str] | str = CULTIVAR,
        *,
        cultivar: Mapping[str, float] | None = None,
        scan_points: int = 201,
    ) -> Any:
        """The derivative of the end values (``"HWAM"``, ``"CWAM"``, ``"H#AM"``, or ``"LAI@60"``-style: the
        value 60 days after planting) with respect to the cultivar coefficients ``params``, on every
        scenario at the published cultivar (or ``cultivar``), in one batched program: a
        :class:`~agrijax.facade_grad.Sensitivity` (``.table`` per scenario, ``.summary`` over them).
        Every coefficient carries a trust label (``validated gradient`` / ``falls back`` /
        ``experimental``); derivatives through phenology events (``P1``, ``P2``, ``P5``, ``PHINT``)
        are experimental. Details: :mod:`agrijax.facade_grad`. Refused with nitrogen on."""
        from agrijax.facade_grad import sensitivity

        if self.nitrogen != "off":
            from agrijax.facade_nitrogen import refuse

            refuse("sensitivity")
        return sensitivity(self, outputs=outputs, params=params, cultivar=cultivar, scan_points=scan_points)

    @facade_call
    def weather_sensitivity(
        self,
        outputs: Sequence[str] | str = ("HWAM",),
        variables: Sequence[str] | str = ("SRAD", "TMAX", "TMIN", "RAIN"),
        *,
        check: bool = True,
        config: Any = None,
    ) -> Any:
        """The derivative of the end values with respect to every day's weather (``"SRAD"``, ``"TMAX"``,
        ``"TMIN"``, ``"RAIN"``, and ``"IRRD"`` the effective irrigation: applied x efficiency) on every
        scenario at the published cultivar: one reverse-mode pass over all of them, the trust checks
        batched. A
        :class:`~agrijax.facade_weather.WeatherSensitivities` (one
        :class:`~agrijax.facade_weather.WeatherSensitivity` per scenario, indexable by year). Temperature
        derivatives keep the growth-stage calendar fixed. Details: :mod:`agrijax.facade_weather`. Refused
        with nitrogen on."""
        from agrijax import facade_weather as fw

        if self.nitrogen != "off":
            from agrijax.facade_nitrogen import refuse

            refuse("weather_sensitivity")
        exp = self._exp
        files = (
            fw.station_files(exp.data / "example_data" / "Weather", exp.station) if exp is not None else []
        )
        names = [
            f"{self.treatment} {int(self.table.loc[i, 'year'])} {int(self.table.loc[i, 'sowing_shift']):+d} d"
            for i in range(len(self.runs))
        ]
        res = fw.WeatherSensitivities(
            fw.weather_sensitivity(
                self.runs,
                names,
                outputs=outputs,
                variables=variables,
                check=check,
                config=config,
                weather_files=files,
                owner=self,
                key=("weather",),
            )
        )
        res.years = [int(y) for y in self.table["year"]]
        return res


@dataclass
class DssatBatch:
    """Cultivar samples of one treatment run by ``dscsm048`` in one batch run
    (:meth:`Experiment.dssat_batch`): :attr:`table` (the coefficients as written to the ``.CUL``
    file and ``Summary.OUT``'s :data:`SUMMARY`), the wall time of the run (staging the run directory
    and writing DSSAT's daily output files included) and the seasons run."""

    treatment: str
    table: Any
    elapsed_s: float
    seasons: int
    #: the crop record of the treatment (its cultivar coefficients are the table's)
    crop: CropModel = field(default=MAIZE, repr=False)

    @property
    def cultivar(self) -> dict[str, np.ndarray]:
        """The written coefficients, as a ``cultivar=`` argument (:meth:`Scenarios.run`)."""
        return {n: self.table[n].to_numpy(float) for n in self.crop.cultivar}


# ------------------------------------------------------------------ the experiment
@dataclass
class Experiment:
    """A DSSAT maize experiment (:func:`experiment`): its treatments, cultivars, soil and weather
    station; an ``os.PathLike`` of its ``.MZX`` file (so it can be passed where a path is expected,
    e.g. :func:`agrijax.calibrate`)."""

    name: str
    filex: Path
    #: the root of DSSAT's data the experiment's runs read (``example_data``, ``Data``)
    data: Path
    title: str
    treatments: dict[int, str]
    cultivars: dict[int, str]
    soil: str
    station: str
    _engine: Path | None = field(default=None, repr=False)
    _work: Path | None = field(default=None, repr=False)
    _refs: dict[Any, Reference] = field(default_factory=dict, repr=False)
    _inputs: dict[Any, Any] = field(default_factory=dict, repr=False)
    _warned: set[int] = field(default_factory=set, repr=False)
    #: the crop model of the experiment's FileX (:func:`agrijax.crops.crop_of_filex`)
    crop: CropModel = field(default=MAIZE, repr=False)
    _warned_n: set[tuple[int, str]] = field(default_factory=set, repr=False)

    def __fspath__(self) -> str:
        return str(self.filex)

    @property
    def engine(self) -> Path:
        """The DSSAT reference program's root (:func:`engine`: fetched on first use)."""
        if self._engine is None:
            self._engine = engine()
        return self._engine

    def __repr__(self) -> str:
        return f"Experiment({self.name}: {self.title}; {len(self.treatments)} treatments)"

    def table(self) -> Any:
        """One row per treatment: name, cultivar, whether Agri-JAX runs it (``"supported"``: ``"yes"``, or
        the DSSAT processes it would need that Agri-JAX does not implement) and DSSAT's measured yield
        change between nitrogen on and off (the model runs nitrogen off unless ``run(...,
        nitrogen="ceres")``)."""
        import pandas as pd

        from agrijax.io.dssat import read_filex
        from agrijax.io.dssat.native_management import unsupported_features

        x = read_filex(self.filex)
        rows = []
        for n, tname in self.treatments.items():
            bad = unsupported_features(x, n)
            ns = self.crop.nitrogen_effect.get(f"{self.name}_t{n:02d}")
            rows.append(
                {
                    "treatment": n,
                    "name": tname,
                    "cultivar": self.cultivars[n],
                    "supported": "yes" if not bad else "; ".join(bad),
                    "yield change with nitrogen on": f"{ns:+.1%}" if ns is not None else "not measured",
                }
            )
        return pd.DataFrame(rows).set_index("treatment")

    def observed(self, treatment: int) -> Any:
        """The treatment's observed time series (the experiment's T file) of the daily series of
        :data:`DAILY` it holds (``LAID``, ``CWAD``, ``GWAD``): one row per observed date (pandas)."""
        import pandas as pd

        from agrijax.io.dssat.observed import read_observed

        trno = self._trno(treatment)
        ft = read_observed(self.filex).filet
        out = pd.DataFrame({"yrdoy": pd.Series(dtype=int)})
        if ft is not None:
            for k, code in _DSSAT_DAILY.items():
                if code in ft.codes:
                    ser = ft.series(trno, code)
                    s = pd.DataFrame({"yrdoy": ser["YRDOY"].to_numpy(int), k: ser["value"].to_numpy(float)})
                    out = out.merge(s, on="yrdoy", how="outer")
        out = out.sort_values("yrdoy").reset_index(drop=True)
        out.insert(0, "date", _dates(out["yrdoy"].tolist()))
        return out

    # -------------------------------------------------------------- internals
    def _dir(self, tag: str) -> Path:
        if self._work is None:
            self._work = _work_dir(f"aj_{self.name}_")
        d = self._work / tag
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _trno(self, treatment: int) -> int:
        t = int(treatment)
        if t not in self.treatments:
            raise ValueError(f"{self.name}: no treatment {t} (treatments {sorted(self.treatments)})")
        return t

    def _nitrogen_check(self, trno: int) -> None:
        """A :class:`NitrogenWarning` (once per treatment) when DSSAT's yield of ``trno`` changes by
        more than :data:`~agrijax.calib.workflow.NITROGEN_STRESS_OK` with nitrogen on."""
        from agrijax.calib.workflow import NITROGEN_STRESS_OK

        d = self.crop.nitrogen_effect.get(f"{self.name}_t{trno:02d}")
        if d is None or abs(d) <= NITROGEN_STRESS_OK or trno in self._warned:
            return
        self._warned.add(trno)
        warn_caller(
            f"{self.name} treatment {trno}: the model runs nitrogen off, and DSSAT's yield on this "
            f"treatment changes by {d:+.1%} with nitrogen on; its simulated yield is the "
            "nitrogen-unlimited one (exp.table() lists the treatments where nitrogen matters; "
            "run(..., nitrogen='ceres') runs it with nitrogen on)",
            NitrogenWarning,
        )

    def _run_ref(
        self, trno: int | Sequence[int], tag: str, *, filex: Path | None = None, **kw: Any
    ) -> tuple[Path, float]:
        from agrijax.sites.dssat_free_run import run_reference

        eng = self.engine
        ex = self.data / "example_data"
        t0 = time.perf_counter()
        out = run_reference(
            filex or self.filex,
            trno,
            self._dir(tag),
            engine=eng,
            weather_dir=ex / "Weather",
            soil_dir=ex / "Soil",
            crop=self.crop,
            **kw,
        )
        return out, time.perf_counter() - t0

    # -------------------------------------------------------------- DSSAT runs
    def reference(
        self,
        treatment: int,
        *,
        cultivar: Mapping[str, float] | None = None,
        nitrogen: str = "off",
        soil_evaporation: str | None = None,
    ) -> Reference:
        """``dscsm048`` on ``treatment`` (``nitrogen``: ``"off"``, the default, or ``"ceres"``:
        ``NITRO = Y``, the reference of ``run(..., nitrogen="ceres")``, its daily and summary then hold
        the nitrogen values too; any other value is refused as in :meth:`run`), with the published
        cultivar or the coefficients ``cultivar`` (written to a copy of ``MZCER048.CUL``; the values
        DSSAT reads, at the file's printed precision, are in :attr:`Reference.cultivar`).
        ``soil_evaporation`` runs DSSAT with the other ``MESEV`` (``"ritchie"`` or ``"salus"``,
        :func:`alternatives`), the swap :meth:`run` makes."""
        from agrijax import facade_swap
        from agrijax.io.dssat import read_summary

        trno = self._trno(treatment)
        n_on = self._nitrogen(nitrogen) != "off"
        swap = None if soil_evaporation is None else facade_swap.swap_code(self, trno, soil_evaporation)
        key = (trno, n_on, tuple(sorted((cultivar or {}).items())), swap)
        if key in self._refs:
            return self._refs[key]
        tag = f"ref_t{trno:02d}_{'n' if n_on else 'o'}_{len(self._refs)}"
        written = None
        kw: dict[str, Any] = {"nitrogen": n_on}
        if swap is not None:
            kw["filex_edit"] = facade_swap.filex_edit(self, trno, swap)
        if cultivar:
            ids, cul, table = self._cul_rows(trno, [dict(cultivar)], tag)
            kw.update(cultivar=(self.cultivars[trno], ids[0]), cul_file=cul)
            written = {n: float(table[0][n]) for n in self.crop.cultivar}
        out, secs = self._run_ref(trno, tag, **kw)
        row = read_summary(out / "Summary.OUT").iloc[0]
        daily, summary = _reference_daily(out), _summary_row(row)
        if n_on:
            from agrijax import facade_nitrogen as fn

            daily = daily.merge(fn.reference_daily(out), on="yrdoy", how="left")
            summary.update(fn.reference_summary(row))
        ref = Reference(
            f"{self.name}_t{trno:02d}",
            daily,
            summary,
            out,
            secs,
            written,
            self.crop,
            "ceres" if n_on else "off",
        )
        self._refs[key] = ref
        return ref

    def _cul_rows(
        self, trno: int, samples: Sequence[Mapping[str, float]], tag: str
    ) -> tuple[list[str], Path, list[dict[str, float]]]:
        """A copy of the engine's ``MZCER048.CUL`` with one row per sample (ids ``AJ0001`` ...)."""
        from agrijax.io.dssat.cultivar_write import write_cultivar
        from agrijax.sites.dssat_free_run import dssat_data_dir

        src = dssat_data_dir(self.data) / "Genotype" / self.crop.cul
        base = self.cultivars[trno]
        d = self._dir(tag)
        ids, table = [], []
        cur = src
        for i, s in enumerate(samples, start=1):
            cid = f"AJ{i:04d}"
            dest = d / f"cul_{i % 2}" / src.name
            w = write_cultivar(cur, dest, cid, f"AgriJAX {base}"[:16], dict(s), base=base, overwrite=True)
            ids.append(cid)
            table.append(dict(w.written))
            cur = dest
        final = d / "cul" / src.name
        final.parent.mkdir(exist_ok=True)
        final.write_bytes(cur.read_bytes())
        return ids, final, table

    @facade_call
    def dssat_batch(self, treatment: int, cultivar: Any, soil_evaporation: str | None = None) -> DssatBatch:
        """``dscsm048`` on ``treatment`` for each cultivar sample (``cultivar`` as in
        :meth:`Scenarios.run`, at most 99 samples), in one batch run (one process): the per-season
        cost of DSSAT itself on this machine, and its values for the same samples.
        ``soil_evaporation`` runs DSSAT with the other ``MESEV`` (:meth:`reference`)."""
        import pandas as pd

        from agrijax import facade_swap
        from agrijax.io.dssat import read_summary
        from agrijax.sites.dssat_free_run import cultivar_batch_filex

        trno = self._trno(treatment)
        swap = facade_swap.filex_edit(self, trno, soil_evaporation)
        pub = self.inputs(trno).published()
        names = self.crop.cultivar
        theta = _samples(cultivar, pub, names)
        tag = f"dssat_batch_{len(self._refs)}_{time.perf_counter_ns()}"
        ids, cul, written = self._cul_rows(trno, [dict(zip(names, r, strict=True)) for r in theta], tag)
        k = len(ids)
        out, secs = self._run_ref(
            list(range(1, k + 1)),
            tag,
            cul_file=cul,
            filex_edit=lambda t: cultivar_batch_filex(swap(t) if swap else t, trno, ids),
        )
        s = read_summary(out / "Summary.OUT").sort_values("TRNO")
        rows = [{"sample": i, **written[i], **{c: float(s.iloc[i][c]) for c in SUMMARY}} for i in range(k)]
        return DssatBatch(f"{self.name}_t{trno:02d}", pd.DataFrame(rows), secs, k, self.crop)

    # -------------------------------------------------------------- Agri-JAX runs
    @facade_call
    def inputs(
        self,
        treatment: int,
        soil_evaporation: str | None = None,
        nitrogen: str = "off",
        soil: str = "computed",
    ) -> Any:
        """The treatment's inputs (:class:`~agrijax.sites.dssat_free_run.FreeRunInputs`), built from
        DSSAT's files without running DSSAT, with :data:`PAD_DAYS` days of real weather after the
        season. ``soil_evaporation`` swaps the soil evaporation (one of :func:`alternatives`; default
        the experiment's own): the inputs are built for the swapped model, whose season ends at its own
        maturity. ``nitrogen="ceres"``: the inputs of the day with nitrogen on
        (:class:`~agrijax.sites.ceres_n_free_run.CeresNFreeRun`) on the soil properties ``soil``
        (``"computed"``, the default, or ``"static"``; :mod:`agrijax.facade_nitrogen`), with a
        :class:`~agrijax.facade_nitrogen.NitrogenSoilWarning` once per treatment and soil when the run
        is outside the measurement (a treatment not measured, or the static soil)."""
        trno = self._trno(treatment)
        soil = self._soil(soil)
        if self._nitrogen(nitrogen) != "off":
            if soil_evaporation is not None:
                from agrijax.facade_nitrogen import refuse

                refuse("soil_evaporation")
            return self._n_inputs(trno, soil)
        self._nitrogen_check(trno)
        if soil_evaporation is not None:
            from agrijax import facade_swap

            return facade_swap.inputs(self, trno, soil_evaporation)
        if trno not in self._inputs:
            self._inputs[trno] = self._build(self.filex, trno)
        return self._inputs[trno]

    def _wsta(self, trno: int) -> str:
        """``WSTA`` of the field of treatment ``trno`` (the FileX ``*FIELDS``): the station, and with
        eight characters the weather file DSSAT reads (ipexp.for:697-707)."""
        from agrijax.io.dssat.filex import read_filex
        from agrijax.io.dssat.native_management import treatment_levels

        x = read_filex(self.filex)
        fl = x["FIELDS"][int(treatment_levels(x, trno)["FL"])]
        return str(fl["WSTA"]).strip()

    def _nitrogen(self, nitrogen: str) -> str:
        from agrijax.facade_nitrogen import check

        return check(nitrogen, self.crop)

    def _soil(self, soil: str) -> str:
        from agrijax.facade_nitrogen import check_soil

        return check_soil(soil)

    def _n_inputs(self, trno: int, soil: str = "computed") -> Any:
        """The nitrogen run's inputs of ``trno`` on the soil ``soil`` (kept), with the warning of a run
        outside the measurement once (:func:`~agrijax.facade_nitrogen.warning_text`)."""
        from agrijax import facade_nitrogen as fn

        if (trno, soil) not in self._warned_n:
            self._warned_n.add((trno, soil))
            text = fn.warning_text(f"{self.name}_t{trno:02d}", soil, own_file=fn.measured_file(self.filex))
            if text is not None:
                warn_caller(text, fn.NitrogenSoilWarning)
        key = ("nitrogen", trno, soil)
        if key not in self._inputs:
            self._inputs[key] = fn.inputs(self.filex, trno, self.data, PAD_DAYS, soil)
        return self._inputs[key]

    def _build(self, filex: Path, trno: int) -> Any:
        from agrijax.sites.dssat_free_run import free_run_inputs

        return free_run_inputs(
            filex,
            trno,
            None,
            engine=self.data,
            source="native",
            soil_dirs=[filex.parent, self.data / "example_data" / "Soil"],
            extend_days=PAD_DAYS,
            crop_part=self.crop.free_run_crop,
        )

    @facade_call
    def run(
        self,
        treatment: int,
        *,
        cultivar: Mapping[str, float] | None = None,
        soil_evaporation: str | None = None,
        precision: str | None = None,
        device: str | None = None,
        nitrogen: str = "off",
        soil: str = "computed",
    ) -> Season:
        """One season of ``treatment`` simulated by Agri-JAX (published cultivar, or the
        coefficients ``cultivar`` replaced: the season then runs on the real weather up to
        :data:`PAD_DAYS` days past the reference season and stops at the end of the crop, maturity or a
        crop failure; a season harvested on a reported date stops on the harvest day at the latest;
        :attr:`Season.end` says how it ended). ``soil_evaporation`` swaps the soil evaporation
        (``"ritchie"`` or ``"salus"``, :func:`alternatives`; default the experiment's own, DSSAT's
        ``MESEV``): the season is then the swapped model's, ending at its own maturity.

        ``precision`` (``"float64"``, the validated default, or ``"float32"``) and ``device``
        (``"cpu"``, ``"gpu"``, ``"gpu:<index>"``; default JAX's own) are the execution options of
        :func:`agrijax.options`; your JAX settings are put back after the call (accuracy of float32:
        :mod:`agrijax.facade_execution`; :attr:`Season.precision` records what ran).

        ``nitrogen`` (``"off"``, the default, or ``"ceres"``): ``"ceres"`` runs the day with nitrogen on,
        the CERES soil nitrogen and CERES-Maize's plant nitrogen, from the same public files
        (:mod:`agrijax.facade_nitrogen`); the season then runs on the real weather up to
        :data:`PAD_DAYS` days past the nitrogen-off season, stops at the end of the crop and holds the
        nitrogen series and end values too. Its soil properties (bulk density, layer thickness, water
        limits, ``KG2PPM``) move every day with the soil organic matter, as DSSAT's ``SOILDYN`` moves them
        (``soil="computed"``, the default); ``soil="static"`` holds them at the soil file's values, a
        labelled deviation that warns with its measured spread
        (:class:`~agrijax.facade_nitrogen.NitrogenSoilWarning`). A treatment outside the measured ones
        warns too. In float64 only, without ``soil_evaporation``. With nitrogen off ``soil`` changes
        nothing (:data:`~agrijax.facade_nitrogen.SOILS`)."""
        if precision is not None or device is not None:
            from agrijax.facade_execution import options

            with options(precision, device):
                return self.run(
                    treatment,
                    cultivar=cultivar,
                    soil_evaporation=soil_evaporation,
                    nitrogen=nitrogen,
                    soil=soil,
                )
        soil = self._soil(soil)
        if self._nitrogen(nitrogen) != "off":
            return self._run_n(treatment, cultivar, soil_evaporation, soil)
        import pandas as pd

        from agrijax.core.units import MM_PER_CM
        from agrijax.facade_execution import active, simulate

        ro = self.crop.readout  # the season readout (agrijax.calib.dssat_day for maize)
        x = self.inputs(treatment, soil_evaporation)
        end_values = free_run_part(x).end_values
        pad = PAD_DAYS if cultivar else 0
        o = simulate(x, cultivar, pad_days=pad)
        days = [int(d) for d in x.days] + [_yrdoy_add(int(x.days[-1]), i) for i in range(1, pad + 1)]
        # the season readout: the end of the crop (MDATE), read on real days only
        t_last = x.last_real_day(pad)
        silk, end, status = (
            int(v)
            for v in ro.entry_values(
                o,
                [
                    ro.Entry(ro.E_DATE, self.crop.stage("ADAT")),
                    ro.Entry(ro.E_DATE, ro.CROP_END),
                    ro.Entry(ro.E_STATUS, 0),
                ],
                last_day=t_last,
                harvest=x.harvest,
            )
        )
        t_end = min(end, t_last)
        dl = np.asarray(o["soil_dlayr"], dtype=float)[:, : x.nl]  # the day's DLAYR of the run's PS1
        swtd = np.sum(np.asarray(o["soil_sw"])[:, : x.nl] * dl, axis=-1) * MM_PER_CM
        last = t_end + 1 if cultivar else x.n_days
        daily = pd.DataFrame(
            {
                "date": _dates(days[:last]),
                "yrdoy": days[:last],
                "lai": np.asarray(o["lai"])[:last, 0],
                "cwad": np.asarray(o["cwad"])[:last, 0],
                "gwad": np.asarray(o["gwad"])[:last, 0],
                "swtd": swtd[:last],
            }
        )
        summary = {
            "ADAT": float(days[silk]) if silk <= t_last else np.nan,
            "MDAT": float(days[end]) if end <= t_last else np.nan,
            "HWAM": float(np.asarray(o[end_values["HWAM"]])[t_end, 0]),
            "CWAM": float(np.asarray(o[end_values["CWAM"]])[t_end, 0]),
        }
        cul = {**x.published(), **dict(cultivar or {})}
        labels = {"experiment": self.title, "treatment": self.treatments.get(int(x.trno), "")}
        return Season(
            x.key, daily, summary, cul, x, o, active().precision, labels, ro.END_NAMES[status], self.crop
        )

    def _run_n(
        self,
        treatment: int,
        cultivar: Mapping[str, float] | None,
        soil_evaporation: str | None,
        soil: str = "computed",
    ) -> Season:
        """:meth:`run` with ``nitrogen="ceres"``."""
        import pandas as pd

        from agrijax import facade_nitrogen as fn
        from agrijax.core.units import MM_PER_CM
        from agrijax.facade_execution import active, simulate

        if active().precision != "float64":
            fn.refuse("float32")
        ro = self.crop.readout
        run = self.inputs(treatment, soil_evaporation, nitrogen="ceres", soil=soil)
        x = run.x
        end_values = free_run_part(x).end_values
        pad = PAD_DAYS  # the real days after the nitrogen-off season first (the run's extension)
        o = simulate(run, cultivar, pad_days=pad)
        days = [int(d) for d in x.days] + [_yrdoy_add(int(x.days[-1]), i) for i in range(1, pad + 1)]
        t_last = run.last_real_day(pad)
        silk, end, status = (
            int(v)
            for v in ro.entry_values(
                o,
                [
                    ro.Entry(ro.E_DATE, self.crop.stage("ADAT")),
                    ro.Entry(ro.E_DATE, ro.CROP_END),
                    ro.Entry(ro.E_STATUS, 0),
                ],
                last_day=t_last,
                harvest=run.harvest,
            )
        )
        t_end = min(end, t_last)
        dl = np.asarray(o["soil_dlayr"], dtype=float)[:, : x.nl]  # the day's DLAYR of the run's PS1
        swtd = np.sum(np.asarray(o["soil_sw"])[:, : x.nl] * dl, axis=-1) * MM_PER_CM
        last = t_end + 1
        series_n = fn.daily(o, last)
        daily = pd.DataFrame(
            {
                "date": _dates(days[:last]),
                "yrdoy": days[:last],
                "lai": np.asarray(o["lai"])[:last, 0],
                "cwad": np.asarray(o["cwad"])[:last, 0],
                "gwad": np.asarray(o["gwad"])[:last, 0],
                "swtd": swtd[:last],
                **series_n,
            }
        )
        summary = {
            "ADAT": float(days[silk]) if silk <= t_last else np.nan,
            "MDAT": float(days[end]) if end <= t_last else np.nan,
            "HWAM": float(np.asarray(o[end_values["HWAM"]])[t_end, 0]),
            "CWAM": float(np.asarray(o[end_values["CWAM"]])[t_end, 0]),
            **fn.summary(o, series_n, t_end),
        }
        cul = {**run.published(), **dict(cultivar or {})}
        labels = {"experiment": self.title, "treatment": self.treatments.get(int(run.trno), "")}
        return Season(
            run.key,
            daily,
            summary,
            cul,
            run,
            o,
            active().precision,
            labels,
            ro.END_NAMES[status],
            self.crop,
            "ceres",
        )

    @facade_call
    def scenarios(
        self,
        treatment: int,
        *,
        years: Iterable[int] | None = None,
        sowing_shift: Iterable[int] = (0,),
        soil_evaporation: str | None = None,
        nitrogen: str = "off",
        soil: str = "computed",
    ) -> Scenarios:
        """``treatment`` on the weather ``years`` (default: the experiment's own) and with the whole
        management calendar moved by each of ``sowing_shift`` days (the FileX dates,
        :func:`~agrijax.sites.dssat_free_run.shift_filex_dates`), each built from the shifted FileX
        without running DSSAT. These scenarios are not in the validation set: compare them with DSSAT
        through :meth:`Scenarios.reference`. ``soil_evaporation`` swaps the soil evaporation of every
        scenario (``"ritchie"`` or ``"salus"``, :func:`alternatives`; :meth:`Scenarios.reference` runs
        DSSAT on the same swap). ``nitrogen="ceres"`` builds every scenario for the day with nitrogen on
        (:meth:`run`; :meth:`Scenarios.run` then runs it and returns yield and dates only, no nitrogen
        values; :meth:`Scenarios.reference` runs DSSAT with nitrogen on and adds DSSAT's
        :data:`~agrijax.facade_nitrogen.SUMMARY_N`); the table then holds the scenarios without season
        values; ``soil`` as in :meth:`run`. The weather of a year is the file DSSAT reads for it
        (``<WSTA><YY>01.WTH``, or the file an eight-character ``WSTA`` names when it holds that
        year)."""
        import pandas as pd

        from agrijax import facade_swap
        from agrijax.sites.dssat_free_run import shift_filex_dates

        trno = self._trno(treatment)
        n_on = self._nitrogen(nitrogen) != "off"
        soil = self._soil(soil)
        if n_on and soil_evaporation is not None:
            from agrijax.facade_nitrogen import refuse

            refuse("soil_evaporation")
        swap = facade_swap.swap_code(self, trno, soil_evaporation)
        text = facade_swap.swapped_text(self, trno, swap)
        base = self.inputs(trno, nitrogen=nitrogen, soil=soil)
        y0 = int(base.days[0]) // 1000
        ys = [y0] if years is None else [int(y) for y in years]
        wdir = self.data / "example_data" / "Weather"
        wsta = self._wsta(trno)
        sowing_shift = [int(sh) for sh in sowing_shift]  # iterated three times below
        doy0 = int(base.days[0]) % 1000  # the shift keeps the day of year, then moves by the days
        miss = {}
        for y in ys:
            for sh in sowing_shift:
                why = _weather_missing(wdir, wsta, _yrdoy_add(y * 1000 + doy0, sh))
                if why is not None:
                    miss[(y, sh)] = why
        if miss:
            raise ValueError(
                f"no weather in {wdir} for the scenarios (year, sowing_shift) {sorted(miss)}: "
                + "; ".join(sorted(set(miss.values())))
            )
        if n_on and any((y, sh) != (y0, 0) for y in ys for sh in sowing_shift):
            from agrijax import facade_nitrogen as fn

            text_w = fn.warning_text(
                f"{self.name}_t{trno:02d}", soil, shifted=True, own_file=fn.measured_file(self.filex)
            )
            if text_w is not None:
                warn_caller(text_w, fn.NitrogenSoilWarning)
        rows, runs, files = [], [], []
        tag = f"_{swap}" if swap else ""  # the swapped files do not overwrite the experiment's own
        for y in ys:
            for sh in sowing_shift:
                fx = self._dir(f"scn_t{trno:02d}_{y}_{int(sh):+d}{tag}") / self.filex.name
                fx.write_text(shift_filex_dates(text, years=y - y0, days=int(sh)))
                if n_on:
                    from agrijax.facade_nitrogen import inputs as n_inputs

                    r = n_inputs(fx, trno, self.data, PAD_DAYS, soil)
                else:
                    r = self._build(fx, trno)
                runs.append(r)
                files.append(fx)
                rows.append(
                    {
                        "year": y,
                        "sowing_shift": int(sh),
                        "PDAT": int(np.asarray(r.params_crop.yrplt)),
                        **({} if n_on else {k: r.summary[k] for k in SUMMARY}),
                    }
                )
        return Scenarios(
            f"{self.name}_t{trno:02d}",
            pd.DataFrame(rows),
            runs,
            base.published(),
            files,
            _exp=self,
            crop=self.crop,
            nitrogen=nitrogen,
            soil=soil,
        )

    @facade_call
    def run_batch(
        self,
        treatment: int,
        cultivar: Any = None,
        *,
        years: Iterable[int] | None = None,
        sowing_shift: Iterable[int] = (0,),
        soil_evaporation: str | None = None,
        precision: str | None = None,
        device: str | None = None,
        nitrogen: str = "off",
        soil: str = "computed",
    ) -> BatchResult:
        """:meth:`scenarios` then :meth:`Scenarios.run` (one call; keep the scenarios to rerun
        without recompiling); ``soil_evaporation``, ``nitrogen`` and ``soil`` as in :meth:`scenarios`,
        ``precision`` and ``device`` as in :meth:`Scenarios.run`."""
        if precision is not None or device is not None:
            from agrijax.facade_execution import options

            with options(precision, device):
                return self.run_batch(
                    treatment,
                    cultivar,
                    years=years,
                    sowing_shift=sowing_shift,
                    soil_evaporation=soil_evaporation,
                    nitrogen=nitrogen,
                    soil=soil,
                )
        return self.scenarios(
            treatment,
            years=years,
            sowing_shift=sowing_shift,
            soil_evaporation=soil_evaporation,
            nitrogen=nitrogen,
            soil=soil,
        ).run(cultivar)

    @facade_call
    def gradient(
        self,
        treatment: int,
        outputs: Sequence[str] | str = ("HWAM", "CWAM"),
        params: Sequence[str] | str = CULTIVAR,
        *,
        cultivar: Mapping[str, float] | None = None,
        scan_points: int = 201,
        soil_evaporation: str | None = None,
        nitrogen: str = "off",
    ) -> Any:
        """The derivative of one season's end values (``"HWAM"`` grain yield, ``"CWAM"`` tops weight,
        ``"H#AM"`` grain number, or ``"LAI@60"``-style: the value 60 days after planting) with respect
        to the cultivar coefficients ``params``, at the published cultivar (or ``cultivar``): a
        :class:`~agrijax.facade_grad.Gradient` (``.table``, ``.trust``). Every coefficient carries a
        trust label (``validated gradient`` / ``falls back`` / ``experimental``); derivatives through
        phenology events (``P1``, ``P2``, ``P5``, ``PHINT``) are experimental. A label holds at the
        resolution of its line scan (``scan_points`` over +-10 % of each coefficient's range: 0.1 % of
        the range apart at 201): a jump narrower than the spacing can go unseen. ``soil_evaporation``
        as in :meth:`run`. Float64 on JAX's default device only. Details: :mod:`agrijax.facade_grad`.
        ``nitrogen="ceres"`` is refused: the nitrogen day's derivatives are not validated."""
        from agrijax.facade_grad import gradient

        if self._nitrogen(nitrogen) != "off":
            from agrijax.facade_nitrogen import refuse

            refuse("gradient")

        return gradient(
            self,
            treatment,
            outputs=outputs,
            params=params,
            cultivar=cultivar,
            scan_points=scan_points,
            soil_evaporation=soil_evaporation,
        )

    @facade_call
    def weather_sensitivity(
        self,
        treatment: int,
        outputs: Sequence[str] | str = ("HWAM",),
        variables: Sequence[str] | str = ("SRAD", "TMAX", "TMIN", "RAIN"),
        *,
        year: int | None = None,
        sowing_shift: int = 0,
        check: bool = True,
        config: Any = None,
        soil_evaporation: str | None = None,
        nitrogen: str = "off",
    ) -> Any:
        """The derivative of one season's end values (``"HWAM"``, ``"CWAM"``, ``"H#AM"``, ``"LAI@60"``-style)
        with respect to every day's weather, ``"SRAD"``, ``"TMAX"``, ``"TMIN"``, ``"RAIN"`` (and
        ``"IRRD"``, the effective irrigation: applied x efficiency), from the simulation start to maturity,
        in one reverse-mode pass on the full free-run day at the published cultivar: a
        :class:`~agrijax.facade_weather.WeatherSensitivity` (``.daily``, ``.stages``, ``.trust``,
        ``.checks``, ``.attribution()``, ``.phenology_free()``, ``.plot()``). ``year`` / ``sowing_shift``:
        another weather year / sowing date (as :meth:`scenarios`); ``soil_evaporation`` as in :meth:`run`.
        ``check``: run the trust check (single-day and whole-season reruns; ``config`` a
        :class:`~agrijax.facade_weather.WeatherTrustConfig`). Temperature derivatives keep the
        growth-stage calendar fixed (they exclude earlier / later development). Float64 on JAX's default
        devices only. Details: :mod:`agrijax.facade_weather`.

        Each distinct season (treatment, year, shift, swap, outputs) compiles its own programs (about
        12 s) and keeps them on the experiment (the last
        :data:`~agrijax.facade_weather.CACHE_ENTRIES`); repeating a call compiles nothing. To sweep
        years or sowing dates, use one batched program:
        ``exp.scenarios(treatment, years=[...]).weather_sensitivity(...)``. ``nitrogen="ceres"`` is
        refused: the nitrogen day's derivatives are not validated."""
        from agrijax import facade_weather as fw

        if self._nitrogen(nitrogen) != "off":
            from agrijax.facade_nitrogen import refuse

            refuse("weather_sensitivity")
        trno = self._trno(treatment)
        files = fw.station_files(self.data / "example_data" / "Weather", self.station)
        shift = int(sowing_shift)
        swap = None
        if soil_evaporation is not None:
            from agrijax import facade_swap

            swap = facade_swap.swap_code(self, trno, soil_evaporation)
        tag = "" if swap is None else f" MESEV={swap}"
        if year is None and shift == 0:
            runs = [self.inputs(trno, soil_evaporation)]
            name = f"{self.name}_t{trno:02d}{tag}"
            key: Any = ("weather", trno, swap)
        else:
            # the scenario's inputs and programs are kept on the experiment by content (treatment, year,
            # shift, swap; year=None is the experiment's own year): a second call with the same scenario
            # rebuilds and recompiles nothing
            yr = int(self.inputs(trno).days[0]) // 1000 if year is None else int(year)
            skey = ("weather_scenario", trno, yr, shift, swap)
            if skey not in self._inputs:
                scen = self.scenarios(
                    trno, years=[yr], sowing_shift=[shift], soil_evaporation=soil_evaporation
                )
                self._inputs[skey] = (scen.runs[0], int(scen.table.loc[0, "year"]))
            run, y = self._inputs[skey]
            runs = [run]
            name = f"{self.name}_t{trno:02d} {y} {shift:+d} d{tag}"
            key = skey
        (res,) = fw.weather_sensitivity(
            runs,
            [name],
            outputs=outputs,
            variables=variables,
            check=check,
            config=config,
            weather_files=files,
            owner=self,
            key=key,
        )
        return res


def experiment(
    name: str | os.PathLike[str], *, data_root: str | os.PathLike[str] | None = None
) -> Experiment:
    """A DSSAT maize experiment: an example name (``"UFGA8201"``, from DSSAT's example data,
    :func:`data`) or the path of a ``.MZX`` file (its weather files are read from the data's
    ``example_data/Weather``, its soil from the file's directory or ``example_data/Soil``)."""
    from agrijax.calib.workflow import _filex_path
    from agrijax.io.dssat import read_filex

    root = Path(data_root) if data_root is not None else data()
    fx = _filex_path(name, root)
    x = read_filex(fx)
    first = fx.read_text(errors="replace").splitlines()[0]
    title = first.split(":", 1)[1].strip() if ":" in first else fx.stem
    trs = {int(t["N"]): str(t.get("TNAME", "")).strip() for t in x["TREATMENTS"]}
    culs = {int(t["N"]): str(x["CULTIVARS"][t["CU"]]["INGENO"]).strip() for t in x["TREATMENTS"]}
    fl = next(iter(x["FIELDS"].values()))
    return Experiment(
        fx.stem.upper(),
        fx,
        root,
        title,
        trs,
        culs,
        str(fl.get("ID_SOIL", "")).strip(),
        str(fl.get("WSTA", "")).strip()[:4],
        crop=crop_of_filex(fx),
    )


@facade_call
def calibrate(
    experiment: Any,
    treatments: Any = None,
    cultivar: str | None = None,
    *,
    soil_evaporation: str | None = None,
    **kw: Any,
) -> Any:
    """:func:`agrijax.calib.workflow.calibrate` on an :class:`Experiment` (or a name / path) with its
    DSSAT data and float64 switched on; the native inputs (no DSSAT run) unless ``inputs=`` says
    otherwise. ``dssat_check=True`` / :meth:`~agrijax.calib.workflow.CalibrationResult.check_dssat`
    get the DSSAT reference program when they run. ``soil_evaporation`` calibrates on the swapped
    soil evaporation (``"ritchie"`` or ``"salus"``, :func:`alternatives`; needs the native inputs): the
    calibration and its DSSAT check both run on the swap. ``nitrogen="ceres"`` (the spelling of
    :meth:`Experiment.run`) calibrates with nitrogen on, the soil properties computed in the day
    (:data:`agrijax.calib.workflow.CERES_N_SOILPROP`), on the public files and ``dscsm048``'s reference
    runs (:data:`agrijax.calib.workflow.CERES_N_ADMITTED`)."""
    from agrijax.calib.workflow import calibrate as _calibrate
    from agrijax.facade_execution import require_default_options

    require_default_options("aj.calibrate")
    if isinstance(experiment, Experiment):
        kw.setdefault("data", experiment.data)
        if experiment._engine is not None:
            kw.setdefault("engine", experiment._engine)
    elif kw.get("data") is None and kw.get("engine") is None:
        # data= or engine= given: the default data directory is not resolved (no download); with an
        # engine only, calib.workflow.calibrate takes the engine's data
        kw["data"] = data()
    kw.setdefault("inputs", "native")
    if soil_evaporation is None:
        return _calibrate(experiment, treatments, cultivar, **kw)
    from agrijax import facade_swap

    if kw["inputs"] != "native":
        raise facade_swap.SwapError(
            f"soil_evaporation={soil_evaporation!r} needs the native inputs, got inputs={kw['inputs']!r}: "
            "the table inputs hold the experiment's own soil evaporation"
        )
    root = kw.get("data")
    if root is None:  # engine= only: its data if it has them (as calib.workflow.calibrate)
        eng = Path(kw["engine"])
        root = eng if (eng / "example_data").is_dir() else data()
    staged = facade_swap.calibration_experiment(experiment, Path(root), soil_evaporation)
    res = _calibrate(staged, treatments, cultivar, **kw)
    res.notes.append(facade_swap.note(soil_evaporation))
    return res


def alternatives(experiment: Any = None, treatment: int | None = None) -> Any:
    """The soil evaporation alternatives validated against ``dscsm048`` that ``soil_evaporation=`` of
    :meth:`Experiment.run`, :meth:`Experiment.scenarios`, :meth:`Experiment.reference` and
    :func:`calibrate` accepts (pandas: the value to pass, the DSSAT option, the method, how it removes
    the water, what it was validated against). With an ``experiment`` and a ``treatment``, a column says
    which one DSSAT uses on that treatment (:func:`agrijax.facade_swap.alternatives`)."""
    from agrijax import facade_swap

    return facade_swap.alternatives(experiment, treatment)


def _weather_missing(wdir: Path, wsta: str, start: int) -> str | None:
    """Why the weather of a season starting on ``start`` (``YYYYDDD``) is not in ``wdir`` for the station
    ``wsta`` by DSSAT's rule (``None`` when it is): the file ``<WSTA><YY>01.WTH`` of the start year for a
    four-character ``WSTA``, the file ``<WSTA>.WTH`` an eight-character one names (which must hold the
    start day), then the four-character fallback ``<WSTA(1:4)>.WTH`` (ipexp.for:697-707, 759-768)."""
    from agrijax.io.dssat._cache import shared
    from agrijax.io.dssat.native_crop import weather_file_name
    from agrijax.io.dssat.wth import read_wth

    year = int(start) // 1000
    name = weather_file_name(wsta, year)
    for f in (name, f"{wsta[:4]}.WTH"):
        p = wdir / f
        if not p.is_file():
            continue
        if len(wsta) <= 4 and f == name:
            return None
        days = shared(read_wth, p, dssat_spans=True)["date"].dt.strftime("%Y%j").astype(int)  # read only
        if int(days.iloc[0]) <= int(start) <= int(days.iloc[-1]):
            return None
        return f"{f} holds {int(days.iloc[0])}-{int(days.iloc[-1])}, not the start {int(start)}"
    return f"neither {name} nor {wsta[:4]}.WTH"
