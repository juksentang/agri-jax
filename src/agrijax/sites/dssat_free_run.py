"""Inputs of the DSSAT-CSM v4.8.6.0 day run free (:mod:`agrijax.models.day_dssat486`) for one maize treatment.

The free-run day simulates the soil water, the evaporation, the transpiration, the root water uptake
and the crop itself; what it takes from DSSAT-CSM is what DSSAT-CSM reads or derives before these
modules run. For one treatment ``<EXP>_t<NN>`` of a DSSAT maize experiment:

* the **reference run** (``dscsm048`` build486, nitrogen off, a one-treatment batch:
  :func:`run_reference`) gives CERES-Maize's parameters (``DSSAT48.INP`` with the ``.ECO`` / ``.SPE``
  files of the engine), the crop weather (``Weather.OUT``) and the reference summary
  (``Summary.OUT``: planting, maturity and harvest dates);
* the soil and soil-water inputs as ``dscsm048`` holds them, from one of two sources:

  - ``source="native"`` (:func:`native_series`): built from the public files -- the experiment's
    FileX and ``.SOL``, the ``.WTH``, the engine's standard data and ecotype file -- by the native
    ports of the DSSAT input chain (:mod:`agrijax.io.dssat.native_soil`: ``LYRSET2`` / ``LMATCH``,
    the ``DSSAT48.INP`` round trip, ``SOILDYN`` defaults, the initial water;
    :mod:`agrijax.io.dssat.native_weather` with :mod:`agrijax.forcing.dssat_weather`: ``IPWTH``,
    ``HMET``'s hourly mean ``TAVG``, the 2 m wind, ``CO2VAL``;
    :mod:`agrijax.io.dssat.native_management`: the reported irrigation, the residue parameters,
    ``KEP``). Treatments that need a DSSAT process not ported (automatic irrigation, environment
    modifications, surface residue and its decay, the CENTURY organic matter, tillage, a water
    table ...) raise :class:`NativeInputError` naming it. On the 50 supported runs of the free-run
    acceptance every input equals the table one exactly except ``TAVG`` (within 4 REAL*4 units;
    ``tests/integration/test_dssat_native_inputs.py``);
  - ``source="tables"`` (the default; the validation harness): the **instrumented-engine tables** of
    the treatment under the data directory: the ``WATBAL`` tables
    (``validation/aj_dsw/d1a/tables/<key>/``: the static ``SOILPROP``, the initial ``SW``, snow and
    mulch water, the day's ``RAIN``, ``TMAX``, ``IRRAMT``, the residue record replayed from the
    organic matter module and, where ``SOILDYN`` changes it, the day's ``SOILPROP``) and the
    ``SPAM`` entry table (``validation/aj_det/tables/<key>_spam_in.npz``: the weather record
    ``SPAM`` reads with the hourly mean ``TAVG``, ``SALB``, ``U``, the residue cover and the
    crop's ``KSEVAP`` and ``KTRANS``, each constant over the season).

This is the ``free`` configuration of the free-run acceptance
(``tests/integration/day_dssat486_free_harness.py``: REAL*4 soil values, the ``SOILDYN`` replay on for
runs whose soil changes, ``exact_lags=True``), for the example treatments; the integration test
``test_calib_workflow_dssat.py`` checks that the trees built here equal the harness's. The crop
forcing's soil water, ``EOP`` and ``TRWUP`` are NaN: the crop reads them from the day's own modules.

With the tables, only treatments that have them can run free (:func:`missing_tables` lists what is
missing). Everything here is host-side (NumPy, files); the trees it returns are JAX arrays.

**The crop part.** What the free run takes from the crop model is one argument, a
:class:`FreeRunCrop` (the crop record's :attr:`~agrijax.crops.CropModel.free_run_crop`;
:data:`CERES_FREE_RUN` for maize, the default everywhere): the crop's parameters and forcing from a
reference run or from the public files, its SPAM extinction coefficients, its morning state, its day
and the season readout. The soil, weather and SPAM series, the simulation start, the harvest option,
the data directory and the ``DSSAT48.INP`` rebuild are crop-neutral and take the crop part
(:class:`CropPart`, or the :class:`FreeRunCrop`) as an argument:

* :func:`native_soil_series` (filex, trno, days, inp, wth, soil_dirs, standard_data) and
  :func:`table_series` (key, part, data): the soil / soil-water part of :class:`FreeRunInputs`, without
  the crop's extinction coefficients (:func:`native_series` adds the CERES-Maize ones);
* :func:`simulation_start` (x, trno, first_weather), :func:`harvest_option` (x, trno),
  :func:`check_harvest` (key, harvest, summary, days), :func:`spam_extinction` (key, spam_in),
  :func:`dssat_data_dir` (root), :func:`native_inp` (x, trno, soil_dirs, cul, first_weather, *, crop);
* the maize-wired steps with the crop part as one argument (default :data:`CERES_FREE_RUN`):
  :func:`reference_crop_part` (filex, trno, out, genotype, weather_dir, crop), :func:`crop_extension`
  (fc, ext, days, lat, crop), :func:`season_model` (mesev, crop), :func:`dssat_free_inputs` (...,
  crop) and :meth:`FreeRunInputs.state` through ``crop.initial_state``.

These signatures are frozen: a crop's free-run builder imports them and supplies its own
:class:`FreeRunCrop`.

**Hourly weather (P16).** For a day that takes ``HMET``'s hourly weather
(:mod:`agrijax.forcing.dssat_hourly`), the day's forcing holds the hourly weather itself under
``"hourly"`` (P16 ``forcing.hourly``, the record :class:`~agrijax.iface.surface.DssatHourlyWeather`)
and, under ``"hourly_inputs"``, :func:`hourly_entry`: the weather-independent geometry and the daily
``PAR``, ``TDEW``, wind and dew-point source that give the hourly weather with the day's ``TMAX``,
``TMIN``, ``SRAD``. :func:`reevaluate_hourly` (the crop part's :attr:`FreeRunCrop.hourly`) recomputes
the hourly weather inside the traced program from the daily weather ``SPAM`` reads, so a perturbation
of a day's weather (the facade's weather gradient) reaches the hourly drivers too.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from agrijax.core.units import MM_PER_CM
from agrijax.crops import MAIZE, CropModel
from agrijax.io.dssat._host import on_host
from agrijax.sites.dssat_soil_props import soil_bd_oc

__all__ = [
    "CERES_FREE_RUN",
    "CULTIVAR_FIELDS",
    "DSW_TABLES",
    "FILEX_DATE_FIELDS",
    "FREE_RUN_CROP",
    "HOURLY",
    "HOURLY_INPUTS",
    "SPAM_TABLES",
    "CropPart",
    "FreeRunCrop",
    "FreeRunInputs",
    "NativeInputError",
    "check_harvest",
    "crop_extension",
    "cultivar_batch_filex",
    "dssat_data_dir",
    "dssat_free_inputs",
    "free_run_inputs",
    "harvest_option",
    "hourly_entry",
    "missing_tables",
    "native_inp",
    "native_series",
    "native_soil_series",
    "nitrogen_off_filex",
    "reevaluate_hourly",
    "reference_crop_part",
    "run_reference",
    "season_model",
    "set_filex_cultivar",
    "shift_filex_dates",
    "simulation_start",
    "spam_extinction",
    "stack_trees",
    "table_series",
    "treatment_key",
    "with_cultivar",
]

#: the ``WATBAL`` tables (one directory per treatment) and the ``SPAM`` entry tables under the data
#: directory (written by the instrumented DSSAT-CSM v4.8.6.0 engine runs)
DSW_TABLES = Path("validation/aj_dsw/d1a/tables")
SPAM_TABLES = Path("validation/aj_det/tables")
#: the ``WATBAL`` tables a run needs (``rnoff_in`` is optional: the plastic-mulch fraction)
_DSW_REQUIRED = ("wb_rate_in", "wb_integr_in", "mulch_rate_in", "wb_seasinit_in")
#: the soil properties SOILDYN may change (the SOILPROP components the day's modules read)
SOILPROP = ("dlayr", "ds", "ll", "dul", "sat", "swcn")
#: soil values under the REAL*4 convention (:func:`agrijax.models.day_dssat486.dssat_soil_values`)
SOIL_VALUES = "real4"
#: the FileX options a reference run sets: ``FROPT`` 1 (daily outputs), growth and water outputs on
_OUTPUT_SWITCHES = (("FROPT", "1"), ("GROUT", "Y"), ("WAOUT", "Y"))


def treatment_key(exp: str, trno: int) -> str:
    """``<EXP>_t<NN>``: the name of a treatment's tables."""
    return f"{exp}_t{int(trno):02d}"


# ------------------------------------------------------------------------ FileX and reference run
def nitrogen_off_filex(text: str, water: str | None = None, *, nitro: str = "N") -> str:
    """FileX text with ``NITRO = nitro`` (default ``N``; and optionally ``WATER``) and daily growth /
    water outputs.

    Values are right-aligned under their header names (``@N OPTIONS ... WATER NITRO``)."""
    out = []
    opt = outp = ""
    for ln in text.splitlines():
        if ln.startswith("@N OPTIONS"):
            opt = ln
        elif ln.startswith("@N OUTPUTS"):
            outp = ln
        elif opt and ln.split()[1:2] == ["OP"]:
            k = opt.index("NITRO") + 4
            ln = ln[:k] + nitro + ln[k + 1 :]
            if water is not None:
                k = opt.index("WATER") + 4
                ln = ln[:k] + water + ln[k + 1 :]
            opt = ""
        elif outp and ln.split()[1:2] == ["OU"]:
            for name, val in _OUTPUT_SWITCHES:
                k = outp.index(name) + 4
                ln = ln[:k] + val + ln[k + 1 :]
            outp = ""
        out.append(ln)
    return "\n".join(out) + "\n"


def set_filex_cultivar(text: str, old: str, new: str) -> str:
    """FileX text with the ``*CULTIVARS`` rows of cultivar ``old`` pointed at ``new`` (``INGENO``)."""
    out, sec = [], ""
    n = 0
    for ln in text.splitlines():
        if ln.startswith("*"):
            sec = ln
        if sec.startswith("*CULTIVARS") and not ln.startswith(("*", "@", "!")) and f" {old} " in ln:
            ln = ln.replace(f" {old} ", f" {new} ", 1)
            n += 1
        out.append(ln)
    if n == 0:
        raise ValueError(f"no *CULTIVARS row of {old!r} in the experiment file")
    return "\n".join(out) + "\n"


#: FileX columns holding a date (``YYDDD`` or ``YYYYDDD``): initial conditions, planting, emergence,
#: irrigation, fertilizer, residue, chemical, tillage, environment modification and harvest records,
#: the simulation start and the automatic planting / harvest windows
FILEX_DATE_FIELDS = frozenset(
    {"ICDAT", "PDATE", "EDATE", "IDATE", "FDATE", "RDATE", "CDATE", "TDATE", "ODATE", "HDATE", "SDATE"}
    | {"PFRST", "PLAST", "HFRST", "HLAST"}
)
#: two-digit FileX years below this are read as 20YY for the date arithmetic (only leap years matter)
_Y2K_PIVOT = 30
_YYDDD, _YYYYDDD = 5, 7


def _shift_date(tok: str, years: int, days: int) -> str:
    import datetime as _dt

    if not tok.isdigit() or len(tok) not in (_YYDDD, _YYYYDDD) or int(tok) <= 0:
        return tok
    y, doy = int(tok[:-3]), int(tok[-3:])
    if len(tok) == _YYDDD:
        y += 2000 if y < _Y2K_PIVOT else 1900
    d = _dt.date(y + years, 1, 1) + _dt.timedelta(days=doy - 1 + days)
    doy2 = d.timetuple().tm_yday
    return f"{d.year % 100:02d}{doy2:03d}" if len(tok) == _YYDDD else f"{d.year:04d}{doy2:03d}"


def _header_names(line: str) -> list[tuple[str, int]]:
    """``(name, start column)`` of the words of a FileX header line (dots and ``@`` stripped)."""
    import re

    out = []
    for m in re.finditer(r"[^\s@]+", line):
        word = m.group(0)
        lead = len(word) - len(word.lstrip("."))
        out.append((word.strip("."), m.start() + lead))
    return out


def shift_filex_dates(text: str, *, years: int = 0, days: int = 0) -> str:
    """FileX text with every management and simulation date (:data:`FILEX_DATE_FIELDS`) moved by
    ``years`` (same day of year) and then ``days``: the same experiment on another weather year or
    sown earlier / later, its whole calendar (irrigation, fertilizer ...) moving with it.

    Values stay right-aligned under their header names; ``-99`` and ``0`` stay as they are. The
    weather file DSSAT reads follows the shifted year (``<INSI><YY>01.WTH``)."""
    out: list[str] = []
    ends: list[int] = []
    for ln in text.splitlines():
        if ln.startswith("@"):
            ends = [k + len(name) for name, k in _header_names(ln) if name in FILEX_DATE_FIELDS]
        elif ln.startswith("*") or not ln.strip():
            ends = []
        elif ends and not ln.lstrip().startswith("!"):
            for end in ends:
                if end > len(ln) or ln[end - 1] == " ":
                    continue
                j = end
                while j > 0 and ln[j - 1] != " ":
                    j -= 1
                ln = ln[:j] + _shift_date(ln[j:end], years, days).rjust(end - j) + ln[end:]
        out.append(ln)
    return "\n".join(out) + "\n"


def cultivar_batch_filex(text: str, trno: int, cultivar_ids: Sequence[str]) -> str:
    """FileX text whose treatments are ``len(cultivar_ids)`` copies of treatment ``trno``, copy ``k``
    (numbered ``k``, from 1) growing cultivar ``cultivar_ids[k - 1]``: one ``dscsm048`` batch run
    simulates the same season for several cultivars (at most 99, the width of the FileX levels)."""
    ids = list(cultivar_ids)
    if not 1 <= len(ids) <= _MAX_LEVELS:
        raise ValueError(f"1 to {_MAX_LEVELS} cultivars per batch, got {len(ids)}")
    out: list[str] = []
    sec = hdr = ""
    done = False
    for ln in text.splitlines():
        if ln.startswith("*"):
            sec, hdr, done = ln, "", False
        elif ln.startswith("@"):
            hdr = ln
        elif hdr and ln.strip() and not ln.lstrip().startswith("!"):
            if sec.startswith("*TREATMENTS"):
                if int(ln[:2]) == int(trno) and not done:
                    cu = hdr.index(" CU") + 3
                    for k in range(1, len(ids) + 1):
                        out.append(f"{k:2d}" + ln[2 : cu - 2] + f"{k:2d}" + ln[cu:])
                    done = True
                continue
            if sec.startswith("*CULTIVARS"):
                if not done:
                    cr = ln.split()[1]
                    out += [f"{k:2d} {cr} {cid:<6} {cid}" for k, cid in enumerate(ids, start=1)]
                    done = True
                continue
        out.append(ln)
    return "\n".join(out) + "\n"


#: the widest FileX level number (``I2``)
_MAX_LEVELS = 99


def _batch_file(filex: str, trno: int | Sequence[int], crop: CropModel = MAIZE) -> str:
    """A ``DSSBatch.v48`` running the treatments ``trno`` of ``filex`` once each."""
    head = f"$BATCH({crop.name.upper()})\n!\n@FILEX" + " " * 88 + "TRTNO     RP     SQ     OP     CO\n"
    trs = [trno] if isinstance(trno, int) else list(trno)
    return head + "".join(filex.ljust(92) + f"{int(t):7d}      1      0      0      0\n" for t in trs)


def run_reference(
    filex: str | os.PathLike[str],
    trno: int | Sequence[int],
    dest: str | os.PathLike[str],
    *,
    engine: str | os.PathLike[str] | None = None,
    cultivar: tuple[str, str] | None = None,
    cul_file: str | os.PathLike[str] | None = None,
    nitrogen: bool = False,
    filex_edit: Callable[[str], str] | None = None,
    weather_dir: str | os.PathLike[str] | None = None,
    soil_dir: str | os.PathLike[str] | None = None,
    crop: CropModel = MAIZE,
) -> Path:
    """Run treatment ``trno`` of the maize experiment ``filex`` (``<EXP>.MZX``) with ``dscsm048``,
    nitrogen off, as a one-treatment batch; returns the output directory (``*.OUT``,
    ``DSSAT48.INP``).

    The experiment's files ``<EXP>.MZ*`` (FileX, observed A / T files) are copied into ``dest``;
    the weather files ``<INSI>*.WTH`` come from the engine's ``example_data/Weather``. With
    ``cultivar = (old, new)`` the FileX's cultivar ``old`` is replaced by ``new``, read from the
    ``MZCER048.CUL`` copy ``cul_file`` (staged next to the experiment, so it replaces the engine's).
    ``nitrogen=True`` runs with ``NITRO = Y`` instead (the nitrogen-stress measurement of the scope).
    ``filex_edit`` changes the FileX text last (e.g. :func:`shift_filex_dates`); the edited copy is
    ``dest/<EXP>.MZX``, the file to build the treatment's inputs from. A sequence ``trno`` runs those
    treatments in one batch. ``weather_dir`` / ``soil_dir`` hold the ``.WTH`` / ``.SOL`` files
    (default the engine's ``example_data/Weather`` and ``example_data/Soil``). ``crop``: the crop record
    of the experiment (its FileX extension and ``.CUL`` name; default maize).
    """
    from agrijax.port.run_fortran import DSSAT_ENGINE, run_dscsm

    src = Path(filex)
    exp = src.stem
    eng = Path(engine) if engine is not None else DSSAT_ENGINE
    d = Path(dest)
    d.mkdir(parents=True, exist_ok=True)
    ext = crop.filex[0]
    for f in src.parent.glob(exp + ext[:3] + "*"):
        shutil.copy2(f, d / f.name)
    x = d / f"{exp}{ext}"
    text = nitrogen_off_filex(x.read_text(errors="replace"), nitro="Y" if nitrogen else "N")
    if cultivar is not None:
        text = set_filex_cultivar(text, *cultivar)
    if filex_edit is not None:
        text = filex_edit(text)
    if cul_file is not None:
        shutil.copy2(cul_file, d / crop.cul)
    x.write_text(text)
    (d / "DSSBatch.v48").write_text(_batch_file(x.name, trno, crop))
    weather = Path(weather_dir) if weather_dir is not None else eng / "example_data" / "Weather"
    out = d / "out"
    run_dscsm(
        d,
        out,
        run_mode="B",
        experiment_file="DSSBatch.v48",
        engine=eng,
        weather_dir=weather,
        soil_dir=soil_dir,
        extra_files=sorted(weather.glob(exp[:4] + "*.WTH")),
        keep_files=("*.OUT", "DSSAT48.INP"),
    )
    return out


# ------------------------------------------------------------------------ tables
def missing_tables(exp: str, trno: int, data_dir: str | os.PathLike[str]) -> list[Path]:
    """The instrumented-engine tables of treatment ``trno`` that are not under ``data_dir``."""
    key = treatment_key(exp, trno)
    root = Path(data_dir)
    need = [root / SPAM_TABLES / f"{key}_spam_in.npz"]
    need += [root / DSW_TABLES / key / f"{n}.npz" for n in _DSW_REQUIRED]
    return [p for p in need if not p.is_file()]


def _chr(a: Any) -> str:
    v = np.asarray(a).reshape(-1)
    if v.dtype.kind in "SU":
        s = v[0]
        return (s.decode() if isinstance(s, bytes) else str(s)).strip()
    return np.asarray(a).tobytes().decode(errors="replace").strip("\x00 ")


def decimal_of(x: Any) -> np.ndarray:
    """The shortest decimal that rounds to the REAL*4 value (the number as written in the input file)."""
    a = np.asarray(x, dtype=np.float32)
    return np.asarray([float(str(v)) for v in a.reshape(-1)], dtype=np.float64).reshape(a.shape)


def _table(d: Path, name: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    from agrijax.port import dumps

    t, _ = dumps.load_table(d / f"{name}.npz")
    return np.asarray(t.date, dtype=np.int64), {k: np.asarray(v) for k, v in t.values.items()}


def _pad(x: Any, n: int) -> np.ndarray:
    a = np.asarray(x)
    idx = np.minimum(np.arange(n), a.shape[0] - 1)
    return a[idx]


# ------------------------------------------------------------------------ the crop part
@dataclass(frozen=True)
class FreeRunCrop:
    """What the free run of a treatment takes from the crop model (module docstring, **The crop
    part**): one instance per crop, the crop record's :attr:`~agrijax.crops.CropModel.free_run_crop`
    (:data:`CERES_FREE_RUN` for maize). Every field is a host-side function or value; the
    crop-neutral builders call them and nothing else of the crop. The signatures are frozen.

    * ``record``: the crop record (genotype file names, stage table, cultivar names, ``c4``);
    * ``params_type``: the type of :attr:`FreeRunInputs.params_crop`, as ``"<module>.<class>"`` (read
      by :meth:`params_class` only, so building the crop part imports no crop model);
    * ``reference(filex, trno, out, genotype_dir, weather_dir) -> CropPart``: the crop's parameters and
      forcing from a reference run's outputs ``out``;
    * ``read_inp(path) -> dict``: what the crop reads from a ``DSSAT48.INP`` (``"cultivar"``, the
      planting and the soil values ``ds``, ``ll``, ``dul``, ``sat``, ...);
    * ``native_cultivar(cul, var) -> dict``: the cultivar row of the ``.CUL`` ``cul`` as the crop reads
      it from ``DSSAT48.INP`` (``read_inp``'s ``"cultivar"``);
    * ``native_params(inp, genotype_dir) -> params_type``: the crop's parameters from the ``read_inp``
      dict (rebuilt by :func:`native_inp`) and the ``.ECO`` / ``.SPE`` of ``genotype_dir``;
    * ``extinction(inp, genotype_dir) -> (KSEVAP, KTRANS)``: the coefficients the crop hands ``SPAM``
      (natively; the tables carry their own, :func:`spam_extinction`);
    * ``weather_forcing(series, days, lat, nl) -> forcing``: the crop forcing of ``days`` from the
      soil / weather ``series`` of :func:`native_soil_series` (``tmax_w``, ``tmin_w``, ``srad``,
      ``co2`` ...), as the reference run's ``Weather.OUT`` prints it;
    * ``extension(fc, ext, days, lat) -> forcing``: the crop forcing of the extension days ``days``
      after the reference season's ``fc``;
    * ``forcing(base, fc) -> dict``: the day's forcing from the crop-neutral entries ``base``
      (``"soil"``, ``"spam"``) and the crop forcing ``fc`` padded to the run's length;
    * ``day_params(site, params_crop, *, ksevap, ktrans, soil_values, c4) -> dict``: the day's params;
    * ``initial_state(params, soil) -> dict``: the morning state from the day's params and the
      crop-neutral parts ``soil`` (:meth:`FreeRunInputs.soil_state`);
    * ``model(mesev) -> model``: the compiled day with the season's daily outputs (cached);
      ``build_model(mesev) -> model``: the same, built anew (for runs under other execution options,
      :func:`agrijax.facade_execution.simulate`);
    * ``published(params_crop) -> {name: value}``: the cultivar coefficients the run read (names and
      order of ``record.cultivar``); ``with_cultivar(params, values) -> params``: the day's params with
      cultivar coefficients replaced;
    * ``unsupported(x, trno) -> [feature]``: the FileX features of treatment ``trno`` the DSSAT-free
      inputs refuse (:class:`NativeInputError`);
    * ``stage_output``: the daily output of the stage codes of ``record.stage_table``;
      ``end_values``: ``Summary.OUT`` name -> daily output read on the season's last day (``HWAM``,
      ``CWAM``, ``H#AM``);
    * ``hourly``: ``None``, or for a day that takes the hourly weather (P16 ``forcing.hourly``) the
      function ``hourly(forcing_t) -> forcing_t`` that re-evaluates the hourly drivers of one day's
      forcing from its daily weather (the facade's weather gradient applies it after perturbing the
      daily weather, :mod:`agrijax.facade_weather`);
    * ``window_days``: the days simulated from the simulation start to find the season's end when the
      caller of :func:`dssat_free_inputs` gives none (``None``: :data:`SEASON_WINDOW`, the maize
      value); a crop whose seasons are longer sets its own."""

    record: CropModel
    params_type: str
    reference: Callable[[Path, int, Path, Path, Path], CropPart]
    read_inp: Callable[[Path], dict[str, Any]]
    native_cultivar: Callable[[Path, str], dict[str, Any]]
    native_params: Callable[[Mapping[str, Any], Path], Any]
    extinction: Callable[[Mapping[str, Any], Path], tuple[float, float]]
    weather_forcing: Callable[[Mapping[str, np.ndarray], np.ndarray, float, int], Any]
    extension: Callable[[Any, Mapping[str, np.ndarray], Sequence[int], float], Any]
    forcing: Callable[[dict[str, Any], Any], dict[str, Any]]
    day_params: Callable[..., dict[str, Any]]
    initial_state: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
    model: Callable[[str], Any]
    build_model: Callable[[str], Any]
    published: Callable[[Any], dict[str, float]]
    with_cultivar: Callable[[dict[str, Any], Mapping[str, float]], dict[str, Any]]
    unsupported: Callable[[Mapping[str, Any], int], list[str]]
    stage_output: str
    end_values: Mapping[str, str]
    hourly: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    window_days: int | None = None

    def params_class(self) -> type:
        """The class named by :attr:`params_type`."""
        import importlib

        module, _, name = self.params_type.rpartition(".")
        return getattr(importlib.import_module(module), name)


# ------------------------------------------------------------------------ one treatment
@dataclass
class FreeRunInputs:
    """Host-side inputs of one treatment's free run (build the trees with :meth:`params`,
    :meth:`forcing`, :meth:`state`). :attr:`params_crop` and :attr:`forcing_crop` are the crop
    part's (``crop.params_type``; CERES-Maize's ``CeresMaizeParams`` and ``CeresReplayForcing``)."""

    key: str
    exp: str
    trno: int
    #: the reference run's output directory (``None``: built without running DSSAT)
    out: Path | None
    #: the FileX cultivar (``INGENO``) of the treatment
    cultivar: str
    params_crop: Any
    forcing_crop: Any
    #: the reference run's ``Summary.OUT`` row (``SDAT``, ``ADAT``, ``MDAT``, ``HDAT``, ``HWAM`` ...)
    summary: dict[str, float]
    nl: int
    mesev: str
    site: Any
    soildyn: bool
    series: dict[str, np.ndarray]
    sw0: np.ndarray
    snow0: float
    mulch0: float
    mulch_evap0: float
    ksevap: float
    notes: dict[str, Any] = field(default_factory=dict)
    #: real days after the reference season (native inputs with ``extend_days``): the same series
    #: as :attr:`series` and the crop forcing of those days; :meth:`forcing` uses them before padding
    extension: dict[str, np.ndarray] = field(default_factory=dict)
    extension_crop: Any = None
    #: the FileX harvest option (``HARVS``): ``"M"`` at maturity, ``"R"`` on the reported date (the
    #: season then ends on the harvest day), any other option is read as "not at maturity" (the
    #: reference run's own harvest day ends the season)
    harvest: str = "M"
    #: SPAM's ``KTRANS`` (``None``: :attr:`ksevap`, CERES-Maize's ``KSEVAP = KTRANS = KEP``); a crop
    #: may hand SPAM two coefficients (CROPGRO: ``KSEVAP = -99``, the old ``PSE`` form, and
    #: ``KTRANS = KEP`` of the species file, ``CROPGRO.for:246-247``); the builders take both from the
    #: crop part (:attr:`FreeRunCrop.extinction`, or the ``SPAM`` entry table)
    ktrans: float | None = None
    #: the C4 curve of ``TRATIO`` (``TRANS.for:241-250``: ``MZ, ML, SG, SC, SW, BM, BH, BR, NP, SI``);
    #: ``False`` for a C3 crop; ``None``: the crop record's :attr:`~agrijax.crops.CropModel.c4`
    c4: bool | None = None
    #: the crop part (:class:`FreeRunCrop`; ``None``: :data:`CERES_FREE_RUN`, maize)
    crop: FreeRunCrop | None = None

    def __post_init__(self) -> None:
        if self.crop is None:
            self.crop = CERES_FREE_RUN
        if self.ktrans is None:
            self.ktrans = self.ksevap
        if self.c4 is None:
            self.c4 = self.crop.record.c4

    @property
    def part(self) -> FreeRunCrop:
        """The crop part (:attr:`crop`, resolved)."""
        assert self.crop is not None
        return self.crop

    @property
    def record(self) -> CropModel:
        """The crop record of the treatment (:attr:`FreeRunCrop.record`)."""
        return self.part.record

    def last_real_day(self, pad_days: int = 0) -> int:
        """The last day index a readout may use (the season readout of
        :class:`agrijax.calib.dssat_day.DaySimulator`): harvest at maturity: the season plus its real
        weather extension, at most ``pad_days`` days; any other harvest option: the harvest day
        (``n_days - 1``). Padded days (the last day repeated) are never real."""
        if str(self.harvest).strip().upper()[:1] == "M":
            return self.n_days - 1 + min(max(int(pad_days), 0), self.n_ext)
        return self.n_days - 1

    @property
    def n_ext(self) -> int:
        """Real days available after the reference season (0 without an extension)."""
        return 0 if self.extension_crop is None else int(np.asarray(self.extension_crop.yrdoy).shape[0])

    @property
    def days(self) -> np.ndarray:
        """The simulated days (``YYYYDDD``): planting to the reference maturity / harvest."""
        return np.asarray(self.forcing_crop.yrdoy, dtype=np.int64)

    @property
    def n_days(self) -> int:
        return int(self.days.shape[0])

    def published(self) -> dict[str, float]:
        """The cultivar coefficients the reference run read (``DSSAT48.INP``; the crop part's
        :attr:`FreeRunCrop.published`, in the record's :attr:`~agrijax.crops.CropModel.cultivar` order)."""
        return self.part.published(self.params_crop)

    def params(self) -> dict[str, Any]:
        """The day's global params (the crop part's :attr:`FreeRunCrop.day_params`;
        :func:`agrijax.models.day_dssat486.day_params` for maize)."""
        return self.part.day_params(
            self.site,
            self.params_crop,
            ksevap=self.ksevap,
            ktrans=self.ksevap if self.ktrans is None else self.ktrans,
            soil_values=SOIL_VALUES,
            c4=bool(self.c4),
        )

    def forcing(self, n: int | None = None) -> dict[str, Any]:
        """The day's global forcing over ``n`` days (default the season), with the soil-dynamics slot's
        daily series (``soil_dyn``: the reference run's ``SOILPROP`` at the INTEGR exit of each day for a
        run with a ``SOILDYN`` replay, else the static soil tiled) beside the bucket's RATE-phase row
        ``soil.soil``: after the reference season
        the real days of :attr:`extension` (native inputs with ``extend_days``), then the last day
        repeated with rain and irrigation 0 (padding: it only brings the runs of a batch group to one
        length; the season readout never reads it, :meth:`last_real_day`). The crop's entries are the
        crop part's (:attr:`FreeRunCrop.forcing`: CERES-Maize's crop forcing with the soil water,
        ``EOP`` and ``TRWUP`` of the day's own modules)."""
        from agrijax.models.day_dssat486 import dssat_soil_values
        from agrijax.processes.pet.spam_dssat import SpamWeather
        from agrijax.processes.soil_dyn import REPLAY_FORCING, SoilPropSeries
        from agrijax.processes.soil_water.bucket import BucketForcing, BucketSoil, MulchForcing

        n = self.n_days if n is None else int(n)
        if n < self.n_days:
            raise ValueError(f"{self.key}: cannot pad a {self.n_days}-day season to {n} days")
        m = min(n - self.n_days, self.n_ext)
        s = self.series
        crop = self.forcing_crop
        if m:
            s = {k: np.concatenate([np.asarray(v), np.asarray(self.extension[k])[:m]]) for k, v in s.items()}
            crop = jax.tree.map(
                lambda a, b: np.concatenate([np.asarray(a), np.asarray(b)[:m]]), crop, self.extension_crop
            )
        n_real = self.n_days + m
        j = lambda x: jnp.asarray(_pad(np.asarray(x, dtype=np.float64), n))  # noqa: E731
        conv = lambda x: dssat_soil_values(x, SOIL_VALUES)  # noqa: E731
        st = self.site
        tile = lambda v: np.broadcast_to(conv(v), (n_real, *np.shape(v)))  # noqa: E731
        zero = np.zeros(np.shape(st.dlayr))
        # BD and OC: the site's (every builder reads them from the soil file, `soil_bd_oc`); 0
        # only for a site made by hand without them (constant in every run of the sets)
        bd_oc = {k: j(tile(zero if getattr(st, k) is None else getattr(st, k))) for k in ("bd", "oc")}
        if self.soildyn:
            # the RATE-phase rows (WATBAL RATE's SOILPROP) and the slot's series at the INTEGR exit
            soil = BucketSoil(**{k: j(conv(decimal_of(s[f"soil_{k}"]))) for k in (*SOILPROP, "cn", "swcon")})
            sd = SoilPropSeries(
                **{k: j(conv(decimal_of(s[f"sd_{k}"]))) for k in (*SOILPROP, "cn", "swcon")}, **bd_oc
            )
        else:
            soil = BucketSoil(
                dlayr=j(tile(st.dlayr)),
                ds=j(tile(st.ds)),
                ll=j(tile(st.ll)),
                dul=j(tile(st.dul)),
                sat=j(tile(st.sat)),
                swcn=j(tile(st.swcn)),
                cn=j(tile(st.cn)),
                swcon=j(tile(st.swcon)),
            )
            sd = SoilPropSeries(**{k: getattr(soil, k) for k in (*SOILPROP, "cn", "swcon")}, **bd_oc)
        mulch = MulchForcing(
            mass=j(s["m_mass"]), cover=j(s["m_cover"]), new_mass=j(s["m_new"]), watfac=j(s["m_watfac"])
        )
        after = np.arange(n) >= n_real
        zero_after = lambda x: jnp.where(jnp.asarray(after), 0.0, j(x))  # noqa: E731
        bf = BucketForcing(
            rain=zero_after(s["rain"]),
            tmax=j(s["tmax"]),
            irrigation=zero_after(s["irrigation"]),
            mulch=mulch,
            soil=soil,
        )
        weather = SpamWeather(
            tavg=j(s["tavg"]),
            wind_run=j(s["wind_run"]),
            co2=j(s["co2"]),
            srad=j(s["srad"]),
            tmax=j(s["tmax_w"]),
            tmin=j(s["tmin_w"]),
        )
        fc = jax.tree.map(lambda x: jnp.asarray(_pad(np.asarray(x), n)), crop)
        base = {
            "soil": bf,
            "spam": {"weather": weather, "mulch_am": j(s["mulch_am"]), "mulch_extfac": j(s["mulch_extfac"])},
            REPLAY_FORCING: sd,
        }
        return self.part.forcing(base, fc)

    def state(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """The morning state of the first day: the soil parts of :meth:`soil_state` and the crop
        part's :attr:`FreeRunCrop.initial_state` (:func:`agrijax.models.day_dssat486.initial_state`
        with CERES-Maize's morning state for maize)."""
        p = self.params() if params is None else params
        return self.part.initial_state(p, self.soil_state(p))

    def soil_record(self) -> Any:
        """The season's first record PS1 (:class:`~agrijax.iface.soil_prop.SoilProperties`): for a run
        with a ``SOILDYN`` replay the first RATE-phase row of the tables (what the RATE calls of the
        first day read), else the static soil of :attr:`site`
        (:func:`~agrijax.models.day_dssat486.site_soil_record`, the row the forcing tiles)."""
        from agrijax.models.day_dssat486 import dssat_soil_values, site_soil_record
        from agrijax.processes.soil_dyn import soil_record

        st = self.site
        if not self.soildyn:
            return site_soil_record(st, SOIL_VALUES)
        s = self.series
        first: dict[str, Any] = {
            k: jnp.asarray(dssat_soil_values(decimal_of(np.asarray(s[f"soil_{k}"])[0]), SOIL_VALUES))
            for k in (*SOILPROP, "cn", "swcon")
        }
        zero = np.zeros(np.shape(st.dlayr))
        bd_oc: dict[str, Any] = {
            k: jnp.asarray(dssat_soil_values(zero if getattr(st, k) is None else getattr(st, k), SOIL_VALUES))
            for k in ("bd", "oc")
        }
        return soil_record(**first, **bd_oc)

    def soil_state(self, params: dict[str, Any]) -> dict[str, Any]:
        """The crop-neutral parts of the morning state, as keyword arguments of
        :func:`agrijax.models.day_dssat486.initial_state`: ``bucket`` (with the season's first soil
        record, :meth:`soil_record`), ``soil_evap``, ``rootwu``, ``salb`` and ``storage0`` (from
        :attr:`sw0`, :attr:`snow0`, :attr:`mulch0`, :attr:`mulch_evap0` and the day's ``params``)."""
        from agrijax.models.day_dssat486 import dssat_soil_values
        from agrijax.processes.soil_water.bucket import BucketState
        from agrijax.processes.soil_water.bucket_evap import SoilEvapState
        from agrijax.processes.water_supply import RootwuState

        p = params
        sw0 = jnp.asarray(dssat_soil_values(self.sw0, SOIL_VALUES))
        b = BucketState.initial(
            sw0,
            soil_prop=self.soil_record(),
            snow=self.snow0,
            mulch_wat=self.mulch0,
            mulch_evap_prev=self.mulch_evap0,
            dtype=jnp.float64,
        )
        soil = p["soil"].soil
        se = SoilEvapState.initial(sw0, soil.dlayr, soil.ds, soil.dul, soil.ll, p["evap"].u)
        storage0 = jnp.sum(sw0 * soil.dlayr) + (self.snow0 + self.mulch0) / MM_PER_CM
        return {
            "bucket": b,
            "soil_evap": se,
            "rootwu": RootwuState.initial(1, self.nl, jnp.float64),
            "salb": p["albedo"].salb,
            "storage0": storage0,
        }

    def simulate(
        self, cultivar: Mapping[str, float] | None = None, *, pad_days: int = 0
    ) -> dict[str, np.ndarray]:
        """Host-side: the free-run day over the season (plus ``pad_days`` padded days,
        :meth:`forcing`), the daily outputs of :func:`season_outputs` (those of
        :func:`agrijax.models.day_dssat486.day_outputs` and ``mdate``) as NumPy arrays ``[days, ...]``
        (crop outputs ``[days, 1]``, the soil water ``[days, layers]``).

        ``cultivar`` replaces ``MZCER048.CUL`` coefficients (``{"P1": ..., "G2": ...}``; the crop part's
        :attr:`FreeRunCrop.with_cultivar`, :func:`with_cultivar` for maize); the morning state is the
        published cultivar's, as in
        :class:`agrijax.calib.dssat_day.DaySimulator`. Needs ``jax_enable_x64`` (the day is validated
        in float64)."""
        from agrijax.core.runtime import run_sites

        if not jax.config.jax_enable_x64:
            raise RuntimeError("the DSSAT day runs in float64: jax.config.update('jax_enable_x64', True)")
        p0 = self.params()
        p = self.part.with_cultivar(p0, cultivar) if cultivar else p0
        n = self.n_days + int(pad_days)
        out = run_sites(  # the cached model: its compiled runner is reused for the same shapes
            self.part.model(self.mesev),
            stack_trees([p]),
            stack_trees([self.forcing(n)]),
            stack_trees([self.state(p0)]),
        )
        return {k: np.asarray(v)[0] for k, v in out.items()}


#: the ``MZCER048.CUL`` coefficients a cultivar override may set, and their CERES-Maize field names
CULTIVAR_FIELDS: dict[str, str] = {
    "P1": "p1",
    "P2": "p2",
    "P5": "p5",
    "G2": "g2",
    "G3": "g3",
    "PHINT": "phint",
}


def with_cultivar(params: dict[str, Any], values: Mapping[str, float]) -> dict[str, Any]:
    """The day's params with the cultivar coefficients ``values`` (names of :data:`CULTIVAR_FIELDS`)."""
    import equinox as eqx

    bad = sorted(set(values) - set(CULTIVAR_FIELDS))
    if bad:
        raise ValueError(f"unknown cultivar coefficients {bad}; known: {list(CULTIVAR_FIELDS)}")
    c = params["crop"].cultivar
    names = [CULTIVAR_FIELDS[k] for k in values]
    new = tuple(
        jnp.asarray(v, dtype=getattr(c, f).dtype).reshape(getattr(c, f).shape)
        for f, v in zip(names, values.values(), strict=True)
    )
    cul = eqx.tree_at(lambda x: tuple(getattr(x, f) for f in names), c, new)
    return {**params, "crop": eqx.tree_at(lambda x: x.cultivar, params["crop"], cul)}


def _filex_cultivar(filex: Path, trno: int) -> str:
    from agrijax.io.dssat.filex import read_filex

    x = read_filex(filex)
    tr = next((t for t in x["TREATMENTS"] if int(t["N"]) == int(trno)), None)
    if tr is None:
        raise ValueError(f"{filex.name}: no treatment {trno}")
    return str(x["CULTIVARS"][tr["CU"]]["INGENO"]).strip()


class NativeInputError(NotImplementedError):
    """A treatment whose free-run inputs cannot be built natively: ``features`` lists the FileX
    features that need a DSSAT process Agri-JAX does not implement (see
    :func:`agrijax.io.dssat.native_management.unsupported_features`)."""

    def __init__(self, key: str, features: Sequence[str]) -> None:
        self.key = key
        self.features = list(features)
        super().__init__(
            f"{key}: needs a DSSAT process Agri-JAX does not implement: " + "; ".join(self.features)
        )


def _pest_check(
    key: str, fx: Path, x: Mapping[str, Any], trno: int, params_crop: Any, data_root: Path
) -> None:
    """Raise :class:`NativeInputError` for a CERES-Maize treatment with ``ISWDIS = Y`` and a pest damage
    in its T file after planting, by the nitrogen day's rule
    (:func:`agrijax.sites.ceres_n_free_run._pest_refusal`: ``PEST`` applies the damage only with
    ``ISWDIS = Y``, Plant/Generic-Pest/PEST.for:174-178, called from
    Plant/CERES-Maize/MZ_CERES.for:443, 461, 605, 625, 863; without a damage it changes nothing and the
    treatment is admitted; with a T file and no pest file it is refused too). ``data_root``: the DSSAT
    data directory holding ``Pest/``."""
    from agrijax.sites.ceres_n_free_run import PEST_FILE, _pest_refusal

    pst = data_root / PEST_FILE
    yrplt = int(np.asarray(params_crop.yrplt).reshape(-1)[0])
    why = _pest_refusal(fx, x, trno, yrplt, pst)
    if why:
        raise NativeInputError(key, [why])


@dataclass
class CropPart:
    """What both sources take from the reference run (:func:`reference_crop_part`): the crop's
    parameters and forcing (CERES-Maize's for maize), the reference ``Summary.OUT`` row and its values,
    the simulated days, the weather file and the ``DSSAT48.INP`` the run read, the latitude and the
    number of soil layers the crop reads. The crop-neutral helpers read only ``days``, ``wth``,
    ``inp``, ``lat`` and ``nl``."""

    params: Any
    forcing: Any
    row: Any
    summary: dict[str, float]
    days: np.ndarray
    wth: Path
    inp: Path
    lat: float
    nl: int


#: the former name of :class:`CropPart`
_CropPart = CropPart


def reference_crop_part(
    fx: Path, trno: int, out: Path, genotype: Path, weather_dir: Path, crop: FreeRunCrop | None = None
) -> CropPart:
    """The :class:`CropPart` of treatment ``trno`` of the FileX ``fx`` from its reference run's outputs
    ``out`` (``DSSAT48.INP``, ``Summary.OUT``, ``Weather.OUT``), with the genotype files of ``genotype``
    and the weather files of ``weather_dir``: the crop part's :attr:`FreeRunCrop.reference`
    (default :data:`CERES_FREE_RUN`)."""
    return (crop or CERES_FREE_RUN).reference(fx, trno, out, genotype, weather_dir)


def _ceres_reference(fx: Path, trno: int, out: Path, genotype: Path, weather_dir: Path) -> CropPart:
    """CERES-Maize's :class:`CropPart` (``ceres_params`` / ``ceres_forcing`` of the reference run)."""
    from agrijax.io.dssat import read_summary, read_wth
    from agrijax.sites.dssat_inputs import ceres_forcing, ceres_params

    inp = out / "DSSAT48.INP"
    p = ceres_params(str(inp), str(genotype / "MZCER048.ECO"), str(genotype / "MZCER048.SPE"), iswwat=True)
    summ = read_summary(out / "Summary.OUT")
    row = summ[summ["TRNO"] == int(trno)].iloc[0]
    text = inp.read_text(errors="replace").splitlines()
    wname = next(ln.split()[1] for ln in text if ln.startswith("WEATHERW"))
    wth = weather_dir / wname
    lat = float(read_wth(wth).attrs["site"]["LAT"])
    last = int(np.nanmax([row["MDAT"], row["HDAT"]]))
    # the crop's soil water, EOP and TRWUP come from the day's own modules (NaN in the forcing)
    f = ceres_forcing(
        str(out), int(trno), int(row["SDAT"]), last, int(p.soil.dlayr.shape[0]), lat, water=False
    )
    summary = {c: float(row[c]) for c in ("SDAT", "EDAT", "ADAT", "MDAT", "HDAT", "HWAM", "CWAM", "H#AM")}
    nl = int(p.soil.dlayr.shape[0])
    return CropPart(p, f, row, summary, np.asarray(f.yrdoy, dtype=np.int64), wth, inp, lat, nl)


#: the former name of :func:`reference_crop_part`
_crop_part = reference_crop_part


def dssat_data_dir(root: str | os.PathLike[str]) -> Path:
    """The directory holding ``Genotype`` and ``StandardData`` under a DSSAT root: ``source/Data``
    (an engine source tree with its build, the validation layout), ``Data`` (the public data
    downloaded by :func:`agrijax.io.examples.fetch_dssat_data`) or ``bin`` (an installed engine)."""
    r = Path(root)
    for d in (r / "source" / "Data", r / "Data", r / "bin"):
        if (d / "Genotype").is_dir():
            return d
    raise FileNotFoundError(f"no Genotype directory under {r} (source/Data, Data or bin)")


@on_host()
def free_run_inputs(
    filex: str | os.PathLike[str],
    trno: int,
    ref_out: str | os.PathLike[str] | None,
    data_dir: str | os.PathLike[str] | None = None,
    *,
    engine: str | os.PathLike[str] | None = None,
    source: str = "tables",
    weather_dir: str | os.PathLike[str] | None = None,
    soil_dirs: Sequence[str | os.PathLike[str]] | None = None,
    genotype_dir: str | os.PathLike[str] | None = None,
    standard_dir: str | os.PathLike[str] | None = None,
    cul_file: str | os.PathLike[str] | None = None,
    extend_days: int = 0,
    window_days: int | None = None,
    crop_part: FreeRunCrop | None = None,
) -> FreeRunInputs:
    """The free-run inputs of treatment ``trno`` of ``filex`` from its reference run's outputs
    ``ref_out`` (:func:`run_reference`: CERES-Maize's parameters, the crop weather, the days).
    ``crop_part``: the crop part (default :data:`CERES_FREE_RUN`; its crop's genotype files).

    ``source="tables"`` takes the soil and soil-water inputs from the instrumented-engine tables
    under ``data_dir`` (module docstring); ``source="native"`` builds them from the public files
    (:func:`native_series`: the experiment's ``.SOL`` found in ``soil_dirs`` (default: the FileX
    directory, then the engine's ``example_data/Soil``), the weather files of ``weather_dir``
    (default the engine's ``example_data/Weather``), the engine's standard data and the ecotype's
    ``KCAN``) and raises :class:`NativeInputError` for a treatment that needs a DSSAT process not
    ported. ``genotype_dir`` holds the ``MZCER048.ECO`` / ``.SPE`` the reference run read (default
    the engine's ``Genotype``). ``extend_days`` (native only) also builds the real weather and
    management of that many days after the reference season (:attr:`FreeRunInputs.extension`: the
    crop weather at ``Weather.OUT``'s printed precision), fewer when the weather files end earlier;
    a later-maturing cultivar is then simulated on real days instead of padding.

    ``ref_out=None`` (native only) runs no DSSAT at all (:func:`dssat_free_inputs`): CERES-Maize's
    parameters come from the ``.CUL`` (``cul_file``, default ``<genotype_dir>/MZCER048.CUL``),
    ``.ECO``, ``.SPE`` and the FileX (:mod:`agrijax.io.dssat.native_crop`), the crop weather from the
    native weather chain, and the season from the model itself: the published cultivar is simulated
    over ``window_days`` from the simulation start and the season ends at its maturity (or at the
    reported harvest date). ``engine`` is then only the root of the DSSAT data (``example_data``
    and ``Genotype`` / ``StandardData``, :func:`dssat_data_dir`)."""
    from agrijax.port.run_fortran import DSSAT_ENGINE

    if source not in ("tables", "native"):
        raise ValueError(f"source must be 'tables' or 'native', got {source!r}")
    fx = Path(filex)
    exp = fx.stem
    key = treatment_key(exp, trno)
    eng = Path(engine) if engine is not None else DSSAT_ENGINE
    std = dssat_data_dir(eng) if genotype_dir is None or standard_dir is None else None
    genotype = Path(genotype_dir) if genotype_dir is not None else Path(str(std)) / "Genotype"
    stdd = Path(standard_dir) if standard_dir is not None else Path(str(std)) / "StandardData"
    wdir = Path(weather_dir) if weather_dir is not None else eng / "example_data" / "Weather"
    if ref_out is None:
        if source != "native":
            raise ValueError("inputs without a reference run (ref_out=None) need source='native'")
        sdirs = (
            [Path(d) for d in soil_dirs]
            if soil_dirs is not None
            else [fx.parent, eng / "example_data" / "Soil"]
        )
        return dssat_free_inputs(
            fx,
            trno,
            weather_dir=wdir,
            soil_dirs=sdirs,
            genotype_dir=genotype,
            standard_dir=stdd,
            cul_file=cul_file,
            extend_days=extend_days,
            window_days=window_days,
            crop=crop_part,
        )
    if source == "tables":
        if data_dir is None:
            raise ValueError("source='tables' needs data_dir")
        miss = missing_tables(exp, trno, data_dir)
        if miss:
            raise FileNotFoundError(f"{key}: free-run tables missing: {[str(p) for p in miss]}")
    out = Path(ref_out)
    cp = crop_part or CERES_FREE_RUN
    crop = reference_crop_part(fx, trno, out, genotype, wdir, cp)
    from agrijax.io.dssat import read_filex

    if cp is CERES_FREE_RUN:
        _pest_check(key, fx, read_filex(fx), trno, crop.params, stdd.parent)
    if source == "tables":
        assert data_dir is not None
        part = table_series(key, crop, Path(data_dir))
        sdirs = (
            [Path(d) for d in soil_dirs]
            if soil_dirs is not None
            else [fx.parent, eng / "example_data" / "Soil"]
        )
        part["site"] = _with_bd_oc(key, fx, trno, part["site"], sdirs)
    else:
        sdirs = (
            [Path(d) for d in soil_dirs]
            if soil_dirs is not None
            else [fx.parent, eng / "example_data" / "Soil"]
        )
        from agrijax.io.dssat.native_crop import last_weather_day

        ext = [_yrdoy_next(int(crop.days[-1]), i) for i in range(1, int(extend_days) + 1)]
        if ext:
            end = last_weather_day(crop.wth, int(crop.days[0]) // 100000)
            ext = [d for d in ext if d <= end]  # the weather files may end earlier
        days = np.concatenate([crop.days, np.asarray(ext, dtype=np.int64)])
        inp = cp.read_inp(crop.inp)
        part = native_soil_series(fx, trno, days, inp, crop.wth, sdirs, stdd)
        part["ksevap"], part["ktrans"] = cp.extinction(inp, genotype)
        n = crop.days.shape[0]
        if ext:
            part["extension"] = {k: np.asarray(v)[n:] for k, v in part["series"].items()}
            part["series"] = {k: np.asarray(v)[:n] for k, v in part["series"].items()}
            part["extension_crop"] = crop_extension(crop.forcing, part["extension"], ext, crop.lat, cp)
        part["notes"]["extension_days"] = len(ext)
        if part["nl"] != crop.nl:
            raise ValueError(f"{key}: {part['nl']} native soil layers, {crop.nl} in DSSAT48.INP")
    harvs = harvest_option(read_filex(fx), trno)
    check_harvest(key, harvs, crop.summary, crop.days)
    return FreeRunInputs(
        key=key,
        exp=exp,
        trno=int(trno),
        out=out,
        cultivar=_filex_cultivar(fx, trno),
        params_crop=crop.params,
        forcing_crop=crop.forcing,
        summary=crop.summary,
        harvest=harvs,
        crop=cp,
        **part,
    )


def _with_bd_oc(key: str, fx: Path, trno: int, site: Any, soil_dirs: Sequence[Path]) -> Any:
    """``site`` (read from the tables, which hold no ``BD`` or ``OC``) with the ``BD`` and ``OC`` of
    the treatment's soil file (:func:`~agrijax.sites.dssat_soil_props.soil_bd_oc`) on the same layers."""
    from agrijax.io.dssat import read_filex
    from agrijax.io.dssat.native_management import switches, treatment_levels
    from agrijax.io.dssat.native_soil import find_soil_profile, native_soil

    x = read_filex(fx)
    fl = x["FIELDS"][int(treatment_levels(x, trno)["FL"])]
    prof = find_soil_profile(str(fl["ID_SOIL"]).strip(), list(soil_dirs))
    soil = native_soil(prof, switches(x, trno).mesol)
    if not np.array_equal(np.asarray(soil.dlayr, np.float64), np.asarray(site.dlayr, np.float64)):
        raise ValueError(
            f"{key}: the soil file's layers {np.asarray(soil.dlayr).tolist()} are not the tables' "
            f"{np.asarray(site.dlayr).tolist()}"
        )
    bd, oc = soil_bd_oc(prof, soil)
    return dataclasses.replace(site, bd=bd, oc=oc)


def _yrdoy_next(yrdoy: int, days: int) -> int:
    import datetime as _dt

    d = _dt.date(yrdoy // 1000, 1, 1) + _dt.timedelta(days=yrdoy % 1000 - 1 + days)
    return d.year * 1000 + d.timetuple().tm_yday


def crop_extension(
    fc: Any,
    ext: Mapping[str, np.ndarray],
    days: Sequence[int],
    lat: float,
    crop: FreeRunCrop | None = None,
) -> Any:
    """The crop forcing of the extension days ``days`` (their soil / weather series ``ext``) after the
    reference season's crop forcing ``fc`` at latitude ``lat``: the crop part's
    :attr:`FreeRunCrop.extension` (default :data:`CERES_FREE_RUN`)."""
    return (crop or CERES_FREE_RUN).extension(fc, ext, days, lat)


def _ceres_extension(fc: Any, ext: Mapping[str, np.ndarray], days: Sequence[int], lat: float) -> Any:
    """The crop forcing of the extension days, as the reference run's ``Weather.OUT`` would print it
    (:func:`agrijax.sites.dssat_inputs.ceres_forcing`: the weather at one decimal, daylength and
    twilight daylength from the latitude; soil water, ``EOP``, ``TRWUP`` from the day's own modules)."""
    from agrijax.io.dssat.native_crop import crop_weather
    from agrijax.processes.crop.ceres_maize._util import daylength, twilight_daylength

    cw = crop_weather(ext["tmax_w"], ext["tmin_w"], ext["srad"], ext["co2"])
    doy = jnp.asarray(np.asarray(days, dtype=float) % 1000)
    m = len(days)
    nl = int(np.asarray(fc.sw).shape[-1])
    return fc.replace(
        yrdoy=jnp.asarray(np.asarray(days, dtype=np.int32)),
        tmax=jnp.asarray(cw["tmax"]),
        tmin=jnp.asarray(cw["tmin"]),
        srad=jnp.asarray(cw["srad"]),
        dayl=daylength(doy, lat),
        twilen=twilight_daylength(doy, lat),
        co2=jnp.asarray(cw["co2"]),
        snow=jnp.zeros(m),
        sw=jnp.full((m, nl), jnp.nan),
        eop=jnp.full(m, jnp.nan),
        trwup=jnp.full(m, jnp.nan),
    )


def spam_extinction(key: str, spam_in: Mapping[str, Any]) -> tuple[float, float]:
    """``KSEVAP`` and ``KTRANS`` of the ``SPAM`` entry table ``spam_in``: each constant over the
    season (the crop sets them at season init, ``CROPGRO.for:246-247``, ``plant.for`` for
    CERES-Maize), not necessarily equal (CROPGRO: ``KSEVAP = -99``, ``KTRANS = KEP``)."""
    ks = np.unique(np.asarray(spam_in["KSEVAP"], dtype=np.float64))
    kt = np.unique(np.asarray(spam_in["KTRANS"], dtype=np.float64))
    if not (ks.size == 1 and kt.size == 1):
        raise ValueError(f"{key}: KSEVAP {ks} or KTRANS {kt} changes during the season")
    return float(ks[0]), float(kt[0])


def table_series(key: str, crop: CropPart, data: Path) -> dict[str, Any]:
    """The soil / soil-water part of :class:`FreeRunInputs` from the instrumented-engine tables under
    ``data`` for the days of the crop part ``crop`` (``days``, ``nl``; crop-neutral), with the
    ``KSEVAP`` / ``KTRANS`` of the ``SPAM`` entry table (:func:`spam_extinction`)."""
    from agrijax.models.day_dssat486 import DssatSite

    days = crop.days
    si_dates, si = _table(data / SPAM_TABLES, f"{key}_spam_in")
    d = data / DSW_TABLES / key
    rate_dates, ri = _table(d, "wb_rate_in")
    integr_dates, ii = _table(d, "wb_integr_in")
    _, mri = _table(d, "mulch_rate_in")
    _, si0 = _table(d, "wb_seasinit_in")
    pmf = 0.0
    if (d / "rnoff_in.npz").is_file():
        pmf = float(_table(d, "rnoff_in")[1]["PMFRACTION"][0])
    pos = {int(x): i for i, x in enumerate(rate_dates.tolist())}
    ipos = {int(x): i for i, x in enumerate(integr_dates.tolist())}
    spos = {int(x): i for i, x in enumerate(si_dates.tolist())}
    missing = [int(x) for x in days if int(x) not in pos or int(x) not in ipos or int(x) not in spos]
    if missing:
        raise ValueError(f"{key}: crop days without a WATBAL (RATE, INTEGR) / SPAM table row: {missing[:5]}")
    absent = [f"SP_{k.upper()}" for k in (*SOILPROP, "cn", "swcon") if f"SP_{k.upper()}" not in ii]
    if absent:
        raise ValueError(
            f"{key}: the WATBAL INTEGR table (wb_integr_in) holds no {absent}: the day's SOILPROP at the "
            "INTEGR exit is read from it (a WATBAL dump request that records every SP_ field at every "
            "phase gives them)"
        )
    at = np.asarray([pos[int(x)] for x in days])
    iat = np.asarray([ipos[int(x)] for x in days])
    sat_ = np.asarray([spos[int(x)] for x in days])
    nl = int(ri["SP_NLAYR"][0])
    if nl != crop.nl:
        raise ValueError(f"{key}: {nl} soil layers in the tables, {crop.nl} in DSSAT48.INP")

    def lay(tab: dict[str, np.ndarray], name: str, idx: Any = None) -> np.ndarray:
        v = np.asarray(tab[name], dtype=np.float64)[:, :nl]
        return v if idx is None else v[idx]

    def sca(tab: dict[str, np.ndarray], name: str, idx: Any = None) -> np.ndarray:
        v = np.asarray(tab[name], dtype=np.float64).reshape(-1)
        return v if idx is None else v[idx]

    src = si0 if "SP_DLAYR" in si0 else ri
    static = {k: lay(src, f"SP_{k.upper()}")[0] for k in SOILPROP}
    static_cn, static_swcon = float(sca(src, "SP_CN")[0]), float(sca(src, "SP_SWCON")[0])
    daily = {k: lay(ri, f"SP_{k.upper()}", at) for k in SOILPROP}
    daily["cn"] = sca(ri, "SP_CN", at)
    daily["swcon"] = sca(ri, "SP_SWCON", at)
    # SOILPROP at the INTEGR exit (after SOILDYN INTEGR, which SOIL calls before WATBAL): every field
    # from WATBAL INTEGR's own row of the day, the last day included (SOIL.for:126-130)
    integr = {k: lay(ii, f"SP_{k.upper()}", iat) for k in SOILPROP}
    integr["cn"] = sca(ii, "SP_CN", iat)
    integr["swcon"] = sca(ii, "SP_SWCON", iat)
    changes = any(np.any(daily[k] != static[k][None, :]) for k in SOILPROP) or bool(
        np.any(integr["dlayr"] != static["dlayr"][None, :])
    )
    changes |= bool(np.any(daily["cn"] != static_cn) or np.any(daily["swcon"] != static_swcon))
    mesev = _chr(si["MESEV"][0])
    meinf = _chr(ri["MEINF"][0])
    site = DssatSite(
        dlayr=decimal_of(static["dlayr"]),
        ds=decimal_of(static["ds"]),
        ll=decimal_of(static["ll"]),
        dul=decimal_of(static["dul"]),
        sat=decimal_of(static["sat"]),
        swcn=decimal_of(static["swcn"]),
        cn=float(decimal_of(static_cn)),
        swcon=float(decimal_of(static_swcon)),
        salb=float(decimal_of(si["SALB_S"][0])),
        u=float(decimal_of(si["U_S"][0])),
        mesev=mesev,
        meinf=meinf,
        actwtd=float(sca(ri, "ACTWTD")[0]),
        pmfraction=pmf,
    )
    series = {
        "rain": sca(ri, "RAIN", at),
        "tmax": sca(ri, "TMAX", at),
        "irrigation": sca(ri, "IRRAMT", at),
        "m_mass": sca(ri, "M_MASS", at),
        "m_cover": sca(ri, "M_COVER", at),
        "m_new": sca(ri, "M_NEW", at),
        "m_watfac": sca(ri, "M_WATFAC", at),
        "mulch_am": sca(si, "MULCH_AM", sat_),
        "mulch_extfac": sca(si, "MUL_EXTFAC", sat_),
        "tavg": sca(si, "TAVG_W", sat_),
        "wind_run": sca(si, "WINDSP_W", sat_),
        "co2": sca(si, "CO2_W", sat_),
        "srad": sca(si, "SRAD_W", sat_),
        "tmax_w": sca(si, "TMAX_W", sat_),
        "tmin_w": sca(si, "TMIN_W", sat_),
        **{f"soil_{k}": v for k, v in daily.items()},
        **{f"sd_{k}": v for k, v in integr.items()},
    }
    ksevap, ktrans = spam_extinction(key, si)
    return {
        "nl": nl,
        "mesev": mesev,
        "site": site,
        "soildyn": bool(changes),
        "series": series,
        "sw0": lay(ri, "SW", at)[0],
        "snow0": float(sca(ri, "SNOW")[at[0]]),
        "mulch0": float(sca(mri, "MULCHWAT")[at[0]]),
        "mulch_evap0": float(sca(mri, "MULCHEVAP")[at[0]]),
        "ksevap": ksevap,
        "ktrans": ktrans,
        "notes": {
            "source": "tables",
            "mesev": mesev,
            "meinf": meinf,
            "soildyn_replay": bool(changes),
            "first_day_is_simulation_start": int(days[0]) == int(rate_dates[0]),
        },
    }


#: the former name of :func:`table_series`
_table_series = table_series


def simulation_start(x: dict[str, Any], trno: int, first_weather: int) -> int:
    """``YRSIM`` of the treatment (the FileX ``SDATE`` through ``Y4K_DOY``; without a
    simulation-control level the planting date, ``IPSIM.for`` 117)."""
    from agrijax.io.dssat.native_management import treatment_levels
    from agrijax.io.dssat.observed import y4k_date

    tr = treatment_levels(x, trno)
    sm = int(tr.get("SM", 0) or 0)
    lev = (x.get("SIMULATION CONTROLS") or {}).get(sm) if sm > 0 else None
    if lev is not None:
        sdate = lev.get("GENERAL", {})["SDATE"]
    else:
        sdate = x["PLANTING DETAILS"][int(tr["MP"])]["PDATE"]
    d = y4k_date(int(sdate), first_weather=first_weather)
    return d.year * 1000 + d.timetuple().tm_yday


#: the former name of :func:`simulation_start`
_sim_start = simulation_start


def native_series(
    filex: str | os.PathLike[str],
    trno: int,
    days: Any,
    inp: str | os.PathLike[str] | dict[str, Any],
    wth: str | os.PathLike[str],
    soil_dirs: Sequence[str | os.PathLike[str]],
    standard_data: str | os.PathLike[str],
    eco: str | os.PathLike[str],
) -> dict[str, Any]:
    """Host-side: the soil / soil-water part of :class:`FreeRunInputs` built from the public files
    (:func:`native_soil_series`) with CERES-Maize's ``KSEVAP = KTRANS = KEP`` of the ecotype file
    ``eco`` (``inp``: a ``DSSAT48.INP`` path, read by :func:`agrijax.sites.dssat_inputs.read_inp`, or
    its dict)."""
    from agrijax.sites.dssat_inputs import read_inp

    ref = inp if isinstance(inp, dict) else read_inp(str(inp))
    part = native_soil_series(filex, trno, days, ref, wth, soil_dirs, standard_data)
    kep = _ceres_kep(ref, Path(eco))
    return {**part, "ksevap": kep, "ktrans": kep}


def _ceres_kep(inp: Mapping[str, Any], eco: Path) -> float:
    """CERES-Maize's ``KEP`` from the ecotype's ``KCAN``
    (:func:`~agrijax.io.dssat.native_management.extinction_kep`)."""
    from agrijax.io.dssat import read_eco
    from agrijax.io.dssat.native_management import extinction_kep

    cul = inp["cultivar"]
    assert isinstance(cul, dict)
    return extinction_kep(float(read_eco(eco).loc[str(cul["ECO"]).strip()]["KCAN"]))


def _ceres_extinction(inp: Mapping[str, Any], genotype: Path) -> tuple[float, float]:
    """CERES-Maize's ``(KSEVAP, KTRANS)``: both ``KEP`` of the ecotype file (``plant.for``)."""
    kep = _ceres_kep(inp, genotype / MAIZE.eco)
    return kep, kep


def native_soil_series(
    filex: str | os.PathLike[str],
    trno: int,
    days: Any,
    inp: Mapping[str, Any],
    wth: str | os.PathLike[str],
    soil_dirs: Sequence[str | os.PathLike[str]],
    standard_data: str | os.PathLike[str],
    *,
    crops: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Host-side: the crop-neutral soil / soil-water part of :class:`FreeRunInputs` built from the public
    files (:mod:`agrijax.io.dssat.native_soil`, :mod:`~agrijax.io.dssat.native_weather`,
    :mod:`~agrijax.io.dssat.native_management`) for the simulated ``days`` (the first the
    simulation start): the static ``SOILPROP`` and initial water of the ``.SOL`` / FileX, the
    daily weather record of the ``.WTH`` ``wth`` (``TAVG`` of ``HMET``, the 2 m wind, ``CO2VAL``
    with ``standard_data/CO2048.WDA``), the reported irrigation, the residue parameters of
    ``standard_data/RESCH048.SDA``, no mulch, snow or water table; no ``ksevap`` / ``ktrans`` (the
    crop's, :attr:`FreeRunCrop.extinction`). The soil is checked against the ``ds``, ``ll``, ``dul``,
    ``sat`` of ``inp`` (what the crop reads from the reference run's ``DSSAT48.INP``, or
    :func:`native_inp`). Raises :class:`NativeInputError` for a treatment that needs a DSSAT process
    not ported (:func:`agrijax.io.dssat.native_management.unsupported_features`; ``crops``, when
    given, the crop codes it accepts, else its maize default)."""
    from agrijax.io.dssat import read_filex
    from agrijax.io.dssat.native_management import (
        irrigation_amounts,
        residue_parameters,
        switches,
        treatment_levels,
        unsupported_features,
    )
    from agrijax.io.dssat.native_soil import find_soil_profile, initial_soil_water, native_soil
    from agrijax.io.dssat.native_weather import native_weather
    from agrijax.models.day_dssat486 import DssatSite

    fx = Path(filex)
    key = treatment_key(fx.stem, trno)
    x = read_filex(fx)
    bad = unsupported_features(x, trno) if crops is None else unsupported_features(x, trno, crops=crops)
    if bad:
        raise NativeInputError(key, bad)
    dd = np.asarray(days, dtype=np.int64)
    start = simulation_start(x, trno, int(dd[0]))
    if start != int(days[0]):
        raise NativeInputError(
            key,
            [f"the crop days start on {int(days[0])}, not on the simulation start {start} (fallow spin-up)"],
        )
    sw = switches(x, trno)
    tr = treatment_levels(x, trno)
    fl = x["FIELDS"][int(tr["FL"])]
    prof = find_soil_profile(str(fl["ID_SOIL"]).strip(), [Path(d) for d in soil_dirs])
    soil = native_soil(prof, sw.mesol)
    ref = inp
    for name, ours in (("ds", soil.ds), ("ll", soil.ll), ("dul", soil.dul), ("sat", soil.sat)):
        theirs = np.asarray(ref[name], dtype=np.float64)
        if theirs.shape != ours.shape or not np.array_equal(theirs, ours):
            raise ValueError(
                f"{key}: native soil {name} {ours.tolist()} differs from DSSAT48.INP {theirs.tolist()}"
            )
    ic_lev = int(tr.get("IC", 0) or 0)
    ic = x.get("INITIAL CONDITIONS", {}).get(ic_lev, {}) if ic_lev else {}
    sw0 = initial_soil_water(soil, ic.get("rows"))
    std = Path(standard_data)
    w = native_weather(Path(wth), dd.tolist(), co2_option=sw.co2, co2_file=std / "CO2048.WDA")
    irr = irrigation_amounts(x, trno, dd.tolist())
    res = residue_parameters(str(ic.get("PCR", "") or ""), std / "RESCH048.SDA")
    site = DssatSite(
        dlayr=soil.dlayr,
        ds=soil.ds,
        ll=soil.ll,
        dul=soil.dul,
        sat=soil.sat,
        swcn=soil.swcn,
        cn=soil.cn,
        swcon=soil.swcon,
        salb=soil.salb,
        u=soil.u,
        mesev=sw.mesev,
        meinf=sw.infil,
        actwtd=1000.0,
        pmfraction=0.0,
        **dict(zip(("bd", "oc"), soil_bd_oc(prof, soil), strict=True)),
    )
    n = int(dd.shape[0])
    f64 = lambda v: np.asarray(v, dtype=np.float32).astype(np.float64)  # noqa: E731
    zero = np.zeros(n)
    series = {
        "rain": f64(w.rain),
        "tmax": f64(w.tmax),
        "irrigation": f64(irr),
        "m_mass": zero,
        "m_cover": zero,
        "m_new": zero,
        "m_watfac": np.full(n, res.watfac),
        "mulch_am": np.full(n, res.am),
        "mulch_extfac": np.full(n, res.extfac),
        "tavg": f64(w.tavg),
        "wind_run": f64(w.windsp),
        "co2": f64(w.co2),
        "srad": f64(w.srad),
        "tmax_w": f64(w.tmax),
        "tmin_w": f64(w.tmin),
    }
    return {
        "nl": soil.nl,
        "mesev": sw.mesev,
        "site": site,
        "soildyn": False,
        "series": series,
        "sw0": f64(np.asarray(sw0, np.float32)),
        "snow0": 0.0,
        "mulch0": 0.0,
        "mulch_evap0": 0.0,
        "notes": {
            "source": "native",
            "mesev": sw.mesev,
            "meinf": sw.infil,
            "soildyn_replay": False,
            "first_day_is_simulation_start": True,
            "soil_profile": prof.id,
            "weather_files": list(w.files),
            "residue_type": res.restype,
        },
    }


#: days simulated from the simulation start to find the season's end without DSSAT (the longest
#: example season is 207 days; the extension follows it)
SEASON_WINDOW = 240
#: harvest options the DSSAT-free inputs support: at maturity, on the reported date
_HARVS = ("M", "R")


def season_outputs() -> Any:
    """The daily outputs of :meth:`FreeRunInputs.simulate` for maize: those of
    :func:`agrijax.models.day_dssat486.day_outputs` and the crop's ``mdate`` (``MDATE``, -99 until
    maturity or a crop failure sets it; the end of the crop of the season readout,
    :func:`agrijax.calib.dssat_day.entry_values`). Another crop's are its crop part's
    (:attr:`FreeRunCrop.model` compiles the day with them)."""
    from agrijax.core.state import get_path
    from agrijax.models.day_dssat486 import SLOT, day_outputs

    base = day_outputs(SLOT)

    def outputs(state: Any, params: Any, forcing_t: Any) -> dict[str, Any]:
        return {**base(state, params, forcing_t), "mdate": get_path(state, f"crops.{SLOT}").phen.mdate}

    return outputs


def _build_season_model(mesev: str) -> Any:
    """The maize day with its daily outputs for ``mesev``, built anew."""
    from agrijax.models.day_dssat486 import SLOT, day_dssat486, day_processes

    return day_dssat486(SLOT).compile(
        day_processes(SLOT, mesev=mesev), outputs=season_outputs(), exact_lags=True
    )


@functools.lru_cache(maxsize=4)
def _season_model(mesev: str) -> Any:
    """The maize day with its daily outputs for ``mesev`` (one per soil evaporation, so its compiled
    runners are reused from season to season)."""
    return _build_season_model(mesev)


def season_model(mesev: str, crop: FreeRunCrop | None = None) -> Any:
    """The compiled day of the crop part ``crop`` (default :data:`CERES_FREE_RUN`) with its daily
    outputs for the soil evaporation ``mesev`` (:attr:`FreeRunCrop.model`; cached per ``mesev``)."""
    return (crop or CERES_FREE_RUN).model(mesev)


def harvest_option(x: Mapping[str, Any], trno: int) -> str:
    """The harvest option (``HARVS``, first letter, upper case; ``"M"`` when blank) of treatment
    ``trno`` of a :func:`~agrijax.io.dssat.read_filex` dict: the ``MANAGEMENT`` block of the
    treatment's simulation-control level (level 1 when the treatment names none)."""
    from agrijax.io.dssat.native_management import treatment_levels

    tr = treatment_levels(x, trno)
    sc = x.get("SIMULATION CONTROLS", {}) or {}
    ma = sc.get(int(tr.get("SM", 0) or 0), sc.get(1, {})).get("MANAGEMENT", {}) or {}
    return str(ma.get("HARVS", "M") or "M").strip().upper()[:1] or "M"


def check_harvest(key: str, harvest: str, summary: Mapping[str, float], days: np.ndarray) -> None:
    """A reported harvest (``HARVS = R``) must end the reference season: ``Summary.OUT``'s ``HDAT`` is
    its last day; ``ValueError`` otherwise."""
    if harvest != "R":
        return
    hdat = summary.get("HDAT", float("nan"))
    if not np.isfinite(hdat) or int(hdat) != int(days[-1]):
        raise ValueError(
            f"{key}: HARVS = R but the reference season ends on {int(days[-1])}, not on HDAT = {hdat}"
        )


def native_inp(
    x: dict[str, Any],
    trno: int,
    soil_dirs: Sequence[str | os.PathLike[str]],
    cul: str | os.PathLike[str],
    first_weather: int | None = None,
    *,
    crop: FreeRunCrop | None = None,
) -> dict[str, Any]:
    """Host-side: what the crop part's :attr:`FreeRunCrop.read_inp` reads from a ``DSSAT48.INP``
    (:func:`agrijax.sites.dssat_inputs.read_inp` for maize), rebuilt from the FileX ``x``
    (:func:`agrijax.io.dssat.read_filex`), the ``.SOL`` in ``soil_dirs`` and the ``.CUL`` file ``cul``
    (:mod:`agrijax.io.dssat.native_crop`): the cultivar row as the crop part reads it
    (:attr:`FreeRunCrop.native_cultivar`; default :data:`CERES_FREE_RUN`), the planting and the soil
    values the crop reads."""
    from agrijax.io.dssat.native_crop import native_planting, native_soil_crop
    from agrijax.io.dssat.native_management import switches, treatment_levels
    from agrijax.io.dssat.native_soil import find_soil_profile, native_soil

    tr = treatment_levels(x, trno)
    fl = x["FIELDS"][int(tr["FL"])]
    prof = find_soil_profile(str(fl["ID_SOIL"]).strip(), [Path(d) for d in soil_dirs])
    soil = native_soil(prof, switches(x, trno).mesol)
    cultivar = (crop or CERES_FREE_RUN).native_cultivar
    return {
        "cultivar": cultivar(Path(cul), str(x["CULTIVARS"][tr["CU"]]["INGENO"]).strip()),
        **native_planting(x, trno, first_weather),
        **native_soil_crop(prof, soil),
    }


@on_host()
def dssat_free_inputs(
    filex: str | os.PathLike[str],
    trno: int,
    *,
    weather_dir: str | os.PathLike[str],
    soil_dirs: Sequence[str | os.PathLike[str]],
    genotype_dir: str | os.PathLike[str],
    standard_dir: str | os.PathLike[str],
    cul_file: str | os.PathLike[str] | None = None,
    extend_days: int = 0,
    window_days: int | None = None,
    crop: FreeRunCrop | None = None,
) -> FreeRunInputs:
    """Host-side: the free-run inputs of treatment ``trno`` of ``filex`` without running DSSAT
    (:func:`free_run_inputs` with ``ref_out=None``), for the crop part ``crop`` (default
    :data:`CERES_FREE_RUN`: CERES-Maize; the genotype files, cultivar row, parameters, crop weather,
    stage table and season outputs named below are the crop part's).

    The FileX gives the simulation start (:func:`agrijax.io.dssat.native_crop.season_start`), the
    weather file (``<WSTA><YY>01.WTH`` in ``weather_dir``) and, with the ``.CUL`` / ``.ECO`` /
    ``.SPE`` of ``genotype_dir`` and the ``.SOL`` of ``soil_dirs``, CERES-Maize's parameters
    (:func:`native_inp`); the soil and soil-water inputs are :func:`native_series`, the crop weather
    their record at ``Weather.OUT``'s precision. The published cultivar is then simulated over
    ``window_days`` (default the crop part's :attr:`FreeRunCrop.window_days`, else
    :data:`SEASON_WINDOW`) from the simulation start; the season ends at its maturity (``HARVS = M``)
    or at the reported harvest date (``R``), the days after it
    (up to ``extend_days``) become :attr:`FreeRunInputs.extension`. :attr:`FreeRunInputs.summary`
    holds that simulation's dates and values (``SDAT``, ``EDAT``, ``ADAT``, ``MDAT``, ``HDAT``,
    ``HWAM``, ``CWAM``, ``H#AM``). Needs ``jax_enable_x64``."""
    from agrijax.io.dssat import read_filex, read_wth
    from agrijax.io.dssat.native_crop import season_start, weather_file_name
    from agrijax.io.dssat.native_management import treatment_levels
    from agrijax.io.dssat.observed import y4k_date
    from agrijax.sites.dssat_inputs import yrdoy_range

    if not jax.config.jax_enable_x64:
        raise RuntimeError("the DSSAT day runs in float64: jax.config.update('jax_enable_x64', True)")
    cp = crop or CERES_FREE_RUN
    rec = cp.record
    fx = Path(filex)
    key = treatment_key(fx.stem, trno)
    x = read_filex(fx)
    bad = list(cp.unsupported(x, trno))
    tr = treatment_levels(x, trno)
    harvs = harvest_option(x, trno)
    if harvs not in _HARVS:
        bad.append(
            f"HARVS = {harvs}: harvest options other than at maturity (M) or reported (R) not implemented"
        )
    if bad:
        raise NativeInputError(key, bad)
    fl = x["FIELDS"][int(tr["FL"])]
    wdir = Path(weather_dir)
    year0 = season_start(x, trno) // 1000  # the cross-over rule, before the weather file is known
    wth = wdir / weather_file_name(str(fl["WSTA"]), year0)
    if not wth.is_file():
        raise FileNotFoundError(f"{key}: weather file {wth} not found")
    wdf = read_wth(wth, dssat_spans=True, century=year0 // 100)
    first = int(wdf["date"].iloc[0].strftime("%Y%j"))
    start = season_start(x, trno, first)
    lat = float(wdf.attrs["site"]["LAT"])
    genotype = Path(genotype_dir)
    cul = Path(cul_file) if cul_file is not None else genotype / rec.cul
    inp = native_inp(x, trno, soil_dirs, cul, first, crop=cp)
    params = cp.native_params(inp, genotype)
    if cp is CERES_FREE_RUN:
        _pest_check(key, fx, x, trno, params, Path(standard_dir).parent)
    from agrijax.io.dssat.native_crop import last_weather_day

    window = int(window_days or cp.window_days or SEASON_WINDOW) + int(extend_days)
    last = min(_yrdoy_next(start, window - 1), last_weather_day(wth, year0 // 100))
    days = np.asarray(yrdoy_range(start, last), dtype=np.int64)
    part = native_soil_series(fx, trno, days, inp, wth, soil_dirs, standard_dir)
    part["ksevap"], part["ktrans"] = cp.extinction(inp, genotype)
    n_win = days.shape[0]
    nl = int(part["nl"])
    fc = cp.weather_forcing(part["series"], days, lat, nl)
    full = FreeRunInputs(
        key=key,
        exp=fx.stem,
        trno=int(trno),
        out=None,
        cultivar=_filex_cultivar(fx, trno),
        params_crop=params,
        forcing_crop=fc,
        summary={},
        crop=cp,
        **part,
    )
    # the season: the published cultivar simulated over the window, up to its maturity / harvest
    p0 = full.params()
    # run on the whole window (a window cut short by the weather files is padded): one compiled
    # program for every treatment and scenario of the crop
    o = run_sites_one(full, p0, run_days=max(window, n_win), state_params=p0)
    ist = np.asarray(o[cp.stage_output])[:, 0]

    def first_of(code: int) -> int | None:
        hit = np.nonzero(ist == code)[0]
        return int(hit[0]) if hit.size else None

    mat = first_of(rec.stage("MDAT"))
    if harvs == "R":
        mh = int(tr.get("MH", 0) or 0)
        rows = x.get("HARVEST DETAILS", {}).get(mh, {}).get("rows") or [
            x.get("HARVEST DETAILS", {}).get(mh, {})
        ]
        hd = y4k_date(int(float(rows[0]["HDATE"])), first_weather=first)
        hdat = hd.year * 1000 + hd.timetuple().tm_yday
        pos = np.nonzero(days == hdat)[0]
        if not pos.size:
            raise NativeInputError(key, [f"reported harvest date {hdat} outside {window} days of the start"])
        end = int(pos[0])
    else:
        if mat is None:
            raise NativeInputError(
                key,
                [
                    f"the crop does not reach maturity within {n_win} days of the start (the window ends on "
                    f"{last}, at the latest where the weather files end or hold a record DSSAT stops on)"
                ],
            )
        end = mat
    n = end + 1
    extend_days = min(int(extend_days), n_win - n)
    cut = lambda a: np.asarray(a)[:n]  # noqa: E731
    tail = lambda a: np.asarray(a)[n : n + int(extend_days)]  # noqa: E731
    series = {k: cut(v) for k, v in part["series"].items()}
    ext = {k: tail(v) for k, v in part["series"].items()} if extend_days else {}
    # device_put, not jnp.asarray: the same arrays without a compiled conversion per season length
    fc_season = jax.tree.map(lambda a: jax.device_put(cut(a)), fc)
    fc_ext = jax.tree.map(lambda a: jax.device_put(tail(a)), fc) if extend_days else None
    pos_of = lambda code: first_of(code)  # noqa: E731
    at = lambda i: float(days[i]) if i is not None and i < n else float("nan")  # noqa: E731
    summary = {
        "SDAT": float(days[0]),
        "EDAT": at(pos_of(rec.stage("EDAT"))),
        "ADAT": at(pos_of(rec.stage("ADAT"))),
        "MDAT": at(mat),
        "HDAT": float(days[end]),
        **{k: float(np.asarray(o[v])[end, 0]) for k, v in cp.end_values.items()},
    }
    notes = dict(part["notes"])
    notes.update(dssat_free=True, extension_days=int(extend_days), season_window=n_win, harvest=harvs)
    return FreeRunInputs(
        key=key,
        exp=fx.stem,
        trno=int(trno),
        out=None,
        cultivar=full.cultivar,
        params_crop=params,
        forcing_crop=fc_season,
        summary=summary,
        nl=nl,
        mesev=part["mesev"],
        site=part["site"],
        soildyn=part["soildyn"],
        series=series,
        sw0=part["sw0"],
        snow0=part["snow0"],
        mulch0=part["mulch0"],
        mulch_evap0=part["mulch_evap0"],
        ksevap=part["ksevap"],
        ktrans=part["ktrans"],
        notes=notes,
        extension=ext,
        extension_crop=fc_ext,
        harvest=harvs,
        crop=cp,
    )


def run_sites_one(
    x: FreeRunInputs,
    params: dict[str, Any],
    *,
    run_days: int | None = None,
    state_params: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Host-side: the day over all of ``x``'s days with ``params`` (the published cultivar's morning
    state: ``state_params``, default ``x.params()``), daily outputs ``[days, ...]`` (one compiled
    program per soil evaporation and shape). ``run_days`` (at least ``x.n_days``) runs that many days,
    the forcing padded as :meth:`FreeRunInputs.forcing` pads it, and returns the outputs of ``x``'s own
    days: the day is causal, so they are those of the unpadded run, and every treatment run on the same
    ``run_days`` shares one compiled program."""
    from agrijax.core.runtime import run_sites

    n = x.n_days if run_days is None else int(run_days)
    out = run_sites(
        x.part.model(x.mesev),
        stack_trees([params]),
        stack_trees([x.forcing(n)]),
        stack_trees([x.state(x.params() if state_params is None else state_params)]),
    )
    return {k: np.asarray(v)[0][: x.n_days] for k, v in out.items()}


def stack_trees(trees: Sequence[Any]) -> Any:
    """Leaves of ``trees`` stacked on a new leading axis (NumPy)."""
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs]), *trees)


# ------------------------------------------------------------------------ CERES-Maize's crop part
def _ceres_read_inp(path: Path) -> dict[str, Any]:
    from agrijax.sites.dssat_inputs import read_inp

    return read_inp(str(path))


def _ceres_native_cultivar(cul: Path, cultivar: str) -> dict[str, Any]:
    from agrijax.io.dssat.native_crop import native_cultivar

    return native_cultivar(cul, cultivar)


def _ceres_native_params(inp: Mapping[str, Any], genotype: Path) -> Any:
    from agrijax.sites.dssat_inputs import ceres_params_from

    return ceres_params_from(dict(inp), str(genotype / MAIZE.eco), str(genotype / MAIZE.spe), iswwat=True)


def _ceres_weather_forcing(series: Mapping[str, np.ndarray], days: np.ndarray, lat: float, nl: int) -> Any:
    """CERES-Maize's crop forcing of ``days`` (``CeresReplayForcing``): the crop weather as
    ``Weather.OUT`` prints it (:func:`agrijax.io.dssat.native_crop.crop_weather`), daylength and
    twilight daylength from the latitude; the soil water, ``EOP``, ``TRWUP`` NaN (the day's own)."""
    from agrijax.io.dssat.native_crop import crop_weather
    from agrijax.processes.crop.ceres_maize._util import daylength, twilight_daylength
    from agrijax.sites.dssat_inputs import CeresReplayForcing

    n_win = days.shape[0]
    cw = crop_weather(series["tmax_w"], series["tmin_w"], series["srad"], series["co2"])
    doy = jnp.asarray(np.asarray(days % 1000, dtype=float))
    return CeresReplayForcing(
        yrdoy=jnp.asarray(days.astype(np.int32)),
        tmax=jnp.asarray(cw["tmax"]),
        tmin=jnp.asarray(cw["tmin"]),
        srad=jnp.asarray(cw["srad"]),
        dayl=daylength(doy, lat),
        twilen=twilight_daylength(doy, lat),
        co2=jnp.asarray(cw["co2"]),
        snow=jnp.zeros(n_win),
        sw=jnp.full((n_win, nl), jnp.nan),
        eop=jnp.full(n_win, jnp.nan),
        trwup=jnp.full(n_win, jnp.nan),
    )


def _ceres_forcing(base: dict[str, Any], fc: Any) -> dict[str, Any]:
    """The maize day's forcing: the crop forcing with the soil water, ``EOP`` and ``TRWUP`` of the
    day's own modules (NaN), then ``base``."""
    fc = fc.replace(
        sw=jnp.full_like(fc.sw, jnp.nan),
        eop=jnp.full_like(fc.eop, jnp.nan),
        trwup=jnp.full_like(fc.trwup, jnp.nan),
    )
    return {"crop": fc, **base}


def _ceres_day_params(site: Any, params_crop: Any, **kw: Any) -> dict[str, Any]:
    from agrijax.models.day_dssat486 import day_params

    return day_params(site, params_crop, **kw)


def _ceres_initial_state(params: dict[str, Any], soil: dict[str, Any]) -> dict[str, Any]:
    from agrijax.models.day_dssat486 import initial_state
    from agrijax.processes.crop.ceres_maize import CeresMaizeState

    return initial_state(
        bucket=soil["bucket"],
        soil_evap=soil["soil_evap"],
        crop=CeresMaizeState.initial(params["crop"], 1),
        rootwu=soil["rootwu"],
        salb=soil["salb"],
        storage0=soil["storage0"],
    )


def _ceres_published(params_crop: Any) -> dict[str, float]:
    c = params_crop.cultivar
    return {n: float(np.asarray(getattr(c, CULTIVAR_FIELDS[n]))) for n in MAIZE.cultivar}


def _ceres_unsupported(x: Mapping[str, Any], trno: int) -> list[str]:
    from agrijax.io.dssat.native_management import unsupported_features

    return list(unsupported_features(dict(x), trno))


def _ceres_model(mesev: str) -> Any:
    return _season_model(mesev)


def _ceres_build_model(mesev: str) -> Any:
    return _build_season_model(mesev)


def _ceres_with_cultivar(params: dict[str, Any], values: Mapping[str, float]) -> dict[str, Any]:
    return with_cultivar(params, values)


#: CERES-Maize's crop part of the free run (the default of every function of this module; its functions
#: call this module's, looked up when called)
CERES_FREE_RUN = FreeRunCrop(
    record=MAIZE,
    params_type="agrijax.processes.crop.ceres_maize.CeresMaizeParams",
    reference=_ceres_reference,
    read_inp=_ceres_read_inp,
    native_cultivar=_ceres_native_cultivar,
    native_params=_ceres_native_params,
    extinction=_ceres_extinction,
    weather_forcing=_ceres_weather_forcing,
    extension=_ceres_extension,
    forcing=_ceres_forcing,
    day_params=_ceres_day_params,
    initial_state=_ceres_initial_state,
    model=_ceres_model,
    build_model=_ceres_build_model,
    published=_ceres_published,
    with_cultivar=_ceres_with_cultivar,
    unsupported=_ceres_unsupported,
    stage_output="istage",
    end_values={"HWAM": "gwad", "CWAM": "cwad", "H#AM": "g_ad"},
)
#: the crop part of this module's crop (:attr:`agrijax.crops.CropModel.free_run`)
FREE_RUN_CROP = CERES_FREE_RUN


# ------------------------------------------------------------------------ hourly weather (P16)
#: the forcing entry of the hourly weather of a day that takes P16 (``forcing.hourly``,
#: :class:`~agrijax.iface.surface.DssatHourlyWeather`)
HOURLY = "hourly"
#: the forcing entry of the weather-independent ``HMET`` inputs of that day (:func:`hourly_entry`)
HOURLY_INPUTS = "hourly_inputs"


def hourly_entry(
    geometry: Any,
    par: Any,
    tdew: Any,
    windsp: Any,
    *,
    rhum: Any = None,
    dew_source: Any = None,
) -> dict[str, Any]:
    """The ``"hourly_inputs"`` entry of a day's forcing: the weather-independent ``HMET`` geometry
    (:func:`agrijax.forcing.dssat_hourly.hourly_geometry`), the daily ``par``, ``tdew``, ``windsp``
    (the 2 m wind run ``SPAM`` reads), ``rhum`` and ``dew_source`` (:func:`~agrijax.forcing.dssat_hourly.
    dew_point_source`) of the days. The hourly weather they give is the separate entry ``"hourly"``
    (P16 ``forcing.hourly``), which :func:`reevaluate_hourly` writes."""
    return {
        "geometry": geometry,
        "par": par,
        "tdew": tdew,
        "windsp": windsp,
        "rhum": rhum,
        "dew_source": dew_source,
    }


def reevaluate_hourly(
    forcing_t: dict[str, Any], key: str = HOURLY, inputs: str = HOURLY_INPUTS
) -> dict[str, Any]:
    """``forcing_t`` (one day's forcing, any leading sample axes) with its hourly weather ``key``
    (P16 ``forcing.hourly``, :class:`~agrijax.iface.surface.DssatHourlyWeather`) recomputed by
    :func:`agrijax.forcing.dssat_hourly.dssat_hourly_weather` from the entry ``inputs``
    (:func:`hourly_entry`) and the daily ``TMAX``, ``TMIN``, ``SRAD`` of ``forcing_t["spam"]["weather"]``
    (pure JAX: the derivative with respect to the daily weather runs through ``HMET``)."""
    from agrijax.forcing.dssat_hourly import dssat_hourly_weather

    h = forcing_t[inputs]
    wx = forcing_t["spam"]["weather"]
    hw = dssat_hourly_weather(
        h["geometry"],
        wx.tmax,
        wx.tmin,
        wx.srad,
        h["par"],
        h["tdew"],
        h["windsp"],
        rhum=h["rhum"],
        dew_source=h["dew_source"],
    )
    return {**forcing_t, key: hw}
