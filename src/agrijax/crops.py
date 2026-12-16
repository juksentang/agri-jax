"""The crop models the DSSAT facade runs, selected by the experiment's crop: one record per crop.

::

    from agrijax.crops import CROPS, crop, crop_of_filex

    c = crop_of_filex("UFGA8201.MZX")   # the record of the FileX's crop (by its extension)
    c.code, c.model, c.cul               # "MZ", "MZCER048", "MZCER048.CUL"
    crop("SB")                           # UnsupportedCropError: lists the supported crops

A :class:`CropModel` holds what the facade (:mod:`agrijax.dssat`, :func:`agrijax.calibrate`,
:mod:`agrijax.facade_export`) needs to know about a crop: DSSAT's names for it (crop code, model,
genotype files, FileX extensions, example directory), the cultivar coefficients it varies and
calibrates, its stage table (the codes and names of the implementation's stage output, with the
emergence, anthesis and maturity rows), its C4 switch, and where its implementation lives (the
module of its rejection tables, its calibration adapter, its assembled day model, the day simulator
the calibration fits through, the crop part of its free run). The facade reads all of them through
the record of the experiment, season or run at hand (:func:`record_of`); the values of
those modules are not copied here: the bounds of the cultivar coefficients are declared once in the
calibration adapter, the nitrogen-effect table once in the rejection-table module.

DSSAT names an experiment file ``<name>.<CR>X`` with ``CR`` the crop code, so the extension gives
the crop even when Agri-JAX does not implement it; such a crop is refused with the list of the
supported ones. :data:`CROPS` holds the implemented crops: CERES-Maize (DSSAT-CSM v4.8.6 ``MZCER048``).
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

__all__ = [
    "CROPS",
    "MAIZE",
    "CropModel",
    "Stage",
    "UnsupportedCropError",
    "crop",
    "crop_of_filex",
    "free_run_part",
    "record_of",
]


class UnsupportedCropError(ValueError):
    """The crop (a crop code or the crop of a FileX) is not one Agri-JAX implements."""


class Stage(NamedTuple):
    """One row of a crop's stage table: a code of the implementation's stage output, the stage's name
    (the crop is in it from that code's first day to the next code's), and the ``Summary.OUT`` date
    whose value is the first day of the stage (``"EDAT"``, ``"ADAT"``, ``"MDAT"``; ``""`` for none)."""

    code: int
    name: str
    first: str = ""


@dataclass(frozen=True)
class CropModel:
    """One crop model of the DSSAT facade (module docstring)."""

    #: DSSAT crop code (FileX ``*CULTIVARS`` ``CR``, ``Summary.OUT`` ``CR``)
    code: str
    #: DSSAT's name of the crop (run header ``MODEL : <model> - <name>``)
    name: str
    #: DSSAT's model name (run header, ``Summary.OUT`` ``MODEL``)
    model: str
    #: stem of the genotype files ``.CUL`` / ``.ECO`` / ``.SPE`` (not always ``model``: DSSAT's
    #: CROPGRO soybean reads ``SBGRO048.*`` under the model ``CRGRO048``)
    genotype: str
    #: the implementation that runs (for messages)
    implementation: str
    #: the FileX extensions of the crop (upper case, with the dot)
    filex: tuple[str, ...]
    #: the ``example_data`` subdirectory of DSSAT's example experiments of the crop
    examples: str
    #: the cultivar coefficients the facade varies and calibrates (names and column order of the ``.CUL``)
    cultivar: tuple[str, ...]
    #: the stage codes of the implementation's stage output on the first day of anthesis (silking)
    #: and of maturity
    stages: tuple[int, int]
    #: module of the crop's rejection tables: ``OUT_OF_SCOPE`` (experiments refused as a whole, with
    #: the reason), ``NITROGEN_STRESS`` (DSSAT's yield change with nitrogen on, per treatment) and
    #: ``NITROGEN_DATES_DIFFER`` (treatments whose stage dates change with nitrogen on)
    scope: str
    #: module of the calibration adapter (the bounds, units and sources of the cultivar coefficients;
    #: :attr:`adapter`): ``DEFAULT``, ``DERIVATIVE_FREE``, ``space(names=None)`` and
    #: ``gradient_plan(report, treatments=None, *, allow_gradient=())``, which the fit and the gradient
    #: entry points read through the record
    calibration: str
    #: module of the assembled day model (:attr:`day_model`; the facade's soil-evaporation choices read
    #: its ``SOIL_EVAPORATION_KEYS``, the free run builds the day through :attr:`free_run`)
    day: str
    #: module of the day simulator the calibration fits through (its ``DaySimulator``):
    #: :func:`agrijax.calibrate` builds it from the record (:attr:`day_simulator`)
    simulator: str
    #: the stages of the implementation's stage output in season order, the first row the stage the
    #: crop is in on the morning of the first simulated day; the ``ADAT`` / ``MDAT`` rows are
    #: :attr:`stages`
    stage_table: tuple[Stage, ...]
    #: the crop takes the C4 curve of ``SPAM``'s ``TRATIO`` (``TRANS.for:241-250``); ``False``: C3
    c4: bool
    #: module of the crop part of the free run (its ``FREE_RUN_CROP``,
    #: :class:`agrijax.sites.dssat_free_run.FreeRunCrop`: what the free-run inputs of a treatment
    #: take from the crop model)
    free_run: str
    #: the values of the facade's ``nitrogen=`` the crop offers (:data:`agrijax.facade_nitrogen.NITROGEN`):
    #: ``"off"`` always; ``"ceres"`` where the day with nitrogen on is implemented
    nitrogen: tuple[str, ...] = ("off",)

    def __post_init__(self) -> None:
        codes = [s.code for s in self.stage_table]
        if len(set(codes)) != len(codes):
            raise ValueError(f"{self.code}: stage codes repeat in the stage table {codes}")
        firsts = [s.first for s in self.stage_table if s.first]
        if len(set(firsts)) != len(firsts):
            raise ValueError(f"{self.code}: a date names two stages in the stage table {firsts}")
        if self.stages != (self.stage("ADAT"), self.stage("MDAT")):
            raise ValueError(
                f"{self.code}: stages {self.stages} are not the ADAT / MDAT rows of the stage table"
            )

    @property
    def cul(self) -> str:
        """File name of the cultivar file (``MZCER048.CUL``)."""
        return f"{self.genotype}.CUL"

    @property
    def eco(self) -> str:
        """File name of the ecotype file."""
        return f"{self.genotype}.ECO"

    @property
    def spe(self) -> str:
        """File name of the species file."""
        return f"{self.genotype}.SPE"

    def _table(self, name: str) -> Any:
        """The ``scope`` module's ``name``, read when asked (so a replaced table is the one read)."""
        return getattr(importlib.import_module(self.scope), name)

    @property
    def out_of_scope(self) -> Mapping[str, str]:
        """Experiments refused as a whole: ``{name: reason}``."""
        return self._table("OUT_OF_SCOPE")

    @property
    def nitrogen_effect(self) -> Mapping[str, float]:
        """DSSAT's relative yield change with nitrogen on, per treatment (``EXP_tNN``)."""
        return self._table("NITROGEN_STRESS")

    @property
    def nitrogen_dates_differ(self) -> frozenset[str]:
        """Treatments (``EXP_tNN``) whose stage dates change with nitrogen on."""
        return self._table("NITROGEN_DATES_DIFFER")

    @property
    def day_simulator(self) -> Any:
        """The ``simulator`` module's ``DaySimulator`` (read when asked, as the tables)."""
        return importlib.import_module(self.simulator).DaySimulator

    @property
    def stage_names(self) -> dict[int, str]:
        """``{code: name}`` of the stage table, in season order."""
        return {s.code: s.name for s in self.stage_table}

    @property
    def first_stage(self) -> int:
        """The stage code of the morning of the first simulated day (the stage table's first row)."""
        return self.stage_table[0].code

    def stage(self, first: str) -> int:
        """The code of the stage whose first day is the date ``first`` (``"EDAT"``, ``"ADAT"``,
        ``"MDAT"``); ``KeyError`` when no stage starts on it."""
        for s in self.stage_table:
            if s.first == first:
                return s.code
        raise KeyError(f"{self.code}: no stage of the stage table starts on {first!r}")

    @property
    def adapter(self) -> Any:
        """The ``calibration`` module (the adapter protocol: ``DEFAULT``, ``DERIVATIVE_FREE``,
        ``space``, ``gradient_plan``), read when asked."""
        return importlib.import_module(self.calibration)

    @property
    def derivative_free(self) -> tuple[str, ...]:
        """The coefficients the calibration adapter calibrates derivative-free by default (its
        ``DERIVATIVE_FREE``): their gradients are experimental."""
        return tuple(self.adapter.DERIVATIVE_FREE)

    @property
    def readout(self) -> Any:
        """The ``simulator`` module: the season readout (``Entry``, ``E_DATE``, ``CROP_END``,
        ``entry_values`` ...) and the ``DaySimulator``."""
        return importlib.import_module(self.simulator)

    @property
    def day_model(self) -> Any:
        """The ``day`` module (the assembled day: its slot, entries and soil-evaporation keys)."""
        return importlib.import_module(self.day)

    @property
    def free_run_crop(self) -> Any:
        """The ``free_run`` module's ``FREE_RUN_CROP`` (read when asked)."""
        return importlib.import_module(self.free_run).FREE_RUN_CROP

    def describe(self) -> str:
        """``MZ Maize (CERES-Maize, .MZX)``."""
        return f"{self.code} {self.name} ({self.implementation}, {', '.join(self.filex)})"


#: CERES-Maize of DSSAT-CSM v4.8.6 (``MZCER048``). Cultivar coefficients: ``Genotype/MZCER048.CUL``
#: (``IPVAR.for`` case ``MZCER``); stage codes: the ``ISTAGE`` output, silking 4 and maturity 10
#: (:data:`agrijax.calib.ceres.ISTAGE_SILKING_OUT`, :data:`~agrijax.calib.ceres.ISTAGE_MATURITY_OUT`);
#: the stage table: the ``ISTAGE`` codes of ``MZ_PHENOL.for`` (INTEGR block comments,
#: :mod:`agrijax.processes.crop.ceres_maize.constants`), 7 the stage before sowing, emergence (``EDAT``)
#: the first day of stage 1; C4 (``TRANS.for:241-250`` lists ``MZ``); nitrogen on: the CERES soil nitrogen
#: and CERES-Maize's plant nitrogen (:mod:`agrijax.facade_nitrogen`)
MAIZE = CropModel(
    code="MZ",
    name="Maize",
    model="MZCER048",
    genotype="MZCER048",
    implementation="CERES-Maize",
    filex=(".MZX",),
    examples="Maize",
    cultivar=("P1", "P2", "P5", "G2", "G3", "PHINT"),
    stages=(4, 10),
    scope="agrijax.calib.workflow",
    calibration="agrijax.calib.ceres",
    day="agrijax.models.day_dssat486",
    simulator="agrijax.calib.dssat_day",
    stage_table=(
        Stage(7, "before sowing / sowing day"),
        Stage(8, "sowing to germination"),
        Stage(9, "germination to emergence"),
        Stage(1, "emergence to end of juvenile", "EDAT"),
        Stage(2, "end of juvenile to tassel initiation"),
        Stage(3, "tassel initiation to silking"),
        Stage(4, "silking to beginning of grain fill", "ADAT"),
        Stage(5, "effective grain filling"),
        Stage(6, "end of grain fill to maturity"),
        Stage(10, "after maturity", "MDAT"),
    ),
    c4=True,
    free_run="agrijax.sites.dssat_free_run",
    nitrogen=("off", "ceres"),
)

#: the implemented crops by crop code, in lookup order
CROPS: dict[str, CropModel] = {MAIZE.code: MAIZE}


def _supported() -> str:
    return "supported crops: " + "; ".join(c.describe() for c in CROPS.values())


def crop(code: str) -> CropModel:
    """The record of the crop code ``code`` (case-insensitive); :class:`UnsupportedCropError` when
    Agri-JAX does not implement it."""
    c = CROPS.get(str(code).strip().upper())
    if c is None:
        raise UnsupportedCropError(f"crop {code!r} is not supported; {_supported()}")
    return c


def crop_of_filex(path: str | os.PathLike[str]) -> CropModel:
    """The record of the crop of a FileX (by its extension ``.<CR>X``); :class:`UnsupportedCropError`
    when the crop is not implemented or the name is not a DSSAT experiment file's."""
    p = Path(path)
    ext = p.suffix.upper()
    for c in CROPS.values():
        if ext in c.filex:
            return c
    if len(ext) == len(".MZX") and ext.endswith("X"):
        raise UnsupportedCropError(f"{p.name}: crop {ext[1:3]} ({ext}) is not supported; {_supported()}")
    raise UnsupportedCropError(
        f"{p.name}: not a DSSAT experiment file (.<crop code>X, e.g. .MZX); {_supported()}"
    )


def record_of(obj: Any) -> CropModel:
    """The crop record of a run, season, scenario set or experiment: its ``record`` (the free-run
    inputs) or ``crop``; the maize record for an object that names none."""
    for name in ("record", "crop"):
        rec = getattr(obj, name, None)
        if isinstance(rec, CropModel):
            return rec
    return MAIZE


def free_run_part(obj: Any) -> Any:
    """The crop part of free-run inputs (their ``part``,
    :class:`agrijax.sites.dssat_free_run.FreeRunCrop`); for an object without one, its crop record's
    :attr:`CropModel.free_run_crop`."""
    part = getattr(obj, "part", None)
    return part if part is not None else record_of(obj).free_run_crop
