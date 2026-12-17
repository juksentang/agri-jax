"""The soil-nitrogen inputs (:func:`agrijax.sites.soil_n_inputs.soil_n_inputs`,
:mod:`agrijax.io.dssat.native_n`) against the DSSAT-CSM v4.8.6.0 reference with nitrogen on.

* On the dump set, against the per-call cases of the instrumented reference (``n/dumps/tables/ceres_n486/cases``):
  the ``Fert_Place`` exit of every RATE call (``FERTDATA % ADDSNO3/ADDSNH4/ADDUREA``,
  ``ADDOXU/ADDOXH4/ADDOXN3``, ``UNINCO``, ``FERTYPE``, ``FERTDAY``) to REAL*4; the ``SoilNi_init``
  exit ``NO3``/``NH4`` (our concentration with ``SoilNi_init``'s floor) and its ``SOILPROP``
  ``PH``/``CEC``/``ADCOEF``/``DMOD``/``BD``; the initial residue and the residue chemistry the
  ``SoilOrg_init`` call reads (fields listed in :data:`SOILORG_INIT_FIELDS`, the values of
  ``RESCH048.SDA`` parsed here), and the constants of ``SoilOrg``'s own ``IPSOIL`` call; the urea
  window and ``LFD10`` of every ``SoilNi`` RATE call (``IUON``, the flush where the day of year equals
  ``IUOF``, ``LFD10``, after the fertiliser block) and the ``FERTDATA`` it reads.
* On all 43 nitrogen-on treatments: the daily ``FERTDATA`` the ``SoilNi`` RATE call reads (the instrumented tables ``soil_drivers``) to
  REAL*4; the ``UNINCO`` days (``sets/uninco_days.json``: from the first AP001 / AP003 application in
  BRPI0202 and UFGA8201, never in the other five FileX); the initial ``NO3``/``NH4`` of every printed
  layer against the day-0 row of the one-treatment ``SoilNi.OUT`` (``ref_n_on_trt``) within one print
  unit; every season shorter than 365 days (the urea flush compares the day of year only).
* ``NIEFF = UIEFF = NRL50 = 0`` in the engine's ``FERCH048.SDA`` for every material of the nitrogen-on set.
* Every coefficient of the nitrogen inputs cites a line of the DSSAT-CSM v4.8.6.0 source that holds
  its value, in the cited routine (source tree ``AGRI_JAX_DSSAT_SRC``, default
  ``$AGRI_JAX_DATA/n/dssat486_src``).

Data: ``$AGRI_JAX_DATA/n`` and the engine mirror ``AGRI_JAX_DSSAT``; skipped without them.
"""

from __future__ import annotations

import functools
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agrijax.core.coefficients import iter_coefficients
from agrijax.io.dssat import read_filex
from agrijax.io.dssat.native_management import switches, treatment_levels
from agrijax.io.dssat.native_n import (
    DSSAT_N_INPUT,
    initial_residue,
    ipsoil,
    read_fertilizer_materials,
    read_residue_table,
    soil_n_properties,
    sol_n_columns,
)
from agrijax.io.dssat.native_soil import find_soil_profile, native_soil
from agrijax.sites.soil_n_inputs import DSSAT_FERT_PLACE, soil_n_inputs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_dssat_native_coefficients_source import _code, _lines, _numbers, _unit_at

from agrijax.port.data_layout import data_path, public_keys

F = np.float32
CASES = Path("dumps/tables/ceres_n486/cases")
TABLES = Path("dumps/tables/ceres_n486")
#: the initial residue and residue chemistry of the SoilOrg_init exit compared here (out.<name>)
SOILORG_INIT_FIELDS = (
    "ICRT", "ICNOD", "ICRES", "ICREN", "ICREP", "ICRIP", "ICRID",
    "AM", "EXTFAC", "WATFAC", "PRCEL", "PRCHO", "PRLIG", "RCN", "RCP", "SCN", "SCP",
)  # fmt: skip
#: the constants of SoilOrg's own IPSOIL call (SoilOrg.for:244), its SEASINIT exit
SOILORG_FIELDS = (
    "DMINR",
    "DSNC",
    "PRCEL",
    "PRCHO",
    "PRLIG",
    "AM",
    "EXTFAC",
    "WATFAC",
    "RDCHO",
    "RDCEL",
    "RDLIG",
)
UNINCO_FILEX = ("BRPI0202", "UFGA8201")


# ------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def nd(data_dir: Path) -> Path:
    d = data_dir / "n"
    if not (d / "sets" / "sets.json").is_file():
        pytest.skip(f"no nitrogen reference data under {d}")
    return d


@pytest.fixture(scope="module")
def eng() -> Path:
    e = os.environ.get("AGRI_JAX_DSSAT")
    if not e or not (Path(e) / "example_data" / "Maize").is_dir():
        pytest.skip("AGRI_JAX_DSSAT (the DSSAT-CSM v4.8.6.0 mirror) not set")
    return Path(e)


@pytest.fixture(scope="module")
def sets(nd: Path) -> dict[str, Any]:
    return public_keys(nd.parent, json.loads((nd / "sets" / "sets.json").read_text()))


def _std(eng: Path, name: str) -> Path:
    for p in (eng / "source" / "Data" / "StandardData" / name, eng / "bin" / "StandardData" / name):
        if p.is_file():
            return p
    raise FileNotFoundError(name)


def _drivers(nd: Path, key: str) -> dict[str, np.ndarray]:
    z = np.load(nd / TABLES / f"{key}_soil_drivers.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


@functools.lru_cache(maxsize=64)
def _built(nd: Path, eng: Path, key: str) -> dict[str, Any]:
    exp, t = key.split("_t")
    trno = int(t)
    fx = nd / "exp" / "n_on" / exp / f"{exp}.MZX"
    x = read_filex(fx)
    fl = x["FIELDS"][int(treatment_levels(x, trno)["FL"])]
    prof = find_soil_profile(
        str(fl["ID_SOIL"]).strip(), [eng / "example_data" / "Maize", eng / "example_data" / "Soil"]
    )
    soil = native_soil(prof, switches(x, trno).mesol)
    days = [int(d) for d in _drivers(nd, key)["date"]]
    ini, add = soil_n_inputs(
        fx, trno, prof, soil, days=days, fertilizer_file=_std(eng, "FERCH048.SDA"), dtype=np.float32
    )
    a = {k: np.asarray(getattr(add, k)) for k in add.__dataclass_fields__}
    i = {k: np.asarray(getattr(ini, k)) for k in ini.__dataclass_fields__}
    return {"x": x, "trno": trno, "prof": prof, "soil": soil, "days": days, "ini": i, "add": a}


def _case(nd: Path, routine: str, key: str) -> dict[str, np.ndarray]:
    z = np.load(nd / CASES / routine / f"{key}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def _rate_rows(c: dict[str, np.ndarray], dyn_key: str) -> np.ndarray:
    return np.nonzero(c[dyn_key] == 3)[0]


# ------------------------------------------------------------------------------ dump set: Fert_Place
def test_fert_place_exit_on_dn(nd: Path, eng: Path, sets: dict[str, Any]) -> None:
    for key in sets["maize_n_dumps"]:
        b = _built(nd, eng, key)
        c = _case(nd, "FERT_PLACE", key)
        rows = _rate_rows(c, "out.DYNAMIC")
        pos = {d: i for i, d in enumerate(b["days"])}
        idx = np.asarray([pos[int(d)] for d in c["out.YRDOY"][rows]])
        add = b["add"]
        for ours, theirs in (
            ("add_no3", "ADDSNO3"), ("add_nh4", "ADDSNH4"), ("add_urea", "ADDUREA"),
            ("add_oxu", "ADDOXU"), ("add_oxh4", "ADDOXH4"), ("add_oxn3", "ADDOXN3"),
            ("uninco", "UNINCO"), ("fertype", "FERTYPE"),
        ):  # fmt: skip
            ref = c[f"out.FERTDATA%{theirs}"][rows]
            assert np.array_equal(add[ours][idx], ref.astype(add[ours].dtype)), (key, theirs)
        fday = c["out.FERTDATA%FERTDAY"][rows] == c["out.YRDOY"][rows]
        assert np.array_equal(add["fert_day"][idx], fday), key
        assert fday.any() or key == "IBWA8301_t01", key


# ------------------------------------------------------------------------ dump set: SoilNi_init, SoilOrg_init
def test_soilni_init_on_dn(nd: Path, eng: Path, sets: dict[str, Any]) -> None:
    for key in sets["maize_n_dumps"]:
        b = _built(nd, eng, key)
        c = _case(nd, "SOILNI_INIT", key)
        nl = int(c["in.SOILPROP%NLAYR"][0])
        assert nl == b["soil"].nl, key
        floor = F(1e-6)  # SoilNi_init.for:127-128, DSSAT's floor at initialisation; applied here to compare
        for ours, theirs in (("no3_init", "NO3"), ("nh4_init", "NH4")):
            v = np.maximum(b["ini"][ours][:nl], floor)
            assert np.array_equal(v, c[f"out.{theirs}"][0, :nl]), (key, theirs, v, c[f"out.{theirs}"][0, :nl])
        for ours, theirs in (("ph", "PH"), ("cec", "CEC"), ("adcoef", "ADCOEF")):
            assert np.array_equal(b["ini"][ours][:nl], c[f"in.SOILPROP%{theirs}"][0, :nl]), (key, theirs)
        q = soil_n_properties(sol_n_columns(b["prof"]), b["soil"])
        assert q.dmod == c["in.SOILPROP%DMOD"][0], key
        assert np.array_equal(q.bd, c["in.SOILPROP%BD"][0, :nl]), key


def test_soilorg_init_on_dn(nd: Path, eng: Path, sets: dict[str, Any]) -> None:
    table = read_residue_table(_std(eng, "RESCH048.SDA"))
    seen = 0
    for key in sets["maize_n_dumps"]:
        b = _built(nd, eng, key)
        c = _case(nd, "SOILORG_INIT", key)
        r = initial_residue(b["x"], b["trno"])
        assert c["out.PREV_CROP"][0].decode() == r.prev_crop, key
        chem = ipsoil(table, crop=r.prev_crop)
        ours = {
            "ICRT": r.icrt, "ICNOD": r.icnod, "ICRES": r.icres, "ICREN": r.icren, "ICREP": r.icrep,
            "ICRIP": r.icrip, "ICRID": r.icrid, "AM": chem.am, "EXTFAC": chem.extfac, "WATFAC": chem.watfac,
            "PRCEL": chem.prcel, "PRCHO": chem.prcho, "PRLIG": chem.prlig, "RCN": chem.rcn, "RCP": chem.rcp,
            "SCN": chem.scn, "SCP": chem.scp,
        }  # fmt: skip
        for name in SOILORG_INIT_FIELDS:
            assert ours[name] == c[f"out.{name}"][0], (key, name, ours[name], c[f"out.{name}"][0])
        seen += int(r.icres > 0)
        s = _case(nd, "SOILORG", key)
        i = int(np.nonzero(s["in.CONTROL%DYNAMIC"] == 2)[0][0])
        crop = ipsoil(table, crop=s["in.CONTROL%CROP"][i].decode())
        for name in SOILORG_FIELDS:
            assert getattr(crop, name.lower()) == s[f"out.{name}"][i], (key, name)
    assert seen  # BRPI0202 t01 and others carry an initial residue


# ------------------------------------------------------------------------------ dump set: SoilNi RATE
def test_urea_window_and_lfd10_on_dn(nd: Path, eng: Path, sets: dict[str, Any]) -> None:
    flushes = 0
    for key in sets["maize_n_dumps"]:
        b = _built(nd, eng, key)
        c = _case(nd, "SOILNI", key)
        rows = _rate_rows(c, "in.CONTROL%DYNAMIC")
        yd = c["in.CONTROL%YRDOY"][rows]
        pos = {d: i for i, d in enumerate(b["days"])}
        idx = np.asarray([pos[int(d)] for d in yd])
        add = b["add"]
        assert np.array_equal(add["iuon"][idx], c["out.IUON"][rows]), key
        assert np.array_equal(add["urea_flush"][idx], (yd % 1000) == c["out.IUOF"][rows]), key
        assert np.array_equal(add["lfd10"][idx], c["out.LFD10"][rows]), key
        for ours, theirs in (("add_no3", "ADDSNO3"), ("add_urea", "ADDUREA"), ("uninco", "UNINCO")):
            ref = c[f"in.FERTDATA%{theirs}"][rows]
            assert np.array_equal(add[ours][idx], ref.astype(add[ours].dtype)), (key, theirs)
        flushes += int(add["urea_flush"].sum())
    assert flushes  # urea treatments flush in the dump set


# ------------------------------------------------------------------------------ all of the nitrogen-on set
def _day0(path: Path) -> dict[str, tuple[float, float]]:
    """``{column: (value, print unit)}`` of the first data row (DAS 0) of ``SoilNi.OUT``."""
    lines = path.read_text(errors="replace").splitlines()
    h = next(i for i, ln in enumerate(lines) if ln.startswith("@YEAR"))
    names = lines[h][1:].split()
    vals = lines[h + 1].split()
    assert len(names) == len(vals) and vals[2] == "0", path
    out = {}
    for n, v in zip(names, vals, strict=True):
        unit = 10.0 ** -len(v.split(".")[1]) if "." in v else 1.0
        out[n] = (float(v), unit)
    return out


def test_all_nitrogen_on_treatments(nd: Path, eng: Path, sets: dict[str, Any]) -> None:
    days_json = json.loads(data_path(nd.parent, "n/sets/uninco_days.json").read_text())
    assert len(sets["maize_n"]) == 43
    for key in sets["maize_n"]:
        b = _built(nd, eng, key)
        add, days = b["add"], b["days"]
        assert len(days) < 365, key
        d = _drivers(nd, key)
        assert [int(v) for v in d["date"]] == days and (d["n_calls"] == 1).all(), key
        for ours, theirs in (
            ("add_no3", "ADDSNO3"), ("add_nh4", "ADDSNH4"), ("add_urea", "ADDUREA"),
            ("add_oxu", "ADDOXU"), ("add_oxh4", "ADDOXH4"), ("add_oxn3", "ADDOXN3"),
            ("uninco", "UNINCO"), ("fertype", "FERTYPE"),
        ):  # fmt: skip
            ref = d[f"v.FERTDATA%{theirs}"]
            assert np.array_equal(add[ours], ref.astype(add[ours].dtype)), (key, theirs)
        u = days_json["uninco"][key]
        on = np.nonzero(add["uninco"])[0]
        first = days[int(on[0])] if on.size else None
        assert (first, int(on.size)) == (u["first_day"], u["days"]), (key, u)
        assert (first is not None) == (key.split("_t")[0] in UNINCO_FILEX), key
        row = _day0(nd / "ref_n_on_trt" / key / "SoilNi.OUT")
        nl = b["soil"].nl
        k = 0
        for li in range(nl):
            for ours, col in (("no3_init", f"NI{li + 1}D"), ("nh4_init", f"NH{li + 1}D")):
                if col not in row:
                    continue
                v, unit = row[col]
                ppm = max(float(b["ini"][ours][li]), 1e-6)
                assert abs(ppm - v) <= unit * (1 + 1e-6), (key, col, ppm, v)
                k += 1
        assert k >= 2, key


def test_nitrogen_on_materials_have_no_inhibitor(nd: Path, eng: Path, sets: dict[str, Any]) -> None:
    m = read_fertilizer_materials(_std(eng, "FERCH048.SDA"))
    used: set[int] = set()
    for key in sets["maize_n"]:
        exp, t = key.split("_t")
        x = read_filex(nd / "exp" / "n_on" / exp / f"{exp}.MZX")
        mf = int(treatment_levels(x, int(t)).get("MF", 0) or 0)
        if mf:
            used |= {int(str(r["FMCD"])[2:5]) for r in x["FERTILIZERS (INORGANIC)"][mf]["rows"]}
    assert used == {1, 4, 5, 27}, used
    for k in sorted(used):
        assert (m[k].nieff, m[k].uieff, m[k].nrl50) == (0, 0, 0), k


# ------------------------------------------------------------------------------ citations
def _source() -> Path:
    s = os.environ.get("AGRI_JAX_DSSAT_SRC")
    if s:
        return Path(s)
    d = os.environ.get("AGRI_JAX_DATA")
    return Path(d) / "n" / "dssat486_src" if d else Path("/nonexistent")


CITES = [
    (f"{type(tree).__name__}.{p}", v, f.metadata["provenance"])
    for tree in (DSSAT_N_INPUT, DSSAT_FERT_PLACE)
    for p, f, v in iter_coefficients(tree)
]


@pytest.mark.parametrize(("name", "value", "prov"), CITES, ids=[c[0] for c in CITES])
def test_cited_line_holds_the_value(name: str, value: float, prov) -> None:
    path = _source() / prov.file
    if not path.is_file():
        pytest.skip(f"{path} not found (AGRI_JAX_DSSAT_SRC)")
    assert prov.ref_version == "dssat-4.8.6.0" and prov.routine and not prov.statement, name
    lines = _lines(path)
    unit = _unit_at(lines, prov.line)
    assert unit == prov.routine.upper(), (name, unit)
    assert abs(float(value)) in _numbers(_code(lines, prov.line)), (name, value, prov.file, prov.line)
