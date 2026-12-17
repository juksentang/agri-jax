"""``SOILDYN``'s texture estimate of a missing organic carbon (:func:`agrijax.io.dssat.native_n.soil_n_properties`)
against DSSAT-CSM v4.8.6.0.

* On the ``DSSAT48.INP`` of each of the 43 nitrogen-on treatments (``sets/sets.json`` ``maize_n``;
  ``runs_plain_on/<key>/``) with its organic carbon set missing in every layer, the estimate
  (:func:`~agrijax.io.dssat.native_n.oc_texture_estimate` on the file's ``CLAY``/``SILT``) equals the
  the soil-nitrogen season test harness's (``solutes_season_harness.read_inp_soil``, an independent reading of the same file) bit
  for bit in every layer whose texture is valid (that harness applies no texture defaults); with the
  file as written, our ``OC`` equals the harness's in every layer.
* On the soil file of each of the 43, :func:`soil_n_properties` gives the ``DSSAT48.INP`` ``OC`` of
  every layer (as the harness reads it) and ``OC(1)`` = the first ``OC1`` row of the
  ``soil_drivers`` table; the treatments whose ``OC`` the estimate fills are counted and named, and
  they are exactly those whose ``WARNING.OUT`` reports the estimate; on the dumped treatments (the dump set)
  ``OC``, ``CLAY`` and ``SILT`` equal ``SOILPROP`` at the ``SOILNI`` SEASINIT entry in every layer.
* On the two missing-``OC`` references (``SLOC`` -99 in every layer of the treatment's soil profile, a
  labelled test input), ``soil_n_properties(...)`` of the edited profile against the ``SOILNI`` SEASINIT
  ``SOILPROP`` in ``REAL*4``, every layer estimated: ``n/runs_oc_missing`` (UFGA8201 t01, a profile without texture)
  checks the default texture (``CLAY = SILT = 30``, ``SOILDYN.for:635-652``) and the estimate; its ``OC``
  equals the dumped one in every layer; ``n/runs_oc_missing/valid_texture`` (SIAZ9501 t03, soil SIAZ950001, whose
  texture is given and differs by layer) checks the estimate on a valid texture
  (``SOILDYN.for:702``): ``OC`` = the dumped ``OC`` of all 7 layers, ``CLAY`` and ``SILT`` = the dumped
  ones field by field (the estimate is symmetric in ``CLAY + SILT``; ``CLAY != SILT`` in every layer, so a
  swap shows).

Skips (``allow_skip``) without the reference data or the engine mirror ``AGRI_JAX_DSSAT`` (cluster).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from soil_om_harness import SEASINIT
from solutes_season_harness import INP_RUNS, CallDump, call_dump, read_inp_soil

from agrijax.io.dssat import read_filex, read_sol
from agrijax.io.dssat.native_management import switches, treatment_levels
from agrijax.io.dssat.native_n import (
    SoilNProperties,
    SolNColumns,
    oc_texture_estimate,
    soil_n_properties,
    soildyn_texture,
    sol_n_columns,
)
from agrijax.io.dssat.native_soil import NativeSoil, find_soil_profile, native_soil
from agrijax.port.data_layout import data_path, public_keys

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT nitrogen reference data (cluster)")

F32 = np.float32
TABLES = Path("n") / "dumps" / "tables" / "ceres_n486"
REF_TRT = Path("n") / "ref_n_on_trt"
OC_MISSING_DIR = "n/runs_oc_missing"
#: the missing-OC runs: ``(key, directory under n/runs_oc_missing, the profile's texture missing)``
OC_MISSING_RUNS = (("UFGA8201_t01", "", True), ("SIAZ9501_t03", "valid_texture", False))
#: the default texture of SOILDYN.for:635-652 (CLAY = SILT = 30 %)
DEFAULT_TEXTURE = F32(30.0)
#: the SOILNI SEASINIT OC of the valid-texture run as the missing-OC report printed it (7 layers; a check that
#: the dump read is that run's, the comparison itself is with the dump)
VALID_TEXTURE_OC = (0.9195,) * 3 + (0.6345,) * 2 + (0.7140,) * 2
#: the first line of SOILDYN's warning of an estimated organic carbon (SOILDYN.for:685-686)
OC_WARNING = "Organic C data in one or more soil"
#: the fields of a first-tier DSSAT48.INP soil row (SOILDYN.for:287-296: DS F6.0, 6X, then 15F6.0 from
#: column 13): OC, CLAY, SILT are the 7th to 9th
_ROW0, _W, _OC, _CLAY, _SILT = 12, 6, 6, 7, 8


@pytest.fixture(scope="module")
def eng() -> Path:
    e = os.environ.get("AGRI_JAX_DSSAT")
    if not e or not (Path(e) / "example_data" / "Maize").is_dir():
        pytest.skip("AGRI_JAX_DSSAT (the DSSAT-CSM v4.8.6.0 mirror) not set")
    return Path(e)


@pytest.fixture(scope="module")
def sets(data_dir: Path) -> dict[str, Any]:
    p = data_dir / "n" / "sets" / "sets.json"
    if not p.is_file():
        pytest.skip(f"no {p}")
    s = public_keys(data_dir, json.loads(p.read_text()))
    assert len(s["maize_n"]) == 43 and set(s["maize_n_dumps"]) <= set(s["maize_n"])
    return s


def _inp(data_dir: Path, key: str) -> Path:
    p = data_path(data_dir, INP_RUNS) / key / "DSSAT48.INP"
    assert p.is_file(), p
    return p


def _first_tier(path: Path) -> tuple[list[str], list[int]]:
    """The lines of ``path`` and the indices of its first-tier soil rows (read as ``read_inp_soil`` does)."""
    lines = path.read_text(encoding="latin-1").splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("*SOIL "))
    rows: list[int] = []
    last = None
    for k in range(i + 4, len(lines)):
        d = lines[k][0:6].strip()
        v = F32(d) if d else F32(0.0)
        if last is not None and v < last:
            break
        rows.append(k)
        last = v
    return lines, rows


def _field(line: str, n: int) -> np.float32:
    t = line.ljust(_ROW0 + 15 * _W)[_ROW0 + n * _W : _ROW0 + (n + 1) * _W].strip()
    return F32(t) if t else F32(0.0)


def _built(data_dir: Path, eng: Path, key: str) -> tuple[SolNColumns, NativeSoil, SoilNProperties]:
    exp, t = key.split("_t")
    x = read_filex(data_dir / "n" / "exp" / "n_on" / exp / f"{exp}.MZX")
    fl = x["FIELDS"][int(treatment_levels(x, int(t))["FL"])]
    prof = find_soil_profile(
        str(fl["ID_SOIL"]).strip(), [eng / "example_data" / "Maize", eng / "example_data" / "Soil"]
    )
    soil = native_soil(prof, switches(x, int(t)).mesol)
    cols = sol_n_columns(prof)
    return cols, soil, soil_n_properties(cols, soil)


def test_estimate_equals_the_harness_on_the_nitrogen_on_set(
    data_dir: Path, sets: dict[str, Any], tmp_path: Path
) -> None:
    bad: list[str] = []
    n_layers = n_invalid = 0
    for key in sets["maize_n"]:
        path = _inp(data_dir, key)
        lines, rows = _first_tier(path)
        oc = np.asarray([_field(lines[k], _OC) for k in rows], F32)
        clay = np.asarray([_field(lines[k], _CLAY) for k in rows], F32)
        silt = np.asarray([_field(lines[k], _SILT) for k in rows], F32)
        # the file as written: our reading of OC (estimate where below 1e-3) = the harness's
        ref = read_inp_soil(path)["OC"]
        c, s = soildyn_texture(clay, silt)
        if not np.array_equal(oc_texture_estimate(oc, c, s), ref):
            bad.append(f"{key}: OC {oc_texture_estimate(oc, c, s)} vs {ref}")
        # OC missing in every layer: the estimate on the same float32 CLAY/SILT
        edit = list(lines)
        a, b = _ROW0 + _OC * _W, _ROW0 + (_OC + 1) * _W
        for k in rows:
            ln = edit[k].ljust(b)
            edit[k] = ln[:a] + "   -99" + ln[b:]
        p = tmp_path / key / "DSSAT48.INP"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(edit) + "\n", encoding="latin-1")
        theirs = read_inp_soil(p)["OC"]
        assert theirs.size == len(rows), key
        valid = (c == clay) & (s == silt)  # the texture defaults leave a valid texture unchanged
        n_layers += int(valid.sum())
        n_invalid += int((~valid).sum())
        ours = oc_texture_estimate(np.full(len(rows), F32(-99.0)), c, s)
        if not np.array_equal(ours[valid], theirs[valid]):
            bad.append(f"{key}: estimate {ours[valid]} vs harness {theirs[valid]}")
    print(
        f"texture estimate: {n_layers} layers of {len(sets['maize_n'])} treatments bit for bit, {n_invalid} with an invalid texture"
    )
    assert n_layers > 0
    assert not bad, "\n".join(bad[:40])


def test_soil_n_properties_on_the_nitrogen_on_set(data_dir: Path, eng: Path, sets: dict[str, Any]) -> None:
    bad: list[str] = []
    filled: dict[str, list[int]] = {}
    for key in sets["maize_n"]:
        _, _, q = _built(data_dir, eng, key)
        ref = read_inp_soil(_inp(data_dir, key))
        if q.nl != ref["OC"].size or not np.array_equal(q.oc, ref["OC"]):
            bad.append(f"{key}: OC {q.oc} vs DSSAT48.INP {ref['OC']}")
        z = np.load(data_dir / TABLES / f"{key}_soil_drivers.npz", allow_pickle=False)
        if q.oc[0] != F32(z["v.OC1"][0]):
            bad.append(f"{key}: OC(1) {q.oc[0]} vs OC1 {z['v.OC1'][0]}")
        if q.oc_estimated.any():
            filled[key] = [int(i) + 1 for i in np.nonzero(q.oc_estimated)[0]]
        warning = data_dir / REF_TRT / key / "WARNING.OUT"
        assert warning.is_file(), warning
        warned = OC_WARNING in warning.read_text(encoding="latin-1")
        if warned != bool(q.oc_estimated.any()):
            bad.append(f"{key}: WARNING.OUT estimate {warned}, ours {q.oc_estimated}")
    for key in sets["maize_n_dumps"]:
        _, _, q = _built(data_dir, eng, key)
        s = call_dump(data_dir, "SOILNI", key)
        assert s is not None, key
        (j,) = s.calls(SEASINIT)
        nl = int(s["in.SOILPROP%NLAYR"][j]) if s.has("in.SOILPROP%NLAYR") else q.nl
        assert nl == q.nl, key
        for name, ours in (("OC", q.oc), ("CLAY", q.clay), ("SILT", q.silt)):
            want = np.asarray(s[f"in.SOILPROP%{name}"][j], F32)[:nl]
            if not np.array_equal(ours, want):
                bad.append(f"{key}: SEASINIT SOILPROP%{name} {want} vs ours {ours}")
    print(
        f"OC estimated on {len(filled)} of {len(sets['maize_n'])} nitrogen-on treatments"
        + (": " + ", ".join(f"{k} layers {v}" for k, v in filled.items()) if filled else "")
    )
    assert not bad, "\n".join(bad[:40])


@pytest.mark.parametrize(
    ("run", "sub", "texture_missing"), OC_MISSING_RUNS, ids=[r[0] for r in OC_MISSING_RUNS]
)
def test_missing_oc_edited_profile(
    data_dir: Path, eng: Path, run: str, sub: str, texture_missing: bool
) -> None:
    root = data_path(data_dir, OC_MISSING_DIR) / sub if sub else data_path(data_dir, OC_MISSING_DIR)
    man_p = root / "soil" / "manifest.json"
    dump_p = root / "dumps" / "cases" / "SOILNI" / f"{run}.npz"
    if not (man_p.is_file() and dump_p.is_file()):
        pytest.skip(f"no missing-OC reference under {root}")
    man = json.loads(man_p.read_text())
    sid = str(man["soil_id"]).strip().upper()
    prof = read_sol(root / "soil" / man["file"], dssat_spans=True)[sid]
    cols = sol_n_columns(prof)
    assert np.all(cols.oc == F32(-99.0)), cols.oc  # the edit: SLOC missing in every layer
    dman = json.loads((root / "dumps" / "manifest.json").read_text())
    assert dman["run"] == run and bool(dman["texture_missing"]) is texture_missing, dman
    exp, t = run.split("_t")
    staged = sorted((root / "exp").rglob(f"{exp}.MZX")) if (root / "exp").is_dir() else []
    x = read_filex(staged[0] if staged else eng / "example_data" / "Maize" / f"{exp}.MZX")
    soil = native_soil(prof, switches(x, int(t)).mesol)
    q = soil_n_properties(cols, soil)
    s = CallDump(dump_p)
    (j,) = s.calls(SEASINIT)
    want = {n: np.asarray(s[f"in.SOILPROP%{n}"][j], F32)[: q.nl] for n in ("OC", "CLAY", "SILT")}
    assert q.oc_estimated.all(), q.oc_estimated
    assert np.array_equal(q.oc, want["OC"]), (q.oc, want["OC"])
    assert np.array_equal(q.clay, want["CLAY"]), (q.clay, want["CLAY"])
    assert np.array_equal(q.silt, want["SILT"]), (q.silt, want["SILT"])
    if texture_missing:  # the default texture in every layer
        assert np.all(q.clay == DEFAULT_TEXTURE) and np.all(q.silt == DEFAULT_TEXTURE), (q.clay, q.silt)
    else:  # the profile's texture, differing between clay and silt in every layer
        assert q.nl == len(VALID_TEXTURE_OC), q.nl
        assert np.allclose(want["OC"], VALID_TEXTURE_OC, rtol=0, atol=5e-5), want["OC"]
        assert np.all(q.clay != q.silt) and np.all(q.clay != DEFAULT_TEXTURE), (q.clay, q.silt)
        assert len(set(q.oc.tolist())) > 1, q.oc  # the estimate differs by layer
    print(f"missing-OC reference {run}: {q.nl} layers estimated, OC {q.oc}, CLAY {q.clay}, SILT {q.silt}")
