"""The link: the soil-nitrogen inputs of the nitrogen day's producer
(:func:`agrijax.sites.soil_n_inputs.soil_n_inputs` on the FileX, the soil file and ``FERCH048.SDA``) are
the records the inorganic soil nitrogen was validated on, on all 43 nitrogen-on treatments.

the soil-nitrogen season test (``test_solutes_season_dssat.py``) drives ``solutes`` with records filled from the reference
(:mod:`solutes_season_harness`: the initial ``NO3``/``NH4``, ``PH``, ``CEC``, ``ADCOEF``, ``OC`` of the run's
``DSSAT48.INP``, the daily ``FERTDATA`` of the soil-driver table and the urea switches built from it).
Here the producer's records replace them:

* ``SoilNInitial`` field by field equal to the ``DSSAT48.INP`` record (REAL*4);
  ``SoilNInitial.oc[0]`` equal to the first row's ``OC1`` of the soil-driver table and, on the dump set, to
  ``SOILPROP % OC(1)`` of the dumped ``SoilNi`` SEASINIT entry;
* ``SoilNAdditions``: ``add_no3``, ``add_nh4``, ``add_urea``, ``add_ox*`` to REAL*4 (bit for bit in
  float32), ``fert_day``, ``iuon``, ``urea_flush``, ``lfd10``, ``uninco``, ``fertype`` exactly; every
  application of the FileX with nitrogen (``FAMN > 0``) is a fertiliser day;
* the soil-nitrogen season test driven by the producer's records equals the soil-nitrogen season test driven by the reference's, every state field of
  every day bit for bit.

Skips (``allow_skip``) without the reference data or the engine mirror ``AGRI_JAX_DSSAT`` (cluster).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest
from solutes_season_harness import (
    DUMPED,
    N_ON_SET,
    N_SETS,
    SEASINIT,
    call_dump,
    inp_initial,
    load_tables,
    run_season,
    season_inputs,
)

from agrijax.port.data_layout import data_path, public_keys

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT nitrogen reference data (cluster)")

F32 = np.float32
NL = 20
#: the additions compared to REAL*4 and those compared exactly
REAL4 = ("add_no3", "add_nh4", "add_urea", "add_oxu", "add_oxh4", "add_oxn3")
EXACT = ("fert_day", "iuon", "urea_flush", "lfd10", "uninco", "fertype")


@pytest.fixture(scope="module")
def eng() -> Path:
    e = os.environ.get("AGRI_JAX_DSSAT")
    if not e or not (Path(e) / "example_data" / "Maize").is_dir():
        pytest.skip("AGRI_JAX_DSSAT (the DSSAT-CSM v4.8.6.0 mirror) not set")
    return Path(e)


@pytest.fixture(scope="module")
def n_on_keys(data_dir: Path) -> list[str]:
    p = data_dir / N_SETS / "sets.json"
    if not p.is_file():
        pytest.skip(f"no {p}")
    keys = list(public_keys(data_dir, json.loads(p.read_text()))[N_ON_SET])
    assert len(keys) == 43
    return keys


def _producer(data_dir: Path, eng: Path, key: str, days: list[int]) -> tuple[Any, Any, Any]:
    """The producer's ``(SoilNInitial, SoilNAdditions)`` in float32, the FileX tree, the treatment and
    the profile's layer count."""
    import jax.numpy as jnp

    from agrijax.io.dssat import read_filex
    from agrijax.io.dssat.native_management import switches, treatment_levels
    from agrijax.io.dssat.native_soil import find_soil_profile, native_soil
    from agrijax.sites.soil_n_inputs import soil_n_inputs

    exp, t = key.split("_t")
    trno = int(t)
    fx = data_dir / "n" / "exp" / "n_on" / exp / f"{exp}.MZX"
    x = read_filex(fx)
    fl = x["FIELDS"][int(treatment_levels(x, trno)["FL"])]
    prof = find_soil_profile(
        str(fl["ID_SOIL"]).strip(), [eng / "example_data" / "Maize", eng / "example_data" / "Soil"]
    )
    soil = native_soil(prof, switches(x, trno).mesol)
    std = eng / "source" / "Data" / "StandardData" / "FERCH048.SDA"
    ini, add = soil_n_inputs(fx, trno, prof, soil, days=days, fertilizer_file=std, dtype=jnp.float32)
    return ini, add, (x, trno, int(soil.nl))


def _applications_with_n(x: Any, trno: int) -> list[dict[str, Any]]:
    """The FileX rows of the treatment's fertiliser applications with nitrogen (``FAMN > 0``)."""
    from agrijax.io.dssat.native_management import treatment_levels

    mf = int(treatment_levels(x, trno).get("MF", 0) or 0)
    rows = (x.get("FERTILIZERS (INORGANIC)", {}) or {}).get(mf, []) if mf else []
    if isinstance(rows, dict):
        rows = [rows]
    return [r for r in rows if float(r.get("FAMN", 0) or 0) > 0]


def _application_days(x: Any, trno: int, days: list[int]) -> list[int]:
    """The simulation days (``YYYYDDD``) of the treatment's applications with nitrogen: ``FERTI = R`` (every
    nitrogen-on treatment), ``FDATE`` a FileX date read with ``Y4K_DOY`` against the first weather day
    (``YRDOY == FDAY(I)``, Management/Fert_Place.for:341-343; ``Y4K_DOY``, Utilities/DATES.for)."""
    from agrijax.io.dssat.native_n import fertilizer_option
    from agrijax.io.dssat.observed import y4k_date

    apps = _applications_with_n(x, trno)
    if not apps:
        return []
    assert fertilizer_option(x, trno) == "R", f"treatment {trno}: FERTI {fertilizer_option(x, trno)}"
    out = []
    for a in apps:
        d = y4k_date(int(float(a["FDATE"])), first_weather=days[0])
        out.append(d.year * 1000 + d.timetuple().tm_yday)
    return out


def test_the_producer_is_the_reference_filled_record(data_dir: Path, eng: Path, n_on_keys: list[str]) -> None:
    bad: list[str] = []
    n_fert = 0
    for key in n_on_keys:
        t = load_tables(data_dir, key)
        assert t is not None, key
        days = [int(d) for d in t["soil_drivers"]["date"]]
        ini, add, (x, trno, nl) = _producer(data_dir, eng, key, days)
        out = data_path(data_dir, "n/runs_plain_on") / key / "DSSAT48.INP"
        ref_ini = inp_initial(out, NL)
        # the profile's layers; below NLAYR the reference record holds SOILPROP's fill (-99 for PH,
        # CEC), which no SoilNi statement reads (the soil-nitrogen season test runs below are equal bit for bit)
        for f in ("no3_init", "nh4_init", "ph", "cec", "adcoef", "oc"):
            g, w = np.asarray(getattr(ini, f), F32)[:nl], np.asarray(getattr(ref_ini, f), F32)[:nl]
            if not np.array_equal(g, w):
                bad.append(f"{key} SoilNInitial.{f}: {g[:4]} vs {w[:4]}")
        oc1 = F32(np.asarray(t["soil_drivers"]["OC1"]).reshape(-1)[0])
        if F32(np.asarray(ini.oc)[0]) != oc1:
            bad.append(f"{key} OC(1) {np.asarray(ini.oc)[0]} vs soil_drivers OC1 {oc1}")
        ref = season_inputs(t, ref_ini).forcing.additions
        for f in (*REAL4, *EXACT):
            g, w = np.asarray(getattr(add, f)), np.asarray(getattr(ref, f))
            if f in REAL4:
                g, w = g.astype(F32), w.astype(F32)
            if not np.array_equal(g, w.astype(g.dtype)):
                bad.append(f"{key} SoilNAdditions.{f}: {int((g != w).sum())} values differ")
        fd = np.asarray(add.fert_day).astype(bool)
        n_fert += int(fd.sum())
        for day in _application_days(x, trno, days):
            if day not in days or not fd[days.index(day)]:
                bad.append(f"{key}: an application with N on {day}, not a fertiliser day of the season")
    print(f"the link: {len(n_on_keys)} treatments, {n_fert} fertiliser days")
    assert not bad, f"{len(bad)} differences:\n" + "\n".join(bad[:60])


def test_oc1_is_the_dumped_seasinit_oc(data_dir: Path, eng: Path) -> None:
    n = 0
    for key in DUMPED:
        s = call_dump(data_dir, "SOILNI", key)
        t = load_tables(data_dir, key)
        if s is None or t is None:
            continue
        ini, _, _ = _producer(data_dir, eng, key, [int(d) for d in t["soil_drivers"]["date"]])
        (j0,) = s.calls(SEASINIT)[:1]
        assert F32(np.asarray(ini.oc)[0]) == F32(np.asarray(s["in.SOILPROP%OC"][int(j0)])[0]), key
        n += 1
    if not n:
        pytest.skip("no SoilNi dumps")


def test_the_season_on_the_producers_records(data_dir: Path, eng: Path, n_on_keys: list[str]) -> None:
    bad: list[str] = []
    for key in n_on_keys:
        t = load_tables(data_dir, key)
        assert t is not None, key
        days = [int(d) for d in t["soil_drivers"]["date"]]
        ini, add, _ = _producer(data_dir, eng, key, days)
        ref = season_inputs(t, inp_initial(data_path(data_dir, "n/runs_plain_on") / key / "DSSAT48.INP", NL))
        ours = season_inputs(t, ini)
        ours = ours._replace(forcing=ours.forcing.replace(additions=add))
        a, b = run_season(ref), run_season(ours)
        for (pa, la), lb in zip(
            jax.tree_util.tree_flatten_with_path(a)[0], jax.tree_util.tree_leaves(b), strict=True
        ):
            if np.asarray(la).tobytes() != np.asarray(lb).tobytes():
                bad.append(f"{key} {jax.tree_util.keystr(pa)}")
                break
    assert not bad, f"{len(bad)} treatments differ:\n" + "\n".join(bad)
