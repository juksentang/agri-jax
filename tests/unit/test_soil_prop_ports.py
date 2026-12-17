"""The soil-property record PS1 (``iface.soil_prop``) on the DSSAT days, no data.

* The record classes are defined in ``iface/soil_prop.py``; ``soil_dyn.state`` exports the same
  objects.
* PS1 is a port of the maize day: one producer (the soil-dynamics slot's INTEGR
  row, ``soil_dyn.integr``), written by that one entry only, its RATE-phase reader (the bucket's RATE)
  covered by a lag row.
* The compiled maize day passes ``Day.check`` with ``exact_lags=True``, the owner and write-phase
  checks, whatever the form of its soil (the form is the forcing's, not the day's: one compiled day
  runs both).
* The bucket's forcing keeps its RATE-phase soil row and no longer holds an end-of-day thickness; the
  bucket and the ledger read the thickness from PS1.
"""

from __future__ import annotations

import dataclasses
import inspect

from agrijax.iface import soil_prop as soil_prop_mod
from agrijax.iface.contract import DSSAT_DAY_LAGS, DSSAT_DAY_TABLE, DSSAT_PORTS
from agrijax.models.day_dssat486 import SLOT, day_dssat486, day_outputs, day_processes
from agrijax.processes.soil_dyn import state as soil_dyn_state
from agrijax.processes.soil_water.bucket import BucketForcing, watbal

PS1_FIELDS = ("dlayr", "ds", "ll", "dul", "sat", "swcn", "bd", "kg2ppm", "oc", "poros", "cn", "swcon")


def test_the_record_classes_live_in_the_interface_module() -> None:
    for name in ("SoilProperties", "SomMass"):
        cls = getattr(soil_prop_mod, name)
        assert cls.__module__ == "agrijax.iface.soil_prop", name
        assert getattr(soil_dyn_state, name) is cls, name
    assert tuple(f.name for f in dataclasses.fields(soil_prop_mod.SoilProperties)) == PS1_FIELDS


def test_ps1_has_one_producer_and_one_lagged_reader() -> None:
    spec = DSSAT_PORTS["PS1"]
    assert spec.path == "iface.soil_prop" and spec.record is soil_prop_mod.SoilProperties
    assert tuple(n for n, _ in spec.fields) == PS1_FIELDS
    assert spec.producers == ("soil_dyn.integr",)
    assert tuple(w for w, _ in spec.writers) == ("soil_dyn.integr",)
    lags = [lag for lag in DSSAT_DAY_LAGS if lag.path == "iface.soil_prop"]
    assert [lag.reader for lag in lags] == ["soil_water.rate"]


def test_the_day_carries_the_slot_rows_in_land_for_order() -> None:
    for table in (DSSAT_DAY_TABLE,):
        names = [(e.phase, e.entry) for e in table]
        rate = [n for p, n in names if p == "rate"]
        integr = [n for p, n in names if p == "integr"]
        # SOIL RATE: SOILDYN, then WATBAL; SOIL INTEGR: SOILDYN, then WATBAL (SOIL.for:127-143)
        assert rate.index("soil_dyn.som_rate") < rate.index("soil_water.rate")
        assert integr.index("soil_dyn.integr") < integr.index("soil_water.integrate")
        writers = [e for e in table if "PS1" in e.ports_out]
        assert [e.entry for e in writers] == ["soil_dyn.integr"]


def test_the_compiled_day_checks_with_exact_lags() -> None:
    day = day_dssat486(SLOT)
    model = day.compile(day_processes(SLOT), outputs=day_outputs(SLOT), check=True, exact_lags=True)
    report = day.check(model, exact_lags=True)
    used = {lag.pair for lag in day.lags if any(lag.covers(r, p) for r, p in report.used)}
    assert ("soil_water.rate", "iface.soil_prop") in used
    assert day.owner_problems(model) == [] and day.write_phase_problems(model) == []
    writers = [p.name for p in model.processes if any(w.startswith("iface.soil_prop") for w in p.writes)]
    assert writers == ["soil_dyn.integr"]


def test_the_bucket_reads_the_soil_from_the_record() -> None:
    names = {f.name for f in dataclasses.fields(BucketForcing)}
    assert "soil" in names and "dlayr_end" not in names
    for fn in (watbal.bucket_rate, watbal.bucket_integrate, watbal.bucket_storage):
        src = inspect.getsource(getattr(fn, "fn", fn))
        assert "forcing_t.soil" not in src and "dlayr_end" not in src, fn
    procs = day_processes(SLOT)
    # the bucket's own names, bound to PS1 by the day (``soil_prop`` -> ``iface.soil_prop``)
    assert any(r.endswith("soil_prop") for r in procs["soil_water.rate"].reads)
    assert any(r.endswith("soil_prop.dlayr") for r in procs["soil_water.integrate"].reads)
    assert "iface.soil_prop.dlayr" in procs["ledger.close"].reads
