"""The nitrogen day with the soil properties computed (``SOILDYN`` in the day, ``soilprop="computed"``),
data-free.

* the third form of the contract (:data:`~agrijax.iface.contract.dssat_day_n.N_DAY_SOILDYN_TABLE`) is
  consistent, registered, and is the second form's table with rows D3b, D9a the two registered
  ``SOILDYN`` processes and the publisher of PS2 after ``soil_om.integr``; the other forms and the
  nitrogen-off day are unchanged; the forms that need the computed soil nitrogen refuse the replay;
* the order of the rows: ``SOILDYN`` RATE first in ``SOIL`` RATE, ``SOILDYN`` INTEGR before ``WATBAL``
  and ``SoilOrg`` INTEGR (``Soil/SOIL.for:127-167``), PS2 published after ``SoilOrg`` INTEGR;
* a synthetic season compiles under the exact lag check and runs three days under
  ``AGRI_JAX_CHECK=1``;
* the lags: every RATE reader of PS1 sees yesterday's record and every INTEGR reader today's (``KG2PPM``
  of ``solutes.integr``), ``soil_dyn.som_rate`` reads yesterday's ``SomLit`` (PS2) and
  ``soil_dyn.integr`` yesterday's ``SomLitC`` (PN5); ``OC`` is formed on the ``BD``, ``DLAYR`` of the
  day before the update, ``DS`` and ``KG2PPM`` on the day's; the soil rows of the forcing are not read;
* a season where the soil changes (a residue incorporated on day 10): ``BD`` falls, ``DUL``, ``LL`` and
  ``DLAYR`` move in the residue's layers, every reader of the soil follows, the gradients are finite;
* static against computed: with the organic-matter block off (``MEINF`` not in ``RSM``) the computed day
  equals the day on the static soil's series, output for output, bit for bit;
* a mutation of each wiring choice is caught: ``SOILDYN`` INTEGR moved to RATE (the phase of ``DLAYR``)
  or after ``SoilOrg`` INTEGR (the lag of ``OC``) fails the day's lag check, and a record whose ``OC``
  uses the updated ``BD`` or whose ``DS`` uses yesterday's ``DLAYR`` fails the order checks.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import agrijax.iface.contract.dssat_day_n as dn
from agrijax.core import run
from agrijax.core.day import Day, DayLagError, Phase
from agrijax.core.process import CHECK_ENV
from agrijax.core.state import get_path
from agrijax.iface.contract.dssat_day_n import (
    N_DAY_SOIL_TABLE,
    N_DAY_SOILDYN_REF,
    N_DAY_SOILDYN_TABLE,
    SOILDYN_PS1_READERS,
    form_key,
    n_allowed_lags,
    n_day_entries,
    n_day_problems,
)
from agrijax.models.day_dssat486_n import (
    PS1_FORCING_READERS,
    day_dssat486_n,
    n_day_outputs,
    n_day_processes,
)
from agrijax.processes.soil_dyn import kg2ppm_of, layer_depths, organic_carbon

from .test_day_dssat486_n import SLOT, soil_inputs

#: the days of the synthetic season with the residue (day 10) and the urea (days 2, 41)
N_DAYS = 60
#: the paths of the two records
PS1, PS2, PN5 = "iface.soil_prop", "iface.som_mass", "iface.som_n_flux"
#: the record's layered fields
LAYERED = ("dlayr", "ds", "ll", "dul", "sat", "swcn", "bd", "kg2ppm", "oc", "poros")


def _model(order: tuple[tuple[str, tuple[str, ...]], ...] | None = None, check: bool = True) -> Any:
    day = day_dssat486_n(SLOT, soil_n="computed", soilprop="computed")
    if order is not None:
        day = Day(ref=day.ref, phases=tuple(Phase(p, e) for p, e in order), lags=day.lags, contract_slot=SLOT)
    return day.compile(
        n_day_processes(SLOT, soil_n="computed", soilprop="computed"),
        outputs=n_day_outputs(SLOT, soil_n="computed", soilprop="computed"),
        check=check,
        exact_lags=check,
    )


@pytest.fixture(scope="module")
def model() -> Any:
    return _model()


def _season(model: Any, params: Any, forcing: Any, state: Any, n: int) -> list[dict[str, Any]]:
    """The state after every entry of every day: ``[{entry: state after it}, ...]`` per day (the
    processes in the model's order, as the runtime runs them), the morning state as ``"morning"``, the
    state after the day's last entry as ``"evening"``."""
    days = []
    g = state
    for t in range(n):
        ft = jax.tree_util.tree_map(lambda x, t=t: x[t], forcing)
        snap = {"morning": g}
        for name, proc in zip(model.names, model.processes, strict=True):
            g = proc(g, params, ft)
            snap[name] = g
        snap["evening"] = g
        days.append(snap)
    return days


@pytest.fixture(scope="module")
def season(model: Any) -> tuple[Any, list[dict[str, Any]]]:
    params, forcing, state = soil_inputs(N_DAYS, residue=True, soilprop="computed")
    return params, _season(model, params, forcing, state, N_DAYS)


def _np(x: Any) -> np.ndarray:
    return np.asarray(x, np.float64)


# ------------------------------------------------------------------ the contract
def test_the_third_form_is_consistent_and_registered() -> None:
    assert n_day_problems(soil_n="computed", soilprop="computed") == []
    assert n_day_problems(soil_n="computed") == [] and n_day_problems(soil_n="replay") == []
    day = day_dssat486_n(SLOT, soil_n="computed", soilprop="computed")
    assert day.ref == N_DAY_SOILDYN_REF == "dssat-4.8.6.0+ceres_n_soildyn"
    assert form_key("computed", "computed") == "soildyn"
    assert (form_key("computed"), form_key("replay")) == ("computed", "replay")


def test_the_replayed_soil_nitrogen_and_nitrogen_off_refuse_the_computed_soil() -> None:
    with pytest.raises(ValueError, match="soil_n='computed'"):
        day_dssat486_n(SLOT, soil_n="replay", soilprop="computed")
    with pytest.raises(ValueError, match="nitrogen on"):
        day_dssat486_n(SLOT, nitrogen=False, soilprop="computed")
    with pytest.raises(ValueError, match="soilprop"):
        day_dssat486_n(SLOT, soil_n="computed", soilprop="static")


def test_the_table_is_the_second_forms_with_soildyn_and_ps2() -> None:
    swap = {"D3b": "D3bc", "D9a": "D9ac"}
    rows = [e.row for e in N_DAY_SOILDYN_TABLE]
    want = []
    for e in N_DAY_SOIL_TABLE:
        want.append(swap.get(e.row, e.row))
        if e.row == "N12":
            want.append("N12m")
    assert rows == want
    keys = {e.row: e.key for e in N_DAY_SOILDYN_TABLE}
    assert keys["D3bc"] == "soil_dyn/som_rate@dssat-4.8.6.0:faithful"
    assert keys["D9ac"] == "soil_dyn/integr@dssat-4.8.6.0:faithful"


def test_the_series_forms_are_unchanged() -> None:
    """The first two forms keep their tables, entries and lags (the third form is a table of its own);
    the series form of every function is its default."""
    assert dn.N_DAY_SOIL_TABLE is dn._FORMS["computed"].table and dn.N_DAY_TABLE is dn._FORMS["replay"].table
    for soil_n in ("replay", "computed"):
        assert n_day_entries(SLOT, soil_n=soil_n) == n_day_entries(SLOT, soil_n=soil_n, soilprop="series")
        assert n_allowed_lags(SLOT, soil_n=soil_n) == n_allowed_lags(SLOT, soil_n=soil_n, soilprop="series")
    procs = n_day_processes(SLOT, soil_n="computed")
    assert "soil_om.som_mass" not in procs
    assert procs["soil_dyn.integr"].name == "soil_dyn.integr" and not procs["soil_dyn.integr"].reads


def test_the_order_of_the_rows(model: Any) -> None:
    """SOILDYN first in SOIL RATE and INTEGR (Soil/SOIL.for:126-167), its record read by every soil
    and SPAM reader after it, PS2 published after SoilOrg INTEGR."""
    n = list(model.names)
    pos = n.index
    assert pos("soil_dyn.som_rate") < pos("soil_water.rate") < pos("soil_om.rate") < pos("solutes.rate")
    assert pos("soil_water.albedo") < pos("soil_dyn.som_rate")  # ALBEDO_avg is SOILDYN's own RATE block
    assert pos("soil_dyn.integr") < pos("soil_water.integrate") < pos("soil_om.integr")
    assert pos("soil_om.integr") < pos("soil_om.som_mass") < pos("solutes.integr")
    for r, _, _ in SOILDYN_PS1_READERS:
        assert pos(r.format(slot=SLOT)) < pos("soil_dyn.integr"), r
        assert "iface.soil_prop" in model.processes[pos(r.format(slot=SLOT))].reads, r
    assert pos("solutes.integr") > pos("soil_dyn.integr")


# ------------------------------------------------------------------ a synthetic season
def test_three_days_under_the_write_check(monkeypatch, model: Any) -> None:
    params, forcing, state = soil_inputs(3, soilprop="computed")
    monkeypatch.setenv(CHECK_ENV, "1")
    last = _season(model, params, forcing, state, 3)[-1][model.names[-1]]
    for path in (PS1, PS2, "soil_dyn"):
        assert all(np.all(np.isfinite(_np(x))) for x in jax.tree_util.tree_leaves(get_path(last, path))), path


def test_the_readers_of_rate_see_yesterdays_record_and_integr_todays(season: Any, model: Any) -> None:
    """Up to ``SOILDYN`` INTEGR, PS1 is the record of yesterday's evening (every RATE reader sees it);
    ``solutes.integr`` runs on the day's record (its ``KG2PPM``); PS2 at ``SOILDYN`` RATE and PN5
    ``somlitc`` at ``SOILDYN`` INTEGR are those of yesterday's evening."""
    _, days = season
    for t in range(1, N_DAYS):
        prev, day = days[t - 1]["evening"], days[t]
        rec0 = get_path(prev, PS1)
        before = day[_previous_entry(day, "soil_dyn.integr")]
        for f in LAYERED:
            assert np.array_equal(_np(getattr(get_path(before, PS1), f)), _np(getattr(rec0, f))), (t, f)
        at_rate = day[_previous_entry(day, "soil_dyn.som_rate")]
        assert np.array_equal(_np(get_path(at_rate, PS2).somlit), _np(get_path(prev, "soil_om.somlit")))
        assert np.array_equal(_np(get_path(before, PN5).somlitc), _np(get_path(prev, PN5).somlitc))
        today = get_path(day["soil_dyn.integr"], PS1)
        assert np.array_equal(_np(get_path(day["solutes.integr"], PS1).kg2ppm), _np(today.kg2ppm))
        assert np.array_equal(_np(get_path(day["evening"], PS1).dul), _np(today.dul))


def _previous_entry(day: dict[str, Any], entry: str) -> str:
    keys = list(day)
    return keys[keys.index(entry) - 1]


def _records(days: list[dict[str, Any]], entry: str = "soil_dyn.integr") -> dict[str, np.ndarray]:
    return {f: np.stack([_np(getattr(get_path(d[entry], PS1), f)) for d in days]) for f in LAYERED}


def _oc_mismatch(rec: dict[str, np.ndarray], somlitc: np.ndarray) -> list[int]:
    """The days whose ``OC`` is not ``SomLitC 1e-5 / (BD DLAYR) 100`` on yesterday's ``SomLitC`` and the
    ``BD``, ``DLAYR`` of yesterday's record (``SOILDYN.for:1200-1203``, before the update :1355-1361)."""
    bad = []
    for t in range(1, rec["oc"].shape[0]):
        want = organic_carbon(somlitc[t - 1][1:], rec["bd"][t - 1], rec["dlayr"][t - 1])
        if not np.array_equal(rec["oc"][t], _np(want)):
            bad.append(t)
    return bad


def _ds_mismatch(rec: dict[str, np.ndarray]) -> list[int]:
    """The days whose ``DS`` is not the running sum of the day's ``DLAYR`` or whose ``KG2PPM`` is not
    ``10 / (BD DLAYR)`` of the day's record (``SOILDYN.for:1365-1376``, after the update)."""
    bad = []
    for t in range(rec["ds"].shape[0]):
        act = rec["dlayr"][t] > 0
        ok = np.array_equal(rec["ds"][t], _np(layer_depths(rec["dlayr"][t], act)))
        ok &= np.array_equal(rec["kg2ppm"][t], _np(kg2ppm_of(rec["bd"][t], rec["dlayr"][t])))
        if not ok:
            bad.append(t)
    return bad


def _somlitc(days: list[dict[str, Any]]) -> np.ndarray:
    """``SomLitC`` of PN5 at the end of each day (what the next day's ``SOILDYN`` INTEGR reads)."""
    return np.stack([_np(get_path(d["evening"], PN5).somlitc) for d in days])


def test_oc_uses_yesterdays_carbon_on_the_record_before_the_update(season: Any) -> None:
    _, days = season
    rec = _records(days)
    som = _somlitc(days)
    assert _oc_mismatch(rec, som) == []
    moved = [t for t in range(1, N_DAYS) if not np.array_equal(rec["bd"][t], rec["bd"][t - 1])]
    assert moved, "BD must move in this season for the order check to bite"
    # the mutation: OC on the day's updated BD and DLAYR is caught
    mutated = {**rec, "oc": rec["oc"].copy()}
    for t in range(1, N_DAYS):
        mutated["oc"][t] = _np(organic_carbon(som[t - 1][1:], rec["bd"][t], rec["dlayr"][t]))
    assert _oc_mismatch(mutated, som) != []
    # and the lag: OC on the day's own carbon is caught
    lagless = {**rec, "oc": rec["oc"].copy()}
    for t in range(1, N_DAYS):
        lagless["oc"][t] = _np(organic_carbon(som[t][1:], rec["bd"][t - 1], rec["dlayr"][t - 1]))
    assert _oc_mismatch(lagless, som) != []


def test_ds_and_kg2ppm_follow_the_updated_layers(season: Any) -> None:
    _, days = season
    rec = _records(days)
    assert _ds_mismatch(rec) == []
    moved = [t for t in range(1, N_DAYS) if not np.array_equal(rec["dlayr"][t], rec["dlayr"][t - 1])]
    assert moved, "DLAYR must move in this season for the order check to bite"
    stale = np.concatenate([rec["ds"][:1], rec["ds"][:-1]])  # DS on yesterday's DLAYR
    assert _ds_mismatch({**rec, "ds": stale}) != []


def test_the_soil_changes_and_its_readers_follow(season: Any) -> None:
    """The residue of day 10 raises ``SomLit`` of the top layer: its ``BD`` falls below the baseline and
    ``DUL`` rises (the second layer's change stays inside ``SOILDYN``'s threshold in this season); the
    record is the baseline before the residue; the readers of RATE see the change the day after."""
    params, days = season
    rec = _records(days)
    sp = params["soil_dyn"]
    bd0, dul0 = _np(sp.bd_init), _np(sp.dul_init)
    assert rec["bd"][-1][0] < bd0[0] and rec["dul"][-1][0] > dul0[0]
    assert np.array_equal(rec["bd"][:10], np.broadcast_to(bd0, rec["bd"][:10].shape))
    changed = int(np.argmax(np.any(rec["bd"] != bd0, axis=1)))
    assert changed >= 10
    # the soil evaporation, XTRACT, ROOTWU and STEMP see the changed record the day after: their view is
    # PS1 of the morning, which is yesterday's INTEGR exit
    nxt = days[changed + 1]
    assert np.array_equal(_np(get_path(nxt["morning"], PS1).dul), rec["dul"][changed])
    assert not np.array_equal(rec["dul"][changed], rec["dul"][changed - 1])


def test_the_soil_rows_of_the_forcing_are_not_read(model: Any) -> None:
    """The soil forcing's row (``forcing["soil"].soil``), ``n_soil``'s ``BD`` and ``KG2PPM`` and the
    slot's series are not read by the computed day: scaling them changes no output."""
    params, forcing, state = soil_inputs(12, residue=True, soilprop="computed")
    go = jax.jit(lambda f: run(model, params, f, state))
    base = go(forcing)
    f2 = dict(forcing)
    f2["soil"] = forcing["soil"].replace(soil=jax.tree.map(lambda x: 2.0 * x, forcing["soil"].soil))
    f2["n_soil"] = forcing["n_soil"].replace(
        bd=2.0 * forcing["n_soil"].bd, kg2ppm_integr=3.0 * forcing["n_soil"].kg2ppm_integr
    )
    other = go(f2)
    for (k, a), b in zip(
        jax.tree_util.tree_leaves_with_path(base), jax.tree_util.tree_leaves(other), strict=True
    ):
        assert np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True), jax.tree_util.keystr(k)
    for e in PS1_FORCING_READERS:
        assert "iface.soil_prop" in model.processes[model.names.index(e.format(slot=SLOT))].reads


def test_static_against_computed_with_the_block_off(model: Any) -> None:
    """With ``MEINF`` outside ``RSM`` (the organic-matter block off, ``SOILDYN.for:1056``) the record
    stays the baseline (``OC`` apart: formed from ``SomLitC`` every day, read by no entry) and the computed
    day equals the day on the static soil's series, every leaf of the state after every entry of every
    day, bit for bit (the processes run one by one, as the runtime runs them: two compiled programs of
    different graphs may round differently)."""
    n = 20
    p_c, f_c, s_c = soil_inputs(n, residue=True, soilprop="computed", meinf="N")
    p_s, f_s, s_s = soil_inputs(n, residue=True)
    # the series day on the same season-start record (BD, OC of the profile): its slot hands it on,
    # and its KG2PPM series is the baseline record's (SOILDYN forms it as 10 / (BD DLAYR) in its own
    # evaluation order, :997)
    rec0 = get_path(s_c, PS1)
    s_s = {**s_s, "iface": {**s_s["iface"], "soil_prop": rec0}}
    tile = lambda x: jnp.broadcast_to(jnp.asarray(x), (n, *jnp.shape(x)))  # noqa: E731
    f_s = {**f_s, "n_soil": f_s["n_soil"].replace(bd=tile(rec0.bd), kg2ppm_integr=tile(rec0.kg2ppm))}
    static = day_dssat486_n(SLOT, soil_n="computed").compile(
        n_day_processes(SLOT, soil_n="computed"), outputs=n_day_outputs(SLOT, soil_n="computed")
    )
    d_s = _season(static, p_s, f_s, s_s, n)
    d_c = _season(model, p_c, f_c, s_c, n)

    def flat(g: Any) -> dict[str, np.ndarray]:
        out = {}
        for k, v in jax.tree_util.tree_flatten_with_path(g)[0]:
            name = jax.tree_util.keystr(k)
            if not name.startswith("['soil_dyn']") and name != "['iface']['soil_prop'].oc":
                out[name] = np.asarray(v)
        return out

    for t in range(n):
        for f in ("dlayr", "ds", "ll", "dul", "sat", "bd", "kg2ppm"):
            got = _np(getattr(get_path(d_c[t]["evening"], PS1), f))
            assert np.array_equal(got, _np(getattr(rec0, f))), (t, f)
        for entry in [e for e in static.names if e in d_c[t]]:
            a, b = flat(d_s[t][entry]), flat(d_c[t][entry])
            common = sorted(set(a) & set(b))
            assert len(common) > 100, entry
            bad = [k for k in common if not np.array_equal(a[k], b[k], equal_nan=True)]
            assert bad == [], (t, entry, bad[:5])


def test_gradients_through_the_computed_soil_are_finite(model: Any) -> None:
    """The last day's bulk density against the residue's mass: finite and non-zero (the residue moves
    ``BD`` through ``SomLit``)."""
    params, forcing, state = soil_inputs(25, residue=True, soilprop="computed")

    def last_bd(scale: Any) -> Any:
        f = dict(forcing)
        om = forcing["n_soil"].om_additions
        f["n_soil"] = forcing["n_soil"].replace(om_additions=om.replace(res_wt=om.res_wt * scale))
        out = run(model, params, f, state)
        return jnp.sum(out["soil_prop"].bd[-1])

    g = jax.grad(last_bd)(jnp.asarray(1.0))
    assert np.isfinite(float(g)) and float(g) != 0.0


# ------------------------------------------------------------------ mutations of the phase and the lag
def _moved(entry: str, *, to_phase: str, after: str | None = None) -> tuple[tuple[str, tuple[str, ...]], ...]:
    order = [(p, list(e)) for p, e in n_day_entries(SLOT, soil_n="computed", soilprop="computed")]
    for _, es in order:
        if entry in es:
            es.remove(entry)
    for p, es in order:
        if p == to_phase:
            if after is None:
                es.insert(0, entry)
            else:
                es.insert(es.index(after) + 1, entry)
    return tuple((p, tuple(es)) for p, es in order)


@pytest.mark.parametrize(
    "what,to_phase,after",
    [
        ("the record written at RATE (the phase of DLAYR)", "rate", None),
        ("SOILDYN INTEGR after SoilOrg INTEGR (the lag of OC)", "integr", "soil_om.integr"),
        (
            "SOILDYN INTEGR after WATBAL INTEGR (the day's DLAYR of the bucket)",
            "integr",
            "soil_water.integrate",
        ),
    ],
)
def test_a_moved_soildyn_integr_fails_the_lag_check(what: str, to_phase: str, after: str | None) -> None:
    with pytest.raises(DayLagError):
        _model(_moved("soil_dyn.integr", to_phase=to_phase, after=after))


def test_a_ps2_published_before_soil_om_integr_fails_the_contract() -> None:
    rows = list(N_DAY_SOILDYN_TABLE)
    i = next(k for k, e in enumerate(rows) if e.row == "N12m")
    j = next(k for k, e in enumerate(rows) if e.row == "N12")
    rows[i], rows[j] = rows[j], rows[i]
    form = dataclasses.replace(dn._FORMS["soildyn"], table=tuple(rows))
    assert dn._row_problems(form, SLOT) != []
