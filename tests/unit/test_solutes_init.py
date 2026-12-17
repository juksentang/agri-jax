"""``SoilNi`` SEASINIT (``agrijax.processes.solutes.init``) and the carried state of ``SoilNi``.

* ``SoilNi_init`` equals a transcription of ``S/Inorganic_N/SoilNi_init.for:110-136`` (``TFNITY`` from
  the SEASINIT ``ST``, the ``1e-6`` floors, ppm to kg ha-1), ``SWEF`` of ``SOILNI.for:292``,
  ``NCHECK_inorg``'s zero floors and the nitrogen they add; padded layers hold nothing;
* the entry writes exactly what it declares (``AGRI_JAX_CHECK=1``) in both precisions, on the
  SEASINIT ``KG2PPM = 10 / (BD DLAYR)`` it forms itself and ``ST = 0`` (``TFNITY = 0``); the P19/PN7
  records of the first day are ``SNO3``/``SNH4`` and ``SNO3 KG2PPM``, and the carried ``kg2ppm`` is
  PN7's;
* the carried set: the keys of :data:`~agrijax.processes.solutes.state.SOILNI_CARRIED` are exactly
  the read-before-write ``SAVE`` names of the reference's index (a fixture of it below, per routine:
  ``SOILNI`` of its 118 ``SAVE`` names, ``Denit_Ceres``, ``nox_pulse``), and every ``field:`` entry
  names a field of :class:`~agrijax.processes.solutes.state.SolutesState`.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.core.process import CHECK_ENV
from agrijax.iface.nitrogen import SoilNInitial
from agrijax.processes.solutes.init import (
    ncheck_inorg,
    soilni_init,
    soilni_init_layers,
    solutes_initial,
    swef_initial,
)
from agrijax.processes.solutes.state import SOILNI_CARRIED, SolutesParams, SolutesState

pytestmark = pytest.mark.allow_skip(
    reason="the float64 cases need jax_enable_x64 (skipped in the float32 tier)"
)

X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="float64 needs x64")

#: fixture of the reference's index (``port_index/soil_n.json``, ``saved_vars`` with
#: ``read_before_assigned``): the SAVE names a call reads before it writes them, per routine
INDEX_READ_BEFORE_WRITE: dict[str, tuple[str, ...]] = {
    "SOILNI": (
        "ALGFIX", "BD1", "CIMMOBN", "CLEACH", "CMINERN", "CN2ONITRIF", "CNETMINRN", "CNITRIFY", "CNOFLUX",
        "CNOX", "CNTILEDR", "CNUPTAKE", "CUMFNRO", "CUMSUMFERT", "DD0", "DLTSNH4", "DLTSNO3", "DLTUREA",
        "IUOF", "IUON", "LFD10", "N2ONITRIF", "N2O_DATA", "NITRIF", "NOFLUX", "OXLAYR", "PN2ONITRIF",
        "SNH4", "SNO3", "SWEF", "TFNITY", "TIMMOBN", "TMINERN", "TNH4", "TNH4NO3", "TNITRIFY", "TNO3",
        "TNOFLUXD", "TNOM", "TOTAML", "TOTFLOODN", "TUREA", "UREA", "WTNUP", "XMIN",
    ),
    "DENIT_CERES": ("CN2", "CN2ODENIT", "DENITRIF", "DLAG", "N2FLUX", "N2ODENIT", "NDAYS_WET", "TN2D", "TN2ODENITD"),
    "NOX_PULSE": ("MPTR", "NPH", "NPL", "NPM", "NPPT", "PFLAG", "PH", "PL", "PM"),
    "NFLUX": (),
    "SOILNI_INIT": (),
    "DAYCENT_DIFFUSIVITY": (),
    "NCHECK_INORG": (),
}  # fmt: skip
#: the size of SoilNi's blanket SAVE in the index (SOILNI.for:80)
INDEX_SOILNI_SAVE_COUNT = 118


def _soil(n: int = 8, nl: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    act = np.arange(n) < nl
    dlayr = np.where(act, rng.choice([5.0, 10.0, 15.0, 30.0], n), 0.0)
    bd = np.where(act, rng.uniform(1.1, 1.6, n), 0.0)
    kg2ppm = np.where(act, 10.0 / np.where(act, bd * dlayr, 1.0), 0.0)
    st = np.where(act, rng.uniform(-2.0, 25.0, n), 0.0)
    no3 = np.where(act, rng.choice([0.0, 1e-8, 0.5, 12.3], n), 0.0)
    nh4 = np.where(act, rng.choice([0.0, 1e-8, 0.4, 3.1], n), 0.0)
    return act, dlayr, kg2ppm, st, no3, nh4


def _transcription(no3, nh4, kg2ppm, st, nlayr):
    out = {k: np.zeros_like(no3) for k in ("sno3", "snh4", "tfnity")}
    for L in range(nlayr):
        out["tfnity"][L] = 0.0 if st[L] < 5.0 else 0.0009766 * st[L] * st[L]
        n3, n4 = max(no3[L], 1e-6), max(nh4[L], 1e-6)
        out["sno3"][L] = n3 / kg2ppm[L]
        out["snh4"][L] = n4 / kg2ppm[L]
    return out


@X64
def test_init_equals_the_transcription() -> None:
    for seed in range(20):
        act, dlayr, kg2ppm, st, no3, nh4 = _soil(seed=seed)
        nl = int(act.sum())
        got = soilni_init_layers(
            jnp.asarray(no3), jnp.asarray(nh4), jnp.asarray(kg2ppm), jnp.asarray(st), act
        )
        want = _transcription(no3, nh4, kg2ppm, st, nl)
        for k, v in want.items():
            np.testing.assert_allclose(np.asarray(getattr(got, k)), v, rtol=1e-14, atol=0.0)
        assert np.all(np.asarray(got.urea) == 0.0)
        np.testing.assert_allclose(
            float(swef_initial(dlayr[0])), 0.9 - 0.00038 * (dlayr[0] - 30.0) ** 2, rtol=1e-14
        )


def test_ncheck_floors_and_gain() -> None:
    out = ncheck_inorg(jnp.array([1.0, -0.5, 0.0]), jnp.array([-1e-7, 2.0, 0.0]), jnp.array([0.0, 0.0, -3.0]))
    np.testing.assert_array_equal(np.asarray(out.sno3), [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(np.asarray(out.snh4), [0.0, 2.0, 0.0])
    np.testing.assert_array_equal(np.asarray(out.urea), [0.0, 0.0, 0.0])
    assert float(out.gain) == pytest.approx(3.5000001, rel=1e-6)


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=X64)])
def test_entry_writes_and_records(dtype, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CHECK_ENV, "1")
    act, dlayr, _, _, no3, nh4 = _soil()
    a = lambda x: jnp.asarray(x, dtype)  # noqa: E731
    params = SolutesParams(
        initial=SoilNInitial(no3_init=a(no3), nh4_init=a(nh4), ph=a(np.full(8, 6.5)), cec=a(np.full(8, 10.0)),
                             adcoef=a(np.zeros(8)), oc=a(np.where(act, 1.2, 0.0)))
    )  # fmt: skip
    bd = np.where(act, 1.35, 0.0)
    kg2ppm = np.where(act, 10.0 / np.where(act, bd * dlayr, 1.0), 0.0)
    s = solutes_initial(params, a(dlayr), bd=a(bd), dtype=dtype)
    assert s.sno3.dtype == dtype and s.swef.dtype == dtype and s.kg2ppm.dtype == dtype
    np.testing.assert_allclose(np.asarray(s.kg2ppm), kg2ppm, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(s.kg2ppm), np.asarray(s.soil_n_conc.kg2ppm))
    assert not np.any(np.asarray(s.tfnity))
    np.testing.assert_array_equal(np.asarray(s.soil_n.no3), np.asarray(s.sno3))
    np.testing.assert_allclose(np.asarray(s.soil_n_conc.no3_ppm), np.asarray(s.sno3) * kg2ppm, rtol=1e-6)
    assert np.all(np.asarray(s.sno3)[~act] == 0.0) and np.all(np.asarray(s.tfnity)[~act] == 0.0)
    assert int(s.pflag) == 0 and np.all(np.asarray(s.pulse_h) == 1.0)
    # the oxidation layer: OXLT = 0.5 - 0.1 OC(1), the top layer's pools on it, BD1 = BD(1)
    oxlt = 0.5 - 0.1 * 1.2
    fac = 1.0 / (1.35 * oxlt * 0.1)
    np.testing.assert_allclose(float(s.oxlt), oxlt, rtol=1e-6)
    np.testing.assert_allclose(float(s.oxn3), float(s.sno3[0]) * kg2ppm[0] / fac, rtol=1e-5)
    assert float(s.bd1) == pytest.approx(1.35) and float(s.oc1) == pytest.approx(1.2)
    assert float(s.oxph) == pytest.approx(6.5) and float(s.algact) == pytest.approx(0.1)
    assert float(s.oxni) == pytest.approx(0.05) and float(s.totaml) == 0.0 and bool(s.daily_calc)
    # the process' own write check (AGRI_JAX_CHECK=1)
    day = type("Day", (), {"dlayr": a(dlayr), "bd": a(bd)})()
    soilni_init(SolutesState.zeros(8, 1, dtype), params, day)


def test_carried_set_matches_the_index() -> None:
    assert len(INDEX_READ_BEFORE_WRITE["SOILNI"]) < INDEX_SOILNI_SAVE_COUNT
    for routine, names in INDEX_READ_BEFORE_WRITE.items():
        assert set(SOILNI_CARRIED.get(routine, {})) == set(names), routine
    assert set(SOILNI_CARRIED) <= set(INDEX_READ_BEFORE_WRITE)
    fields = {f.name for f in dataclasses.fields(SolutesState)}
    for routine, entries in SOILNI_CARRIED.items():
        for name, where in entries.items():
            assert where.strip(), (routine, name)
            if where.startswith("field: "):
                f = where[len("field: ") :].split(" ")[0]
                assert f in fields, (routine, name, f)
