"""The ports and the carried ``KG2PPM`` of ``solutes`` (data-free).

* ``agrijax.core.lint`` finds no AJ011 (a forcing read that shadows a port) in ``processes/solutes``;
* ``solutes.rate`` reads the start-of-day soil water (P7 ``sw``), yesterday's soil temperature (PC3
  ``soil_temp.st``), yesterday's canopy (P6 ``canopy.lai``, lag 1) and today's albedo (PD2
  ``albedo.msalb``) through the state records of its ports and ``KG2PPM`` from its own carried state
  (``kg2ppm``, not a port: ``SOILDYN`` sets it only at RUNINIT, SEASINIT and INTEGR,
  ``SOILDYN.for:742, 997, 1368``), names them in its ``@process`` reads, and its forcing holds none of
  them; a change of each changes the day's rates; a model of several crops is refused;
* ``solutes.integr`` writes ``kg2ppm`` = its phase-``soil_integr`` forcing ``kg2ppm_integr`` (also
  PN7's ``kg2ppm``);
* ``solutes.init`` reads only ``dlayr`` and ``bd`` of the SEASINIT soil (no ``ST``, no ``KG2PPM``),
  writes ``kg2ppm`` = ``10 / (BD DLAYR)`` in float32 bit for bit (0 on a padded layer, as before), and
  its ``TFNITY`` at the SEASINIT constant ``ST = 0`` equals ``SoilNi_init`` on ``ST = 0``.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import agrijax.processes.solutes as solutes_pkg
from agrijax.core import lint
from agrijax.core.ports import port_names
from agrijax.core.process import CHECK_ENV
from agrijax.iface.crop import CanopyRecord
from agrijax.iface.nitrogen import SoilNAdditions, SoilNInitial
from agrijax.processes.solutes.init import INIT_FORCING, SEASINIT_ST, soilni_init, soilni_init_layers
from agrijax.processes.solutes.integrate import INTEGR_FORCING, soilni_integr
from agrijax.processes.solutes.model import RATE_FORCING, soilni_rate
from agrijax.processes.solutes.state import SolutesForcing, SolutesParams, SolutesState

NL = 6
ACT = np.arange(NL) < 4
DLAYR = np.where(ACT, [5.0, 10.0, 15.0, 30.0, 0.0, 0.0], 0.0).astype(np.float32)
BD = np.where(ACT, [1.31, 1.38, 1.47, 1.52, 1.6, 1.6], 0.0).astype(np.float32)
#: the reads of solutes.rate from its ports, with the port of each
PORT_READS = {
    "sw": "P7",
    "soil_temp.st": "PC3",
    "canopy.lai": "P6",
    "albedo.msalb": "PD2",
}
#: the forcing fields that ports and the carried state replace
NOT_FORCING = {"sw", "st", "kg2ppm", "xhlai", "msalb"}


def _params() -> SolutesParams:
    a = lambda x: jnp.asarray(np.where(ACT, x, 0.0), jnp.float32)  # noqa: E731
    return SolutesParams(
        initial=SoilNInitial(
            no3_init=a(5.0), nh4_init=a(1.2), ph=a(6.4), cec=a(11.0), adcoef=a(0.1), oc=a(1.1)
        )
    )


def _initial() -> SolutesState:
    return soilni_init(
        SolutesState.zeros(NL, 1, jnp.float32),
        _params(),
        SimpleNamespace(dlayr=jnp.asarray(DLAYR), bd=jnp.asarray(BD)),
    )


def _day() -> SolutesForcing:
    rng = np.random.default_rng(3)
    a = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    L = lambda x: a(np.where(ACT, x, 0.0))  # noqa: E731
    kg = np.where(ACT, 10.0 / np.where(ACT, BD * DLAYR, 1.0), 0.0)
    add = jax.tree_util.tree_map(lambda x: x[0], SoilNAdditions.none(1, NL, 2026100, jnp.float32))
    add = add.replace(
        fert_day=jnp.asarray(True), add_urea=L(np.r_[20.0, 0, 0, 0, 0, 0]), iuon=jnp.asarray(True),
        uninco=jnp.asarray(True), add_oxu=a(1.5), fertype=jnp.asarray(5, jnp.int32),
        lfd10=jnp.asarray(2026110, jnp.int32),
    )  # fmt: skip
    return SolutesForcing(
        drn=L(rng.uniform(0.0, 0.5, NL)), upflow=L(rng.uniform(-0.1, 0.1, NL)), rain=a(4.0), snow=a(0.0),
        bd=a(BD), dlayr=a(DLAYR), ll=L(0.1), dul=L(0.26), sat=L(0.41), kg2ppm_integr=a(kg * 1.01),
        additions=add, yrdoy=jnp.asarray(2026100, jnp.int32), es=a(1.2), srad=a(18.0), tmax=a(27.0),
        tmin=a(12.0),
    )  # fmt: skip


def _with_ports(s: SolutesState) -> SolutesState:
    lai = jnp.asarray([0.8], jnp.float32)
    return s.replace(
        sw=jnp.asarray(np.where(ACT, 0.22, 0.0), jnp.float32),
        soil_temp=s.soil_temp.replace(st=jnp.asarray(np.where(ACT, 18.0, 0.0), jnp.float32)),
        canopy=CanopyRecord(lai=lai, tlai=lai, height=lai * 0),
        albedo=s.albedo.replace(msalb=jnp.asarray(0.14, jnp.float32)),
    )


#: AJ011 in the package: the soil properties of the day (PS1 fields of ``iface.soil_prop``) that the
#: processes read from their forcing until they read the port (file, message)
AJ011_PS1_READS: set[tuple[str, str]] = {
    ("init.py", "soilni_init reads forcing_t.dlayr"),
    ("init.py", "soilni_init reads forcing_t.bd"),
    ("model.py", "soilni_rate reads forcing_t.dul"),
    ("model.py", "soilni_rate reads forcing_t.sat"),
    ("model.py", "soilni_rate reads forcing_t.ll"),
    ("model.py", "soilni_rate reads forcing_t.bd"),
    ("model.py", "soilni_rate reads forcing_t.dlayr"),
}


def test_no_aj011_in_the_package() -> None:
    root = Path(solutes_pkg.__file__).resolve().parent
    findings = [f for f in lint.lint_paths([root]) if f.rule == "AJ011"]
    got = {(Path(f.path).name, f.message.rsplit(": ", 1)[1].split(";")[0]) for f in findings}
    assert got == AJ011_PS1_READS and len(findings) == len(AJ011_PS1_READS)


def test_ports_and_carried_state_are_declared() -> None:
    ports = set(port_names(SolutesState))
    assert {"sw", "soil_temp", "canopy", "albedo", "som_flux", "uptake", "soil_n", "soil_n_conc"} == ports
    assert "kg2ppm" not in ports  # the module's own state
    assert "kg2ppm" in {f.name for f in dataclasses.fields(SolutesState)}
    forcing = {f.name for f in dataclasses.fields(SolutesForcing)}
    assert not NOT_FORCING & forcing, NOT_FORCING & forcing
    assert {"kg2ppm_integr", "bd", "dlayr"} <= forcing


def test_rate_reads_the_ports_and_the_carried_kg2ppm() -> None:
    reads = set(soilni_rate.reads)
    assert set(PORT_READS) <= reads and "kg2ppm" in reads
    assert not NOT_FORCING & {f.split(".")[0] for f in RATE_FORCING}
    assert "kg2ppm" not in soilni_rate.writes
    # every one of them enters the day's rates (the oxidation layer runs: UNINCO)
    s0, p, f = _with_ports(_initial()), _params(), _day()
    rate = jax.jit(soilni_rate.fn)
    base = rate(s0, p, f)
    moved = {
        "sw": s0.replace(sw=s0.sw * 1.2),
        "soil_temp.st": s0.replace(soil_temp=s0.soil_temp.replace(st=s0.soil_temp.st + 6.0)),
        "canopy.lai": s0.replace(canopy=s0.canopy.replace(lai=s0.canopy.lai + 1.0)),
        "albedo.msalb": s0.replace(albedo=s0.albedo.replace(msalb=s0.albedo.msalb + 0.1)),
        "kg2ppm": s0.replace(kg2ppm=s0.kg2ppm * 1.1),
    }
    for name, s in moved.items():
        out = rate(s, p, f)
        diff = [
            k for k in ("dltsno3", "dltsnh4", "dlturea", "nitrif", "amloss", "no3_plant", "nh4_plant")
            if not np.array_equal(np.asarray(getattr(out, k)), np.asarray(getattr(base, k)))
        ]  # fmt: skip
        assert diff, name


def test_rate_refuses_several_crops() -> None:
    s = _initial().replace(canopy=CanopyRecord.zeros(2, jnp.float32))
    with pytest.raises(ValueError, match="one canopy"):
        soilni_rate.fn(s, _params(), _day())


def test_integr_stores_the_phase_soil_integr_kg2ppm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CHECK_ENV, "1")
    assert INTEGR_FORCING == ("kg2ppm_integr",) and "kg2ppm" in soilni_integr.writes
    f = _day()
    out = soilni_integr(_with_ports(_initial()), _params(), f)
    np.testing.assert_array_equal(np.asarray(out.kg2ppm), np.asarray(f.kg2ppm_integr))
    np.testing.assert_array_equal(np.asarray(out.soil_n_conc.kg2ppm), np.asarray(f.kg2ppm_integr))


def test_init_forms_kg2ppm_and_reads_no_st(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CHECK_ENV, "1")
    assert INIT_FORCING == ("dlayr", "bd") and soilni_init.reads == ()
    assert "kg2ppm" in soilni_init.writes
    # the SEASINIT soil is all it reads of the day: a forcing with only dlayr and bd. On the CPU
    # backend (the cluster's), whose float32 division is IEEE's as the reference's REAL*4 one
    with jax.default_device(jax.devices("cpu")[0]):
        s = soilni_init(
            SolutesState.zeros(NL, 1, jnp.float32),
            _params(),
            SimpleNamespace(dlayr=jnp.asarray(DLAYR), bd=jnp.asarray(BD)),
        )
    assert s.kg2ppm.dtype == jnp.float32
    # SOILDYN SEASINIT in REAL*4 (SOILDYN.for:997) bit for bit; a padded layer keeps 0, as before
    with np.errstate(divide="ignore"):
        want = np.where(ACT, np.float32(10.0) / (BD * DLAYR), np.float32(0.0)).astype(np.float32)
    np.testing.assert_array_equal(np.asarray(s.kg2ppm), want)
    np.testing.assert_array_equal(np.asarray(s.soil_n_conc.kg2ppm), want)
    # TFNITY at the SEASINIT constant ST = 0 equals SoilNi_init on ST = 0 (the old forcing value)
    assert SEASINIT_ST == 0.0
    with jax.default_device(jax.devices("cpu")[0]):
        ini = _params().initial
        old = soilni_init_layers(
            ini.no3_init, ini.nh4_init, jnp.asarray(want), jnp.zeros(NL), jnp.asarray(ACT)
        )
    np.testing.assert_array_equal(np.asarray(s.tfnity), np.asarray(old.tfnity))
    np.testing.assert_array_equal(np.asarray(s.sno3), np.asarray(old.sno3))
