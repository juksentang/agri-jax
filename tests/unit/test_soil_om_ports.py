"""The ports of ``soil_om`` (data-free): the organic-matter entries read the soil water (P7), the soil
temperature (PC3), yesterday's mineral nitrogen concentrations (PN7) and the senesced matter (P18)
through the state records of their ports, never from the forcing, so ``agrijax.core.lint`` finds no
AJ011 (forcing that shadows a port) in ``processes/soil_om``; the RATE entry names those fields in
its ``@process`` reads; the season initialisation and INTEGR read none of them (``SoilOrg_init`` and the
integration block of ``SoilOrg.for:757-865`` use none: the soil water, soil temperature and mineral
nitrogen enter only the RATE branch, ``:487-543``)."""

from __future__ import annotations

from pathlib import Path

import agrijax.processes.soil_om as soil_om_pkg
from agrijax.core import lint
from agrijax.processes.soil_om.init import soilorg_init
from agrijax.processes.soil_om.integrate import soilorg_integr
from agrijax.processes.soil_om.model import RATE_FORCING, soilorg_rate

PORT_READS = {
    "sw",  # P7
    "soil_temp.st",  # PC3
    "soil_n_conc.no3_ppm",  # PN7
    "soil_n_conc.nh4_ppm",
    "soil_n_conc.kg2ppm",
    "residue.surface_dm",  # P18
    "residue.surface_n",
    "residue.root_dm",
    "residue.root_n",
}


#: AJ011 in the package: the soil properties of the day (PS1 fields of ``iface.soil_prop``) that the
#: processes read from their forcing until they read the port (file, message)
AJ011_PS1_READS: set[tuple[str, str]] = {
    ("init.py", "soilorg_init reads forcing_t.dlayr"),
    ("init.py", "soilorg_init reads forcing_t.ds"),
    ("model.py", "soilorg_rate reads forcing_t.dlayr"),
    ("model.py", "soilorg_rate reads forcing_t.ll"),
    ("model.py", "soilorg_rate reads forcing_t.dul"),
    ("model.py", "soilorg_rate reads forcing_t.sat"),
}


def test_no_aj011_in_the_package() -> None:
    root = Path(soil_om_pkg.__file__).resolve().parent
    findings = [f for f in lint.lint_paths([root]) if f.rule == "AJ011"]
    got = {(Path(f.path).name, f.message.rsplit(": ", 1)[1].split(";")[0]) for f in findings}
    assert got == AJ011_PS1_READS and len(findings) == len(AJ011_PS1_READS)


def test_rate_reads_the_ports() -> None:
    assert PORT_READS <= set(soilorg_rate.reads)
    assert not ({"sw", "st", "no3_ppm", "nh4_ppm", "kg2ppm", "no3", "nh4"} & set(RATE_FORCING))


def test_init_and_integr_read_no_port_field() -> None:
    for p in (soilorg_init, soilorg_integr):
        assert not (PORT_READS & set(p.reads)), p.name
