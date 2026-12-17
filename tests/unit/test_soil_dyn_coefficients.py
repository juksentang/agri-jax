"""The labelled coefficients of the soil-dynamics slot (``processes/soil_dyn/coefficients.py``),
data-free: each has its unit, meaning and provenance (DSSAT-CSM v4.8.6.0 ``SOILDYN.for`` with file,
line, routine and the quoted statement), and the values the inorganic nitrogen and organic matter
slots declare for the same statements are equal to these (a slot imports no other slot, so each
keeps its copy): the particle density, the ``KG2PPM`` factor and the two numbers of ``OC`` of the
inorganic nitrogen slot (``processes/solutes/coefficients.py``), and the ``KG2PPM`` factor of the
organic matter slot's season start (``processes/soil_om/coefficients.py``).
"""

from __future__ import annotations

import pytest

from agrijax.core.coefficients import iter_coefficients
from agrijax.core.units import parse_unit
from agrijax.processes.soil_dyn import SOILDYN_COEFFICIENTS, SoilDynCoefficients
from agrijax.processes.soil_om.coefficients import SOILORG_COEFFICIENTS
from agrijax.processes.solutes.coefficients import SOILNI_COEFFICIENTS

SOILDYN_FOR = "Soil/SoilUtilities/SOILDYN.for"

#: soil_dyn coefficient -> (the other slot's coefficients, its field): the same reference statement
COPIES = {
    "particle_density": (SOILNI_COEFFICIENTS, "particle_density"),
    "kg2ppm_num": (SOILNI_COEFFICIENTS, "kg2ppm_num"),
    "oc_conv": (SOILNI_COEFFICIENTS, "oc_conv"),
    "oc_percent": (SOILNI_COEFFICIENTS, "oc_percent"),
}
#: the KG2PPM factor of the organic matter module's season start (SOILDYN.for:742)
KG2PPM_COPIES = ((SOILORG_COEFFICIENTS, "ppm_per_kg"),)


def _rows() -> list[tuple[str, object, float]]:
    return [(p, f, v) for p, f, v in iter_coefficients(SoilDynCoefficients())]


@pytest.mark.parametrize("name", [p for p, _, _ in _rows()], ids=str)
def test_every_coefficient_has_its_provenance(name: str) -> None:
    f = {p: f for p, f, _ in _rows()}[name]
    m = f.metadata  # type: ignore[attr-defined]
    prov = m["provenance"]
    assert prov.ref_version == "dssat-4.8.6.0", name
    assert prov.file == SOILDYN_FOR and prov.line and prov.routine == "SOILDYN", name
    assert prov.statement.strip(), name
    assert m["description"].strip(), name
    parse_unit(m["unit"])
    assert m["source"].startswith("DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:"), name


#: the coefficients kept out of the calibration vector: conversions, the particle density of the
#: porosity, the dSOM threshold and the margin of the protections
NOT_CALIBRATED = {
    "kg2ppm_num", "particle_density", "dsom_min", "som_conv", "som_percent", "mix_total", "oc_conv",
    "oc_percent", "clamp_margin",
}  # fmt: skip
#: every number of the module with its value and the line it is read from (SOILDYN.for)
VALUES = {
    "kg2ppm_num": (10.0, 1368), "particle_density": (2.65, 1379), "dsom_min": (0.01, 1077),
    "dlayr_per_som": (4.46e-5, 1097), "som_conv": (1e-5, 1105), "som_percent": (100.0, 1105),
    "mix_total": (100.0, 1110), "om_density": (0.224, 1111), "mineral_density": (2.65, 1111),
    "bd_max_rel": (1.2, 1119), "bd_max": (1.80, 1119), "bd_min_rel": (0.8, 1121), "bd_min": (0.95, 1121),
    "dul_doc_coarse": (0.004966, 1146), "dul_dbd_coarse": (0.2423, 1146), "dul_doc_fine": (0.002208, 1149),
    "dul_dbd_fine": (0.1434, 1149), "ll_doc": (0.002228, 1154), "ll_dbd": (0.02671, 1154),
    "oc_conv": (1e-5, 1202), "oc_percent": (100.0, 1202), "clamp_margin": (0.01, 1384),
}  # fmt: skip


def test_the_conversions_and_gates_are_not_calibrated() -> None:
    cal = set(SoilDynCoefficients().calibratable_paths())
    assert not cal & NOT_CALIBRATED
    every = {p for p, _, _ in _rows()}
    assert cal == every - NOT_CALIBRATED


def test_every_number_of_the_module_with_its_line() -> None:
    """The values and the cited lines; each quoted statement holds the value as written in the source
    (``1.E-5`` for 1e-5)."""
    rows = {p: (f, v) for p, f, v in _rows()}
    assert set(rows) == set(VALUES)
    for name, (value, line) in VALUES.items():
        f, v = rows[name]
        assert v == value, name
        prov = f.metadata["provenance"]  # type: ignore[attr-defined]
        assert prov.line == line, (name, prov.line)
        text = prov.statement.replace("1.E-5", "1e-05").replace("4.46E-5", "4.46e-05")
        literal = repr(value) if value != 1.8 else "1.80"
        assert literal.rstrip("0").rstrip(".") in text or repr(value) in text, (name, prov.statement)


def test_values_and_their_copies_are_equal() -> None:
    c = SOILDYN_COEFFICIENTS
    assert c.kg2ppm_num == 10.0 and c.particle_density == 2.65
    assert c.oc_conv == 1e-5 and c.oc_percent == 100.0
    for name, (other, field) in COPIES.items():
        assert getattr(c, name) == getattr(other, field), name
    for other, field in KG2PPM_COPIES:
        assert c.kg2ppm_num == getattr(other, field), field


def test_the_copies_cite_the_same_statements() -> None:
    """The other slots' copies name the same statement of ``SOILDYN`` (the line may be the SEASINIT,
    INTEGR or RUNINIT copy of it)."""
    ours = {p: f.metadata["provenance"] for p, f, _ in _rows()}  # type: ignore[attr-defined]
    for name, (other, field) in COPIES.items():
        theirs = {p: f.metadata["provenance"] for p, f, _ in iter_coefficients(other)}[field]
        assert theirs.file == SOILDYN_FOR, name
        assert theirs.statement.split("=")[1].split() == ours[name].statement.split("=")[1].split(), name
    for other, field in KG2PPM_COPIES:
        theirs = {p: f.metadata["provenance"] for p, f, _ in iter_coefficients(other)}[field]
        assert theirs.file == SOILDYN_FOR and theirs.statement == ours["kg2ppm_num"].statement
