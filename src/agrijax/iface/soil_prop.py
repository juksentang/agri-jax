"""The ports of DSSAT-CSM v4.8.6.0 ``SOILDYN`` in a DSSAT day: PS1 the soil properties of the day
(``SOILPROP``) and PS2 the soil organic matter mass ``SomLit`` the organic-matter block reads.

This module fixes the contract of the two ports as data: the port table below and
:data:`SOIL_PROP_PORT_ROWS` (id, path, record, producer, consumers), and every field of the two
records with its unit and dims, :data:`SOIL_PROP_FIELD_ROWS`, and defines the two records
:class:`SoilProperties` and :class:`SomMass` (the slot that produces PS1, ``processes/soil_dyn``,
re-exports them). ``tests/unit/test_soil_prop_record.py`` checks the classes against both tables and
the two tables against this docstring.

Port table: per port its id, record and path, the producer (``from``) and each consumer with its
phase (``to``; ``same day``: read after the producer on the same day; ``lag 1``: read the next day,
before the producer runs again)::

    PS1  SoilProperties  iface.soil_prop
         from soil_dyn.integr (replay: soil_dyn.replay)
         to   soil_water (RATE entries: lag 1; INTEGR entries: same day)
         to   spam (lag 1)
         to   water_supply.{slot} (lag 1)
         to   soil_heat (lag 1)
         to   soil_om (lag 1)
         to   solutes (RATE entries: lag 1; INTEGR entries: same day)
         to   crops.{slot} (RATE entries: lag 1; INTEGR entries: same day)
    PS2  SomMass  iface.som_mass
         from soil_om.integr (season start: soil_om.init)
         to   soil_dyn.som_rate (lag 1)

Phases and evidence (DSSAT-CSM v4.8.6.0; ``S/`` = ``Soil/``): ``SOIL`` calls ``SOILDYN`` first in
every phase (``S/SOIL.for:126-130``), before ``WATBAL`` (:134-140), the organic matter module
(:143-160) and ``SoilNi`` (:163); the day runs the RATE calls of ``SOIL``, ``SPAM`` and ``PLANT``,
then their INTEGR calls (``CSM_Main/LAND.for``). ``SOILDYN`` writes ``SOILPROP`` at its INTEGR
(``S/SoilUtilities/SOILDYN.for:1399-1411``; RATE puts back the record it read, :1187), and every
reader copies the record at its own entry, so a RATE-phase reader of day *t* sees the record of day
*t - 1* and an INTEGR-phase reader that of day *t*: the consumer phases above. The organic-matter
block of ``SOILDYN`` RATE (:1056-1160) reads ``SomLit`` (PS2) as the organic matter module left it
at the INTEGR of the day before (lag 1). ``SOILDYN`` INTEGR forms ``OC`` from ``SomLitC``
(:1202), also of the day before; that carbon is the existing port PN5 ``iface.som_n_flux.somlitc``
(:class:`~agrijax.iface.nitrogen.SomNFlux`), read there and not repeated in PS2.

The entries named here are the slots of the day; the entry-level rows of each reader are written
into the contract table of the day that binds the port (``iface/contract/dssat_day*.py``), not into
:data:`agrijax.iface.contract.PORTS`, whose ids are the numbered ports.

Fields of PS1 (``SOILPROP``, ``Utilities/ModuleDefs.for``): the ten layer arrays ``DLAYR``, ``DS``,
``LL``, ``DUL``, ``SAT``, ``SWCN``, ``BD``, ``KG2PPM``, ``OC``, ``POROS`` on the DSSAT layers
(``n_layer``, grid ``dssat_layers``; padded layers after the ``NLAYR`` real ones hold 0) and the
profile scalars ``CN`` and ``SWCON``: the fields ``SOILDYN`` writes at INTEGR (:1399-1409) and
SEASINIT (:1002-1014) that the modules of the day read. ``SALB``, ``U``, ``SLPF``, ``WR``, ``PH``,
``CEC`` and the texture stay parameters (``SOILDYN`` changes them only through tillage, which is not
ported). PS2 holds ``SomLit`` [kg[OM] ha-1] of the DSSAT layers (``SoilOrg``,
``S/CERES_OrganicMatter/SoilOrg.for:772``).

DSSAT-CSM is distributed under the BSD 3-clause licence (Copyright 1998-2026 DSSAT Foundation,
University of Florida, International Fertilizer Development Center); the variable meanings follow
its source (notice retained in ``THIRD_PARTY_NOTICES.md``).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
from jaxtyping import Array

from agrijax.core.state import State, field

__all__ = [
    "SOIL_PROP_FIELD_ROWS",
    "SOIL_PROP_PORT_ROWS",
    "SoilPropFieldRow",
    "SoilPropPortRow",
    "SoilProperties",
    "SomMass",
]

_L = ("n_layer",)
_GRID = "dssat_layers"


def _layers(unit: str, description: str, fortran_name: str) -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims=_L, grid=_GRID)


def _scalar(unit: str, description: str, fortran_name: str) -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims=())


# ----------------------------------------------------------------------------------- records
class SoilProperties(State):
    """The soil properties of the day (PS1, ``iface.soil_prop``): ``SOILPROP`` after ``SOILDYN``'s
    SEASINIT (:1002-1014) or INTEGR (:1399-1409). Padded layers hold 0."""

    dlayr: Array = _layers("cm", "layer thickness", "DLAYR")
    ds: Array = _layers("cm", "depth of the layer bottom", "DS")
    ll: Array = _layers("cm3 cm-3", "lower limit of plant-extractable water", "LL")
    dul: Array = _layers("cm3 cm-3", "drained upper limit", "DUL")
    sat: Array = _layers("cm3 cm-3", "saturated water content", "SAT")
    swcn: Array = _layers("cm h-1", "saturated hydraulic conductivity (<= 0: not given)", "SWCN")
    bd: Array = _layers("g cm-3", "bulk density", "BD")
    kg2ppm: Array = _layers(
        "mg kg-1 ha kg-1", "conversion of an amount (kg ha-1) to a concentration (mg kg-1)", "KG2PPM"
    )
    oc: Array = _layers("%", "organic carbon", "OC")
    poros: Array = _layers("cm3 cm-3", "porosity (SAT where 1 - BD / 2.65 is below DUL)", "POROS")
    cn: Array = _scalar("-", "runoff curve number", "CN")
    swcon: Array = _scalar("d-1", "whole-profile drainage coefficient", "SWCON")


class SomMass(State):
    """The soil organic matter the organic-matter block of ``SOILDYN`` reads (PS2, ``iface.som_mass``):
    ``SomLit`` of the DSSAT layers as the organic matter module left it (``SoilOrg.for:772``)."""

    somlit: Array = _layers(
        "kg ha-1", "organic matter (humus and litter) of each layer, kg[OM] ha-1", "SomLit"
    )

    @classmethod
    def zeros(cls, n_layer: int, dtype: Any = None) -> SomMass:
        """No organic matter in ``n_layer`` layers."""
        return cls(somlit=jnp.zeros((n_layer,), dtype=dtype if dtype is not None else jnp.result_type(float)))


# ------------------------------------------------------------------------------- contract data


class SoilPropPortRow(NamedTuple):
    """One row of the module docstring's port table (the record class of the port)."""

    id: str
    path: str
    record: type
    producer: str
    consumers: tuple[tuple[str, str], ...]  # (entry, phase)


class SoilPropFieldRow(NamedTuple):
    """One field of a record of the two ports: record class name, field, unit, dims."""

    record: str
    field: str
    unit: str
    dims: tuple[str, ...]


#: the port table of the module docstring, as data (``tests/unit/test_soil_prop_record.py`` checks both)
SOIL_PROP_PORT_ROWS: tuple[SoilPropPortRow, ...] = (
    SoilPropPortRow(
        "PS1",
        "iface.soil_prop",
        SoilProperties,
        "soil_dyn.integr (replay: soil_dyn.replay)",
        (
            ("soil_water", "RATE entries: lag 1; INTEGR entries: same day"),
            ("spam", "lag 1"),
            ("water_supply.{slot}", "lag 1"),
            ("soil_heat", "lag 1"),
            ("soil_om", "lag 1"),
            ("solutes", "RATE entries: lag 1; INTEGR entries: same day"),
            ("crops.{slot}", "RATE entries: lag 1; INTEGR entries: same day"),
        ),
    ),
    SoilPropPortRow(
        "PS2",
        "iface.som_mass",
        SomMass,
        "soil_om.integr (season start: soil_om.init)",
        (("soil_dyn.som_rate", "lag 1"),),
    ),
)

#: every field of the two records, in declaration order
SOIL_PROP_FIELD_ROWS: tuple[SoilPropFieldRow, ...] = (
    SoilPropFieldRow("SoilProperties", "dlayr", "cm", _L),
    SoilPropFieldRow("SoilProperties", "ds", "cm", _L),
    SoilPropFieldRow("SoilProperties", "ll", "cm3 cm-3", _L),
    SoilPropFieldRow("SoilProperties", "dul", "cm3 cm-3", _L),
    SoilPropFieldRow("SoilProperties", "sat", "cm3 cm-3", _L),
    SoilPropFieldRow("SoilProperties", "swcn", "cm h-1", _L),
    SoilPropFieldRow("SoilProperties", "bd", "g cm-3", _L),
    SoilPropFieldRow("SoilProperties", "kg2ppm", "mg kg-1 ha kg-1", _L),
    SoilPropFieldRow("SoilProperties", "oc", "%", _L),
    SoilPropFieldRow("SoilProperties", "poros", "cm3 cm-3", _L),
    SoilPropFieldRow("SoilProperties", "cn", "-", ()),
    SoilPropFieldRow("SoilProperties", "swcon", "d-1", ()),
    SoilPropFieldRow("SomMass", "somlit", "kg ha-1", _L),
)
