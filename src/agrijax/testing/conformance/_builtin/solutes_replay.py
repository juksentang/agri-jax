"""Conformance case of the soil mineral nitrogen replay ``solutes/forcing_replay@none:replay`` (ports
P19 and PN7)."""

from __future__ import annotations

from typing import Any

import numpy as np

from agrijax.processes.solutes.replay import SoilNReplayState

from ..case import ConformanceCase
from .ceres_maize_n import N_DAYS, SOIL_N_PORTS, UNITS_EXEMPT, soil_n_forcing
from .crop import DLAYR


def make(rng: np.random.Generator, dtype: Any, variant: str) -> tuple[Any, Any, Any]:
    """The replay's records (no mineral nitrogen) and a drawn daily series on the CERES case's layers."""
    return SoilNReplayState.initial(len(DLAYR), dtype), None, soil_n_forcing(rng, dtype, N_DAYS)


def cases() -> list[ConformanceCase]:
    return [
        ConformanceCase(
            key="solutes/forcing_replay@none:replay",
            make=make,
            n_days=N_DAYS,
            own="solutes",
            ports=SOIL_N_PORTS,
            slot_contract=None,
            no_slot_contract=(
                "the solutes slot has no planned slot contract; P19 and PN7 are the nitrogen day's ports"
            ),
            no_balance="a replay of the reference run's soil nitrogen: no conserved quantity",
            grad=None,
            no_grad="a replay copies the forcing: it has no parameter to differentiate",
            forcing_fields=("sno3", "snh4", "no3_ppm", "nh4_ppm", "kg2ppm"),
            exempt_checks=UNITS_EXEMPT,
        )
    ]
