"""The season's organic nitrogen balance of DSSAT-CSM v4.8.6.0 ``SoilNoPoBal`` (``SoilNoBal.OUT``) from
the state of ``soil_om``.

``SoilNoPoBal`` (``S/SoilUtilities/SoilNoPoBal.for:16``, called ``S/CERES_OrganicMatter/SoilOrg.for:897``)
takes the season-start humus, litter and surface-litter nitrogen at SEASINIT (``:111-180``), adds the
day's mineralisation and immobilisation of the surface layer and the layers at each OUTPUT call
(``:217-230``; :func:`agrijax.processes.soil_om.integrate.soilorg_integr` keeps the totals) and at
SEASEND (``:283-330``) balances

* initial: ``TALLEI = TORGEI + CumResE + CumSenE + CUMIMMOB + HarvResE - TotLastSenes`` (``:291-308``;
  ``TORGEI = TSOMEI + TLITEI + RESLEFTEI``, ``TotLastSenes`` the senesced nitrogen of the last day,
  not taken in yet);
* final: ``TALLE = TSOME + TLITE + MULCHN + CUMMINER`` (``:286, 312``), and the balance ``TALLE -
  TALLEI``.

The harvest residue of the previous season (``HarvResE``, sequential runs) is 0 here; the one of this
season's harvest (``HARVRES`` at SEASEND) is a separate term of the soil nitrogen balance
(``S/SoilUtilities/SoilNBalSum.for:98``), not ported. Outputs only: no process.

Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SoilNoPoBal.for (BSD-3).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from .state import SoilOmState

__all__ = ["OrganicNBalance", "organic_n_balance"]


class OrganicNBalance(NamedTuple):
    """The terms of the seasonal ``SOIL N BALANCE`` of ``SoilNoBal.OUT`` [kg N ha-1]."""

    humus_n_initial: Array  # TSOMEI
    humus_n_final: Array  # TSOME
    litter_n_initial: Array  # TLITEI
    litter_n_final: Array  # TLITE
    surface_n_initial: Array  # RESLEFTEI
    surface_n_final: Array  # MULCHE(N)
    harvest_residue_n: Array  # HarvResE (previous season; 0)
    applied_n: Array  # CumResE
    senesced_n: Array  # CumSenE
    immobilised_n: Array  # CUMIMMOB
    mineralised_n: Array  # CUMMINER
    total_initial: Array  # TALLEI
    total_final: Array  # TALLE
    balance: Array  # TALLE - TALLEI


def organic_n_balance(
    state: SoilOmState, *, cum_res_n: ArrayLike, last_senesced_n: ArrayLike
) -> OrganicNBalance:
    """The season terms of ``SoilNoBal.OUT`` at the end of the season (``state`` after the last day's
    INTEGR; ``cum_res_n`` the season's applied nitrogen ``OMAData % CumResE(N)``, ``last_senesced_n`` the
    nitrogen of the last day's senesced matter, ``SUM(SENESCE % ResE(0:NL, N))``).

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SoilNoPoBal.for:283-330 (BSD-3).
    """
    dt = state.tsome.dtype
    zero = jnp.zeros((), dt)
    cum_res_n = jnp.asarray(cum_res_n, dt)
    torgei = (state.tsomei + state.tlitei) + state.resleftei
    tallei = ((((torgei + cum_res_n) + state.cumsenn) + state.cumimmob) + zero) - jnp.asarray(
        last_senesced_n, dt
    )
    talle = ((state.tsome + state.tlite) + state.mulchn) + state.cumminer
    return OrganicNBalance(
        humus_n_initial=state.tsomei, humus_n_final=state.tsome, litter_n_initial=state.tlitei,
        litter_n_final=state.tlite, surface_n_initial=state.resleftei, surface_n_final=state.mulchn,
        harvest_residue_n=zero, applied_n=cum_res_n, senesced_n=state.cumsenn,
        immobilised_n=state.cumimmob, mineralised_n=state.cumminer, total_initial=tallei,
        total_final=talle, balance=talle - tallei,
    )  # fmt: skip
