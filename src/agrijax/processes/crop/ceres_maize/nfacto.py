"""Computed producer of the crop nitrogen port (P10): CERES-Maize's ``MZ_NFACTO`` and the
translocatable plant nitrogen ``NPOOL``, from the crop's tissue nitrogen of the same day.

**Why it lives in the crop package.** ``MZ_NFACTO`` and ``NPOOL`` are CERES-Maize's own computation:
they read only CERES-Maize's tissue nitrogen (PN4) and write, besides P10, the factors only
CERES-Maize's grain nitrogen block reads (PN6); no soil process and no other crop uses them. The
module was first placed under ``processes/n_supply`` as the computed twin of the P10 replay; with the
soil half of the nitrogen day shared between crops, everything crop-specific sits in its crop's
package and ``n_supply`` keeps only the crop-neutral replay. The entry ``n_supply.<slot>.ceres_maize_nfacto``,
its state path ``n_supply.<slot>``, its params key ``n_supply`` and the process name are unchanged, so
the day computes the same. Only the registry key follows the code (``crop/ceres_maize.nfacto@...``,
formerly ``n_supply/ceres_maize_nfacto@...``): a key's first part is the directory of its code
(AJ018, :func:`agrijax.iface.contract.registry_slot_problems`).

The module state holds only ports: ``tissue_n_in`` (PN4, :class:`~agrijax.iface.nitrogen.CropTissueN`,
``iface.crop_tissue_n.<slot>``, published by the crop's ``n_conc`` after phenology), and its outputs
``n_out`` (P10, :class:`~agrijax.iface.crop.CropNIn`, ``iface.crop_n.<slot>``: ``NSTRES``,
``AGEFAC``, ``NDEF3``, ``NPOOL``, read the same day by the ``nstress_replay`` growth, which is the
``port_crop_n`` computation) and ``nfac_out`` (PN6, :class:`~agrijax.iface.nitrogen.CropNFactor`,
``iface.crop_nfac.<slot>``: ``NFAC`` and the ``NPOOL`` intermediates, read the same day by the
crop's ``n_tissue``, which does not recompute them). The replay
(:mod:`agrijax.processes.n_supply.replay`) is the other producer of P10; swapping them changes
only the producer.

Days without a ``MZ_NFACTO`` call (PN4 ``grosub_stage = 0``: ``MZ_GROSUB`` not called, stages 7-10,
or its maturity-day return, MZ_GROSUB.for:1014-1016) keep yesterday's records, as DSSAT keeps
``NFAC``, ``NSTRES``, ``AGEFAC``, ``NDEF3`` (``SAVE``). ``NPOOL`` and the intermediates are written on
every call day; DSSAT evaluates them only when the day's grain nitrogen sink is not 0
(MZ_GROSUB.for:1537), and their two consumers (the grain-number cap of the growth and the grain
nitrogen block of ``n_tissue``) apply that gate. No value written here depends on today's grain
growth ``GROGRN``.

Source: DSSAT-CSM v4.8.6.0 ``Plant/CERES-Maize/MZ_NFACTO.for`` and ``MZ_GROSUB.for:1039-1048,
1537-1554`` (BSD-3, Copyright 1998-2026 DSSAT Foundation, University of Florida, International
Fertilizer Development Center).
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array

from agrijax.core.grad import safe_div
from agrijax.core.ports import port
from agrijax.core.process import process
from agrijax.core.state import Params, State, field
from agrijax.iface.crop import CropNIn
from agrijax.iface.nitrogen import CropNFactor, CropTissueN

from .nfacto_coefficients import DSSAT_NFACTO_COEFFICIENTS, NfactoCoefficients

__all__ = [
    "CeresNfactoParams",
    "CeresNfactoState",
    "NFactors",
    "ceres_maize_nfacto",
    "n_factors",
    "n_pool",
]


class CeresNfactoParams(Params):
    """Parameters of the computed P10 producer: only the literals of ``MZ_NFACTO`` / ``NPOOL``."""

    coefficients: NfactoCoefficients | None = field(
        description="the MZ_NFACTO and NPOOL literals (None: the DSSAT-CSM v4.8.6.0 values)", default=None
    )

    def coef(self) -> NfactoCoefficients:
        """The coefficients in force: :attr:`coefficients`, or the DSSAT values."""
        return DSSAT_NFACTO_COEFFICIENTS if self.coefficients is None else self.coefficients


class CeresNfactoState(State):
    """State of the computed P10 producer: only its ports."""

    tissue_n_in: CropTissueN = port(description="tissue nitrogen of the day (PN4), read")
    n_out: CropNIn = port(description="crop nitrogen record written each call day (P10)")
    nfac_out: CropNFactor = port(description="NFAC and the NPOOL intermediates (PN6)")

    @classmethod
    def initial(cls, n_crop: int, dtype: Any = None) -> CeresNfactoState:
        """The producer with its records filled for a run without binding: ``tissue_n_in`` the no-crop
        record, ``n_out`` and ``nfac_out`` the seasonal initialisation (all factors 1)."""
        return cls(
            tissue_n_in=CropTissueN.zeros(n_crop, dtype),
            n_out=CropNIn.initial(n_crop, dtype),
            nfac_out=CropNFactor.initial(n_crop, dtype),
        )


class NFactors(eqx.Module):
    """The outputs of ``MZ_NFACTO``."""

    nfac: Array
    agefac: Array
    ndef3: Array
    nstres: Array


def n_factors(tanc: Array, tcnp: Array, tmnc: Array, c: NfactoCoefficients) -> NFactors:
    """``MZ_NFACTO`` (``DYNAMIC = INTEGR``): ``NFAC = 1 - (TCNP - TANC) / (TCNP - TMNC)`` clamped to
    ``[NFAC_MIN, 1]``; ``AGEFAC = min(NFAC, 1)``; ``NDEF3 = min(0.2 + NFAC, 1)`` below ``NFAC = 0.8``,
    else 1; ``NSTRES = 0.4 NFAC + 0.6`` above ``NFAC = 0.5``, else ``1.2 NFAC + 0.2``. The division
    is guarded (``TCNP > TMNC`` on every call day, so the guard never acts there).

    Source: DSSAT-CSM v4.8.6.0 MZ_NFACTO.for:61-102.
    """
    nfac = 1.0 - safe_div(tcnp - tanc, tcnp - tmnc)
    nfac = jnp.minimum(nfac, 1.0)
    nfac = jnp.maximum(nfac, c.nfac_min)
    agefac = jnp.minimum(nfac, 1.0)
    ndef3 = jnp.where(nfac < c.ndef3_nfac, c.ndef3_offset + nfac, 1.0)
    ndef3 = jnp.minimum(ndef3, 1.0)
    nstres = jnp.where(
        nfac > c.nstres_break,
        nfac * c.nstres_high_slope + c.nstres_high_base,
        nfac * c.nstres_low_slope + c.nstres_low_base,
    )
    return NFactors(nfac=nfac, agefac=agefac, ndef3=ndef3, nstres=nstres)


def n_pool(t: CropTissueN, nfac: Array, c: NfactoCoefficients) -> tuple[CropNFactor, Array]:
    """The translocatable nitrogen of the grain nitrogen block: ``RANC`` and ``VANC = STOVN / STOVWT``
    raised to their minima ``RMNC`` and ``VMNC``, ``NPOOL1 = STOVWT (VANC - VMNC)``,
    ``NPOOL2 = RTWT (RANC - RMNC)``, ``XNF = 0.15 + 0.25 NFAC``, ``TNLAB = XNF NPOOL1``,
    ``RNLAB = XNF NPOOL2``, ``NPOOL = TNLAB + RNLAB``; from the pre-growth weights and yesterday's
    nitrogen of PN4. Returns ``(PN6 record, NPOOL)``.

    Source: DSSAT-CSM v4.8.6.0 MZ_GROSUB.for:1540-1554.
    """
    ranc = jnp.where(t.ranc < t.rmnc, t.rmnc, t.ranc)
    vanc = safe_div(t.stovn, t.stovwt)
    vanc = jnp.where(vanc < t.vmnc, t.vmnc, vanc)
    npool1 = t.stovwt * (vanc - t.vmnc)
    npool2 = t.rtwt * (ranc - t.rmnc)
    xnf = c.xnf_base + c.xnf_slope * nfac
    tnlab = xnf * npool1
    rnlab = xnf * npool2
    rec = CropNFactor(nfac=nfac, xnf=xnf, tnlab=tnlab, rnlab=rnlab, npool1=npool1, npool2=npool2)
    return rec, tnlab + rnlab


@process(
    reads=("tissue_n_in", "n_out", "nfac_out"),
    writes=("n_out", "nfac_out"),
    source=(
        "DSSAT-CSM v4.8.6.0 Plant/CERES-Maize/MZ_NFACTO.for and MZ_GROSUB.for:1039-1048, 1537-1554 (BSD-3)"
    ),
    fortran_name="MZ_NFACTO",
    key="crop/ceres_maize.nfacto@dssat-4.8.6.0:faithful",
    provenance="translated_bsd3",
    grid="point",
    ref_build="dscsm048 v4.8.6.0 (build486)",
    sources=(
        ("NFAC, AGEFAC, NDEF3, NSTRES from TANC, TCNP, TMNC", "MZ_NFACTO.for:61-102 (BSD-3)"),
        ("call only past the maturity-day return, in stages 1-6", "MZ_GROSUB.for:1014-1016, 1039-1048"),
        ("RANC, VANC floors; NPOOL1, NPOOL2, XNF, TNLAB, RNLAB, NPOOL", "MZ_GROSUB.for:1540-1554"),
    ),
    deviates=(
        (
            "NPOOL and its intermediates are written on every MZ_NFACTO call day, not only when the "
            "day's grain nitrogen sink NSINK is not 0",
            "they depend only on the morning's tissue nitrogen; their consumers (the growth's grain-number "
            "cap, n_tissue's grain nitrogen block) apply the NSINK gate, so no simulated quantity changes",
            "tests/unit/test_ceres_maize_n_factors.py; tests/integration/test_ceres_maize_n_dssat.py "
            "(NPOOL on every NSINK != 0 day; NSINK != 0 on the grain-number cap day, STGDOY(4))",
        ),
        (
            "DSSAT single precision (REAL*4) is not reproduced",
            "the kernels run in float64 (float32 with AGRI_JAX_X64=0)",
            "tests/integration/test_ceres_maize_n_dssat.py tolerances",
        ),
    ),
)
def ceres_maize_nfacto(state: CeresNfactoState, params: Any, forcing_t: Any) -> CeresNfactoState:
    """Write P10 (``n_out``) and PN6 (``nfac_out``) from the day's tissue nitrogen PN4 on the days
    ``MZ_GROSUB`` calls ``MZ_NFACTO`` (``grosub_stage > 0``); keep both records otherwise. ``params``
    is a :class:`CeresNfactoParams`, or anything else for the DSSAT values. Forcing read: none.

    Source: DSSAT-CSM v4.8.6.0 Plant/CERES-Maize/MZ_NFACTO.for, MZ_GROSUB.for:1039-1048, 1537-1554.
    """
    c = params.coef() if isinstance(params, CeresNfactoParams) else DSSAT_NFACTO_COEFFICIENTS
    t = state.tissue_n_in
    on = t.grosub_stage > 0
    f = n_factors(t.tanc, t.tcnp, t.tmnc, c)
    pool, npool = n_pool(t, f.nfac, c)
    old, oldf = state.n_out, state.nfac_out

    def pick(new: Array, prev: Array) -> Array:
        return jnp.where(on, jnp.asarray(new, prev.dtype), prev)

    n_out = CropNIn(
        nstres=pick(f.nstres, old.nstres),
        agefac=pick(f.agefac, old.agefac),
        ndef3=pick(f.ndef3, old.ndef3),
        npool=pick(npool, old.npool),
    )
    nfac_out = _pick_factor(pool, oldf, pick)
    return eqx.tree_at(lambda s: (s.n_out, s.nfac_out), state, (n_out, nfac_out))


def _pick_factor(new: CropNFactor, old: CropNFactor, pick: Any) -> CropNFactor:
    """Field by field ``pick(new, old)`` of two :class:`CropNFactor` records."""
    return CropNFactor(
        nfac=pick(new.nfac, old.nfac),
        xnf=pick(new.xnf, old.xnf),
        tnlab=pick(new.tnlab, old.tnlab),
        rnlab=pick(new.rnlab, old.rnlab),
        npool1=pick(new.npool1, old.npool1),
        npool2=pick(new.npool2, old.npool2),
    )
