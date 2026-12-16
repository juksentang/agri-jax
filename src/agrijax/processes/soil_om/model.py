"""``SoilOrg`` RATE of DSSAT-CSM v4.8.6.0 on the DSSAT layers: the entry ``soil_om.rate``.

The day's rates of the CERES soil organic matter (``S/CERES_OrganicMatter/SoilOrg.for:314-745``),
first in the soil's RATE calls (``S/SOIL.for:155``, before ``SoilNi`` RATE), in the reference's order:

1. the rates and the day's mineralisation and immobilisation are reset (``:319-334``);
2. yesterday's senesced matter of the crop (P18, lag 1) and today's organic-matter application
   (``SoilOmAdditions``, ``OM_Place``'s ``OMAData`` on ``YRDOY == ResDAT``) enter the litter and the
   surface litter (``:336-404``; :func:`.decomposition.litter_additions`);
3. per layer the water, pH and temperature factors, the litter decomposition with the immobilisation
   limited to yesterday's mineral nitrogen (``SNO3 = NO3 / KG2PPM`` from PN7, ``:540-543``), the humus
   decomposition and the net mineralisation ``MNR`` or immobilisation ``IMM`` (``:487-736``;
   :func:`.decomposition.som_decomposition`).

It writes ``MNR`` and ``IMM`` of PN5 (``iface.som_n_flux``; the surface layer 0 has none), which
``SoilNi`` RATE reads the same day (``S/Inorganic_N/SOILNI.for:557-563``), and keeps the rates for
``soil_om.integr`` (:mod:`.integrate`). ``SoilMix`` (tillage, ``:412-473``) is not ported (the inputs
refuse tillage); ``MethaneDynamics`` (``:738``) changes nothing without flood (its outputs are the
methane record only).

Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:314-745 (BSD-3).
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp

from agrijax.core.grad import safe_div
from agrijax.core.process import process

from .decomposition import litter_additions, ph_factor, som_decomposition, temp_factor, water_factor
from .integrate import _replaced
from .state import SoilOmParams, SoilOmState

__all__ = ["RATE_FORCING", "RATE_READS", "RATE_WRITES", "soilorg_rate"]

#: the forcing fields ``soil_om.rate`` reads (each at its phase, :class:`.state.SoilOmForcing`)
RATE_FORCING: tuple[str, ...] = (
    "dlayr", "ll", "dul", "sat", "additions.res_day", "additions.res_wt", "additions.res_n",
    "additions.res_frac",
)  # fmt: skip
#: the state paths ``soil_om.rate`` reads: its own pools and the ports P7 (``sw``), PC3
#: (``soil_temp.st``), PN7 (``soil_n_conc``) and P18 (``residue``)
RATE_READS: tuple[str, ...] = (
    "fpool", "fon", "ssomc", "ssome", "swef", "cumsenwt", "cumsenn", "sw", "soil_temp.st",
    "soil_n_conc.no3_ppm", "soil_n_conc.nh4_ppm", "soil_n_conc.kg2ppm", "residue.surface_dm",
    "residue.surface_n", "residue.root_dm", "residue.root_n",
)  # fmt: skip
#: the state paths ``soil_om.rate`` writes
RATE_WRITES: tuple[str, ...] = (
    "dltfpool", "dltfon", "dlthumc", "dlthume", "dltsrf", "dltsrfn", "tominfom", "tominsom", "tnimbsom",
    "cumsenwt", "cumsenn", "som_flux.mnr", "som_flux.imm",
)  # fmt: skip


@process(
    reads=RATE_READS,
    writes=RATE_WRITES,
    source="DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for RATE (BSD-3)",
    fortran_name="SoilOrg",
    key="soil_om/soilorg_rate@dssat-4.8.6.0:faithful",
    provenance="translated_bsd3",
    grid="dssat_layers",
    ref_build=(
        "dscsm048 v4.8.6.0 (gfortran, instrumented build that dumps the SoilOrg and SoilOrg_init entry and "
        "exit values; its printed outputs equal those of the plain build)"
    ),
    sources=(
        ("rates reset", "Soil/CERES_OrganicMatter/SoilOrg.for:319-334"),
        ("senesced matter to the litter and the surface", "Soil/CERES_OrganicMatter/SoilOrg.for:336-371"),
        ("applied organic matter on ResDAT", "Soil/CERES_OrganicMatter/SoilOrg.for:374-404"),
        ("soil water, pH and temperature factors", "Soil/CERES_OrganicMatter/SoilOrg.for:491-531"),
        ("mineral nitrogen of yesterday's concentrations", "Soil/CERES_OrganicMatter/SoilOrg.for:540-543"),
        ("litter decomposition, C:N factor, 5 kg/ha stop", "Soil/CERES_OrganicMatter/SoilOrg.for:546-580"),
        ("immobilisation limited to the mineral N", "Soil/CERES_OrganicMatter/SoilOrg.for:585-645"),
        ("humus decomposition", "Soil/CERES_OrganicMatter/SoilOrg.for:673-696"),
        ("mineralisation and immobilisation", "Soil/CERES_OrganicMatter/SoilOrg.for:708-722"),
    ),
    deviates=(
        (
            "DSSAT single precision (REAL*4) is not reproduced bit for bit: the day's totals (TOMINFOM, "
            "TOMINSOM, TNIMBSOM) and the senescence totals are reduced by XLA, not left to right",
            "the kernel runs in the precision of its inputs",
            "tests/integration/test_soil_om_dssat.py tolerances",
        ),
        (
            "flood (FLOOD > 0, the algae nitrogen ALGFON), tillage (SoilMix), phosphorus (N_ELEMS > 1) "
            "and the CO2 of the decomposition (newCO2, MethaneDynamics) are not ported",
            "none occurs on the acceptance set; the inputs refuse flood and tillage; MethaneDynamics "
            "changes no organic-matter variable",
            "soil_om/state.py module docstring",
        ),
    ),
)
def soilorg_rate(state: SoilOmState, params: SoilOmParams, forcing_t: Any) -> SoilOmState:
    """``SoilOrg`` RATE (forcing fields read: :data:`RATE_FORCING`; the soil water, the soil temperature,
    the mineral nitrogen and the senesced matter from the ports).

    Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:314-745 (BSD-3).
    """
    c = params.coef()
    dt = state.fon.dtype
    a = lambda x: jnp.asarray(x, dt)  # noqa: E731
    dlayr = a(forcing_t.dlayr)
    ll, dul, sat = a(forcing_t.ll), a(forcing_t.dul), a(forcing_t.sat)
    active = dlayr > 0.0
    zero = jnp.zeros_like(state.fon)
    # the ports: start-of-day SW (P7), yesterday's ST (PC3), yesterday's concentrations (PN7)
    sw = jnp.where(active, a(state.sw), zero)
    st = jnp.where(active, a(state.soil_temp.st), zero)
    conc = state.soil_n_conc
    sno3 = safe_div(a(conc.no3_ppm), a(conc.kg2ppm))
    snh4 = safe_div(a(conc.nh4_ppm), a(conc.kg2ppm))
    snh4no3 = jnp.where(active, jnp.maximum(sno3 + snh4, 0.0), zero)
    # yesterday's senesced matter of every crop (P18): surface layer 0, then the layers
    r = state.residue
    sen_wt = jnp.concatenate([jnp.sum(a(r.surface_dm), axis=0)[None], jnp.sum(a(r.root_dm), axis=0)])
    sen_n = jnp.concatenate([jnp.sum(a(r.surface_n), axis=0)[None], jnp.sum(a(r.root_n), axis=0)])
    oma = forcing_t.additions
    add = litter_additions(
        sen_wt=sen_wt, sen_n=sen_n, sen_frac=params.initial.sen_frac, res_day=oma.res_day,
        res_wt=a(oma.res_wt), res_n=a(oma.res_n), res_frac=oma.res_frac, cumsenwt=state.cumsenwt,
        cumsenn=state.cumsenn, active=active,
    )  # fmt: skip
    wf = jnp.where(active, water_factor(sw, ll, dul, sat, state.swef, c), zero)
    phmin = jnp.where(active, ph_factor(a(params.n_initial.ph), c), zero)
    tf = jnp.where(active, temp_factor(st, c), zero)
    dec = som_decomposition(
        fpool=state.fpool, fon=state.fon, ssomc=state.ssomc, ssome=state.ssome, add=add, snh4no3=snh4no3,
        wfsom=wf, tfsom=tf, phmin=phmin, dmod=params.initial.dmod, active=active, c=c,
    )  # fmt: skip
    z0 = jnp.zeros((1,), dt)
    flux = state.som_flux.replace(
        mnr=jnp.concatenate([z0, dec.mnr]).astype(dt), imm=jnp.concatenate([z0, dec.imm]).astype(dt)
    )
    new = dict(
        dltfpool=dec.dltfpool, dltfon=dec.dltfon, dlthumc=dec.dlthumc, dlthume=dec.dlthume,
        dltsrf=add.dltsrf, dltsrfn=add.dltsrfn, tominfom=dec.tominfom, tominsom=dec.tominsom,
        tnimbsom=dec.tnimbsom, cumsenwt=add.cumsenwt, cumsenn=add.cumsenn, som_flux=flux,
    )  # fmt: skip
    names, vals = _replaced(state, new)
    return eqx.tree_at(lambda s: tuple(getattr(s, k) for k in names), state, vals)
