"""``SoilOrg`` INTEGR of DSSAT-CSM v4.8.6.0: the entry ``soil_om.integr``.

After the soil water (``WATBAL`` INTEGR) and ``SOILDYN`` INTEGR, before ``SoilNi`` INTEGR
(``S/SOIL.for``, INTEGR branch), ``SoilOrg`` INTEGR (``S/CERES_OrganicMatter/SoilOrg.for:757-865``,
also run once at the season initialisation):

1. per layer ``SSOMC += DLTHUMC``, ``FPOOL += DLTFPOOL``, ``FOM = FPOOL(1) + FPOOL(2) + FPOOL(3)``,
   ``SomLit = SSOMC / 0.526 + FOM`` [kg[OM] ha-1], ``LITC = 0.4 FOM``, ``SomLitC = SSOMC + LITC``
   [kg[C] ha-1], ``SSOME += DLTHUME``, ``FON += DLTFON`` (``:763-786``);
2. ``NCHECK_organic`` (``NCHECK_organic.for:15``, called ``:810``): a pool below 1e-5 is set to 0
   (``FOM``, ``SSOMC``, ``FPOOL``, ``FON``, ``SSOME``), after ``LITC`` and ``SomLitC`` are formed;
3. the profile totals ``TLITE``, ``TLITC``, ``TSOMC``, ``TSOME`` (``:814-831``);
4. the surface litter: ``MULCHMASS += DLTSRF``, ``MULCHN += DLTSRFN``, ``SomLitC(0) = LITC(0) = 0.4
   MULCHMASS`` (``:845-850``); ``MULCHLAYER`` (``:865``) forms the mulch cover, thickness and albedo
   from the mass, which only the water side reads (not ported; the inputs keep the mulch empty);
5. the organic nitrogen balance of ``SoilNoPoBal`` (``S/SoilUtilities/SoilNoPoBal.for:217-230``, its
   OUTPUT call ``SoilOrg.for:897``): the day's mineralisation and immobilisation of the surface layer
   and the layers are added to the season totals.

It writes PN5 (``iface.som_n_flux``: ``SSOMC``, ``LITC``, ``SomLitC`` of the surface layer 0 and the
layers), which ``SoilNi`` reads the next day. The carbon outputs (``ACCCO2``, the C:N ratios
``CN_SOM``/``CN_FOM``, ``SOILCBAL``) and ``MethaneDynamics`` (a no-op without flood) are not ported.

Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:757-865, NCHECK_organic.for;
Soil/SoilUtilities/SoilNoPoBal.for (BSD-3).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import equinox as eqx
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.grad import _divide
from agrijax.core.process import process

from .coefficients import SOILORG_COEFFICIENTS, SoilOrgCoefficients
from .state import SoilOmParams, SoilOmState

__all__ = [
    "INTEGR_READS",
    "INTEGR_WRITES",
    "Integration",
    "OrganicCheck",
    "ncheck_organic",
    "soilorg_integr",
    "som_integration",
]


class OrganicCheck(NamedTuple):
    """``NCHECK_organic``'s floors and the nitrogen they add (a day's diagnostic)."""

    fpool: Array
    fon: Array
    ssomc: Array
    ssome: Array
    n_gain: Array  # kg ha-1, the nitrogen of FON and SSOME the floors add (negative: remove)


class Integration(NamedTuple):
    """The pools after the integration and the records it forms."""

    fpool: Array
    fon: Array
    ssomc: Array
    ssome: Array
    somlit: Array
    litc: Array  # [n_layer + 1], surface layer 0 first
    somlitc: Array  # [n_layer + 1]
    ssomc0: Array  # [n_layer + 1], SSOMC with the surface layer's 0 in front
    mulchmass: Array
    mulchn: Array
    tlitc: Array
    tlite: Array
    tsomc: Array
    tsome: Array
    n_gain: Array


def ncheck_organic(
    fpool: ArrayLike,
    fon: ArrayLike,
    ssomc: ArrayLike,
    ssome: ArrayLike,
    c: SoilOrgCoefficients = SOILORG_COEFFICIENTS,
) -> OrganicCheck:
    """``NCHECK_organic``: a litter pool, litter nitrogen, humus carbon or nitrogen below 1e-5 is set to 0
    (the reference's warning for values below -0.001 is not written).

    Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/NCHECK_organic.for:35-55 (BSD-3).
    """
    fpool, fon, ssomc, ssome = (jnp.asarray(x) for x in (fpool, fon, ssomc, ssome))
    floor = lambda x: jnp.where(x < c.underflow, jnp.zeros_like(x), x)  # noqa: E731
    fon2, ssome2 = floor(fon), floor(ssome)
    gain = jnp.sum(fon2 - fon, axis=-1) + jnp.sum(ssome2 - ssome, axis=-1)
    return OrganicCheck(fpool=floor(fpool), fon=fon2, ssomc=floor(ssomc), ssome=ssome2, n_gain=gain)


def som_integration(
    *,
    fpool: ArrayLike,
    fon: ArrayLike,
    ssomc: ArrayLike,
    ssome: ArrayLike,
    dltfpool: ArrayLike,
    dltfon: ArrayLike,
    dlthumc: ArrayLike,
    dlthume: ArrayLike,
    dltsrf: ArrayLike,
    dltsrfn: ArrayLike,
    mulchmass: ArrayLike,
    mulchn: ArrayLike,
    c: SoilOrgCoefficients = SOILORG_COEFFICIENTS,
) -> Integration:
    """The integration block of ``SoilOrg`` (steps 1-4 of the module docstring).

    Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:763-865 (BSD-3).
    """
    fon = jnp.asarray(fon)
    dt = fon.dtype
    a = lambda x: jnp.asarray(x, dt)  # noqa: E731
    ssomc = jnp.asarray(ssomc) + jnp.asarray(dlthumc)
    fpool = jnp.asarray(fpool) + jnp.asarray(dltfpool)
    fom = (fpool[..., 0] + fpool[..., 1]) + fpool[..., 2]
    somlit = _divide(ssomc, c.humus_c_frac) + fom  # a true division
    litc = fom * a(c.fom_c_frac)
    somlitc = ssomc + litc
    ssome = jnp.asarray(ssome) + jnp.asarray(dlthume)
    fon = fon + jnp.asarray(dltfon)
    chk = ncheck_organic(fpool, fon, ssomc, ssome, c)
    mulchmass = jnp.asarray(mulchmass) + jnp.asarray(dltsrf)
    mulchn = jnp.asarray(mulchn) + jnp.asarray(dltsrfn)
    litc0 = mulchmass * a(c.fom_c_frac)
    zero0 = jnp.zeros_like(litc0)
    return Integration(
        fpool=chk.fpool,
        fon=chk.fon,
        ssomc=chk.ssomc,
        ssome=chk.ssome,
        somlit=somlit,
        litc=jnp.concatenate([litc0[..., None], litc], axis=-1),
        somlitc=jnp.concatenate([litc0[..., None], somlitc], axis=-1),
        ssomc0=jnp.concatenate([zero0[..., None], chk.ssomc], axis=-1),
        mulchmass=mulchmass,
        mulchn=mulchn,
        tlitc=jnp.sum(litc, axis=-1),
        tlite=jnp.sum(chk.fon, axis=-1),
        tsomc=jnp.sum(chk.ssomc, axis=-1),
        tsome=jnp.sum(chk.ssome, axis=-1),
        n_gain=chk.n_gain,
    )


#: the state paths ``soil_om.integr`` reads
INTEGR_READS: tuple[str, ...] = (
    "fpool", "fon", "ssomc", "ssome", "dltfpool", "dltfon", "dlthumc", "dlthume", "dltsrf", "dltsrfn",
    "mulchmass", "mulchn", "cumminer", "cumimmob", "cumncheck", "som_flux.mnr", "som_flux.imm",
)  # fmt: skip
#: the state paths ``soil_om.integr`` writes
INTEGR_WRITES: tuple[str, ...] = (
    "fpool", "fon", "ssomc", "ssome", "somlit", "mulchmass", "mulchn", "tlitc", "tlite", "tsomc", "tsome",
    "ncheck_gain", "cumminer", "cumimmob", "cumncheck", "som_flux.ssomc", "som_flux.litc", "som_flux.somlitc",
)  # fmt: skip


def _integr_new(state: SoilOmState, it: Integration) -> dict[str, Any]:
    return dict(
        fpool=it.fpool, fon=it.fon, ssomc=it.ssomc, ssome=it.ssome, somlit=it.somlit,
        mulchmass=it.mulchmass, mulchn=it.mulchn, tlitc=it.tlitc, tlite=it.tlite, tsomc=it.tsomc,
        tsome=it.tsome, ncheck_gain=it.n_gain,
    )  # fmt: skip


def _replaced(state: SoilOmState, new: dict[str, Any]) -> tuple[tuple[str, ...], tuple[Any, ...]]:
    """The names and values of ``new`` in the dtypes of ``state`` (records as they are)."""
    names = tuple(new)
    cast = lambda k, v: v if k == "som_flux" else jnp.asarray(v).astype(getattr(state, k).dtype)  # noqa: E731
    return names, tuple(cast(k, v) for k, v in new.items())


@process(
    reads=INTEGR_READS,
    writes=INTEGR_WRITES,
    source="DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for INTEGR, NCHECK_organic.for (BSD-3)",
    fortran_name="SoilOrg",
    key="soil_om/soilorg_integr@dssat-4.8.6.0:faithful",
    provenance="translated_bsd3",
    grid="dssat_layers",
    ref_build=(
        "dscsm048 v4.8.6.0 (gfortran, instrumented build that dumps the SoilOrg and SoilOrg_init entry and "
        "exit values; its printed outputs equal those of the plain build)"
    ),
    sources=(
        ("pools plus the day's rates, SomLit, LITC, SomLitC", "Soil/CERES_OrganicMatter/SoilOrg.for:763-786"),
        ("small pools to 0", "Soil/CERES_OrganicMatter/NCHECK_organic.for:35-55; SoilOrg.for:810"),
        ("profile totals", "Soil/CERES_OrganicMatter/SoilOrg.for:814-831"),
        ("surface litter (mulch) mass, nitrogen and carbon", "Soil/CERES_OrganicMatter/SoilOrg.for:845-854"),
        ("season mineralisation and immobilisation", "Soil/SoilUtilities/SoilNoPoBal.for:217-230"),
    ),
    deviates=(
        (
            "the profile totals and the day's mineralisation and immobilisation are summed by XLA, not "
            "left to right (REAL*4 rounding of the totals)",
            "the kernel runs in the precision of its inputs; the totals are outputs, not state of a rate",
            "tests/integration/test_soil_om_dssat.py tolerances",
        ),
        (
            "the mulch properties (MULCHLAYER: cover, thickness, albedo; the AM, EXTFAC, WATFAC averages "
            "of :836-844) are not formed",
            "they couple to the soil water and evaporation, which read no mulch here; the inputs refuse "
            "residue left on the surface, so the mulch stays empty",
            "sites/soil_om_inputs.py",
        ),
    ),
)
def soilorg_integr(state: SoilOmState, params: SoilOmParams, forcing_t: Any) -> SoilOmState:
    """``SoilOrg`` INTEGR (no forcing field read).

    Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for:757-865 (BSD-3).
    """
    del forcing_t
    c = params.coef()
    it = som_integration(
        fpool=state.fpool, fon=state.fon, ssomc=state.ssomc, ssome=state.ssome, dltfpool=state.dltfpool,
        dltfon=state.dltfon, dlthumc=state.dlthumc, dlthume=state.dlthume, dltsrf=state.dltsrf,
        dltsrfn=state.dltsrfn, mulchmass=state.mulchmass, mulchn=state.mulchn, c=c,
    )  # fmt: skip
    dt = state.fon.dtype
    mnr = jnp.asarray(state.som_flux.mnr, dt)
    imm = jnp.asarray(state.som_flux.imm, dt)
    flux = state.som_flux.replace(
        ssomc=it.ssomc0.astype(dt), litc=it.litc.astype(dt), somlitc=it.somlitc.astype(dt)
    )
    new = _integr_new(state, it)
    new.update(
        cumminer=state.cumminer + jnp.sum(mnr), cumimmob=state.cumimmob + jnp.sum(imm),
        cumncheck=state.cumncheck + it.n_gain, som_flux=flux,
    )  # fmt: skip
    names, vals = _replaced(state, new)
    return eqx.tree_at(lambda s: tuple(getattr(s, k) for k in names), state, vals)
