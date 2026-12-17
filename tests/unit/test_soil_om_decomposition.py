"""``SoilOrg`` RATE (``agrijax.processes.soil_om``): the litter additions and the decomposition of the
litter and the humus, data-free.

* the entry ``soil_om.rate`` equals a plain-Python transcription of DSSAT-CSM v4.8.6.0
  ``SoilOrg.for:336-736`` (the Fortran layer loop with its branches) on 200 random states, f64 1e-12,
  padded layers included and untouched;
* the 5 kg/ha stop (``:571``): below 5 kg ha-1 of litter no decomposition, but ``CMF = WFSOM + 0.25``
  still (``:550``); below 1e-3 ``CMF = 1`` (``:662``);
* the immobilisation limit (``:611-616``): with no mineral nitrogen a litter poor in nitrogen does not
  decompose; the net release is ``MNR`` or ``IMM`` (never both) of each layer;
* finite gradients at zero pools, across the 5 kg/ha stop and in ``CNRF`` (``EXP`` on a clamped
  argument, C:N far above the critical ratio included); both precisions; the writes under
  ``AGRI_JAX_CHECK=1`` (the process wrapper checks them when the variable is set).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.iface.crop import CropResidueOut
from agrijax.iface.nitrogen import SoilNConc, SoilNInitial, SoilOmAdditions, SoilOmInitial
from agrijax.iface.surface import DssatSoilTemperature
from agrijax.processes.soil_om.decomposition import temp_factor
from agrijax.processes.soil_om.model import soilorg_rate
from agrijax.processes.soil_om.state import SoilOmParams, SoilOmState

pytestmark = pytest.mark.allow_skip(
    reason="the float64 cases need jax_enable_x64 (skipped in the float32 tier)"
)

NL = 8
NACT = 6


def _x64() -> bool:
    return bool(jax.config.read("jax_enable_x64"))


def _random(rng: np.random.Generator, *, fom_scale: float = 2000.0) -> dict[str, np.ndarray]:
    act = np.arange(NL) < NACT
    L = lambda x: np.where(act, x, 0.0)  # noqa: E731
    ll = L(rng.uniform(0.05, 0.15, NL))
    dul = L(ll + rng.uniform(0.1, 0.2, NL))
    sat = L(dul + rng.uniform(0.05, 0.15, NL))
    fpool = rng.uniform(0.0, 1.0, (NL, 3)) * rng.choice([0.0, 1e-4, 3.0, fom_scale], (NL, 1))
    return dict(
        dlayr=L(np.array([5, 10, 15, 15, 30, 30, 0, 0], float)),
        ll=ll,
        dul=dul,
        sat=sat,
        sw=L(rng.uniform(0.02, 1.0, NL) * sat),
        st=L(rng.uniform(-2.0, 40.0, NL)),
        no3=L(rng.uniform(0.0, 20.0, NL) * rng.choice([0.0, 1.0], NL)),
        nh4=L(rng.uniform(0.0, 5.0, NL)),
        kg2ppm=L(rng.uniform(0.3, 2.0, NL)),
        ph=L(rng.uniform(4.0, 8.5, NL)),
        fpool=fpool * act[:, None],
        fon=L(rng.uniform(0.0, 0.03, NL) * fpool.sum(1)),
        ssomc=L(rng.uniform(0.0, 3e4, NL)),
        ssome=L(rng.uniform(0.0, 3e3, NL)),
        sen_wt=np.r_[0.0, L(rng.uniform(0.0, 30.0, NL) * rng.choice([0.0, 1.0]))],
        sen_n=np.r_[0.0, L(rng.uniform(0.0, 0.5, NL))],
        res_wt=np.r_[0.0, L(rng.uniform(0.0, 500.0, NL))],
        res_n=np.r_[0.0, L(rng.uniform(0.0, 8.0, NL))],
        sen_frac=np.array([0.2, 0.7, 0.1]),
        res_frac=np.array([0.3, 0.55, 0.15]),
        swef=np.array(rng.uniform(0.5, 0.9)),
        dmod=np.array(rng.uniform(0.3, 1.0)),
        res_day=np.array(bool(rng.integers(0, 2))),
    )


def _inputs(d: dict[str, np.ndarray], dt) -> tuple[SoilOmState, SoilOmParams, SimpleNamespace]:
    a = lambda k: jnp.asarray(d[k], dt)  # noqa: E731
    params = SoilOmParams(
        initial=SoilOmInitial.zeros(NL, dt).replace(sen_frac=a("sen_frac"), dmod=a("dmod")),
        n_initial=SoilNInitial.zeros(NL, dt).replace(ph=a("ph")),
    )
    state = SoilOmState.zeros(NL, 1, dt).replace(
        fpool=a("fpool"), fon=a("fon"), ssomc=a("ssomc"), ssome=a("ssome"), swef=a("swef"), sw=a("sw"),
        soil_temp=DssatSoilTemperature(st=a("st"), srftemp=jnp.zeros((), dt)),
        soil_n_conc=SoilNConc(no3_ppm=a("no3"), nh4_ppm=a("nh4"), kg2ppm=a("kg2ppm")),
        residue=CropResidueOut(
            surface_dm=a("sen_wt")[:1], surface_n=a("sen_n")[:1], root_dm=a("sen_wt")[None, 1:],
            root_n=a("sen_n")[None, 1:], kind=jnp.zeros((1,), dt),
        ),
    )  # fmt: skip
    add = SoilOmAdditions.none(1, NL, dt)
    add = SoilOmAdditions(
        res_day=jnp.asarray(d["res_day"]), res_wt=a("res_wt"), res_n=a("res_n"), res_frac=a("res_frac"),
        restype=jnp.asarray(1, jnp.int32), cum_res_wt=add.cum_res_wt[0], cum_res_n=add.cum_res_n[0],
    )  # fmt: skip
    forcing = SimpleNamespace(dlayr=a("dlayr"), ll=a("ll"), dul=a("dul"), sat=a("sat"), additions=add)
    return state, params, forcing


def _fortran(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """SoilOrg.for:336-736, transcribed line by line (N only, no flood, no tillage)."""
    nlayr = int(np.sum(d["dlayr"] > 0))
    dltfpool = np.zeros((NL, 3))
    dltfon = np.zeros(NL)
    dlthumc = np.zeros(NL)
    dlthume = np.zeros(NL)
    mnr = np.zeros(NL + 1)
    imm = np.zeros(NL + 1)
    sen, sene = d["sen_wt"], d["sen_n"]
    if sum(sen) > 0.0:
        for L in range(nlayr):
            dltfon[L] += sene[L + 1]
            for k in range(3):
                dltfpool[L, k] += sen[L + 1] * d["sen_frac"][k]
    if d["res_day"]:
        for L in range(nlayr):
            dltfon[L] += d["res_n"][L + 1]
            for k in range(3):
                dltfpool[L, k] += d["res_wt"][L + 1] * d["res_frac"][k]
    rd = (0.2, 0.05, 0.0095)
    for L in range(nlayr):
        sw, ll, dul, sat = d["sw"][L], d["ll"][L], d["dul"][L], d["sat"][L]
        if sw <= dul:
            ad = ll * d["swef"] if L == 0 else ll
            wfsom = (sw - ad) / (dul - ad)
        else:
            wfsom = 1.0 - 0.5 * (sw - dul) / (sat - dul)
        phmin = d["ph"][L] / 3.0 - 1.1
        wfsom = max(min(wfsom, 1.0), 0.0)
        phmin = max(min(phmin, 1.0), 0.0)
        tfsom = max(min((d["st"][L] - 5.0) / 30.0, 1.0), 0.0)
        if d["st"][L] < 5.0:
            tfsom = 0.0
        snh4no3 = max(d["no3"][L] / d["kg2ppm"][L] + d["nh4"][L] / d["kg2ppm"][L], 0.0)
        fp = d["fpool"][L]
        fon = d["fon"][L]
        fom = fp[0] + fp[1] + fp[2]
        if fom >= 1e-3:
            cmf = max(min(wfsom + 0.25, 1.0), 0.0)
            cnr = 0.4 * fom / (fon + snh4no3) if fon + snh4no3 > 1e-6 else 25.0
            cnrf = min(math.exp(-0.693 * (cnr - 25.0) / 25.0), 1.0)
            decfact = 0.0 if fom < 5.0 else tfsom * wfsom * cnrf
            fomfrac = decfact * (fp[0] * rd[0] + fp[1] * rd[1] + fp[2] * rd[2]) / fom
            immobn = max(fomfrac * fom * (0.02 - fon / fom), 0.0)
            ni_avail = max(0.0, snh4no3)
            if immobn > ni_avail:
                red = ni_avail / immobn
                immobn = ni_avail
                fomfrac *= red
                decfact *= red
            dec = [fp[k] * decfact * rd[k] for k in range(3)]
            for k in range(3):
                dltfpool[L, k] -= dec[k]
            dltfom = sum(dec)
            dltni1 = immobn - fomfrac * fon
            dltfon[L] += dltni1
        else:
            fomfrac, cmf, dltni1, dltfom = 0.0, 1.0, 0.0, 0.0
        humfrac = 8.3e-5 * tfsom * cmf * d["dmod"] * phmin
        dlthumc[L] = -humfrac * d["ssomc"][L] + 0.2 * 0.4 * dltfom
        dltni2 = -humfrac * d["ssome"][L] + 0.2 * fomfrac * fon
        dlthume[L] = dltni2
        nnom = -dltni1 - dltni2
        if nnom >= 0.0:
            mnr[L + 1] = nnom
        else:
            imm[L + 1] = -nnom
    return dict(dltfpool=dltfpool, dltfon=dltfon, dlthumc=dlthumc, dlthume=dlthume, mnr=mnr, imm=imm)


@pytest.mark.allow_skip(reason="the transcription comparison runs in float64 (skipped in the float32 pass)")
def test_rate_equals_the_transcription_on_random_states() -> None:
    if not _x64():
        pytest.skip("needs float64")
    rng = np.random.default_rng(20261031)
    for _ in range(200):
        d = _random(rng)
        out = soilorg_rate(*_inputs(d, jnp.float64))
        want = _fortran(d)
        got = dict(
            dltfpool=out.dltfpool, dltfon=out.dltfon, dlthumc=out.dlthumc, dlthume=out.dlthume,
            mnr=out.som_flux.mnr, imm=out.som_flux.imm,
        )  # fmt: skip
        for k, w in want.items():
            g = np.asarray(got[k])
            np.testing.assert_allclose(g, w, rtol=1e-12, atol=1e-12, err_msg=k)
        assert np.all(np.asarray(out.dltfpool)[NACT:] == 0.0) and np.all(
            np.asarray(out.som_flux.mnr)[NACT + 1 :] == 0.0
        )
        mnr, imm = np.asarray(out.som_flux.mnr), np.asarray(out.som_flux.imm)
        assert np.all((mnr == 0.0) | (imm == 0.0)) and np.all(mnr >= 0.0) and np.all(imm >= 0.0)


def _one_layer(
    fom: float, *, no3: float = 5.0, fon_frac: float = 0.01, dt=jnp.float32
) -> dict[str, np.ndarray]:
    d = _random(np.random.default_rng(1))
    d["fpool"] = np.zeros((NL, 3))
    d["fpool"][:NACT] = np.array([0.2, 0.7, 0.1]) * fom
    d["fon"] = np.where(np.arange(NL) < NACT, fon_frac * fom, 0.0)
    d["no3"] = np.where(np.arange(NL) < NACT, no3, 0.0)
    d["nh4"] = np.zeros(NL)
    d["st"] = np.where(np.arange(NL) < NACT, 25.0, 0.0)
    d["sw"] = np.where(np.arange(NL) < NACT, d["dul"], 0.0)
    d["sen_wt"] = np.zeros(NL + 1)
    d["res_day"] = np.array(False)
    return d


@pytest.mark.parametrize("dt", [jnp.float32, jnp.float64])
def test_five_kg_stop_and_cmf(dt) -> None:
    if dt is jnp.float64 and not _x64():
        pytest.skip("needs float64")
    below = soilorg_rate(*_inputs(_one_layer(4.9), dt))
    above = soilorg_rate(*_inputs(_one_layer(5.1), dt))
    assert np.all(np.asarray(below.dltfpool) == 0.0)
    assert np.all(np.asarray(above.dltfpool)[:NACT] < 0.0)
    # with litter below 5 kg/ha the humus still sees CMF = WFSOM + 0.25 = 1 at DUL; below 1e-3 CMF = 1
    tiny = soilorg_rate(*_inputs(_one_layer(1e-4), dt))
    np.testing.assert_allclose(np.asarray(below.dlthumc), np.asarray(tiny.dlthumc), rtol=1e-6)


def test_immobilisation_limited_to_the_mineral_nitrogen() -> None:
    poor = soilorg_rate(*_inputs(_one_layer(2000.0, no3=0.0, fon_frac=0.001), jnp.float32))
    assert np.all(np.asarray(poor.dltfpool) == 0.0)  # REDFACT = 0: no decomposition
    rich = soilorg_rate(*_inputs(_one_layer(2000.0, no3=50.0, fon_frac=0.001), jnp.float32))
    assert np.all(np.asarray(rich.som_flux.imm)[1 : NACT + 1] > 0.0)


@pytest.mark.parametrize("dt", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("fom", [0.0, 5.0, 5.0001, 2000.0])
@pytest.mark.parametrize("fon_frac", [0.0, 0.016, 0.0001])
def test_gradients_finite(dt, fom: float, fon_frac: float) -> None:
    """Zero pools, the 5 kg/ha stop and the C:N factor (CNR = 25 at fon_frac 0.016, CNR >> 25 at
    1e-4): every derivative of the day's rates with respect to the pools and the soil is finite."""
    if dt is jnp.float64 and not _x64():
        pytest.skip("needs float64")
    d = _one_layer(fom, no3=0.0 if fom == 0.0 else 1.0, fon_frac=fon_frac)
    state, params, forcing = _inputs(d, dt)

    def f(fpool, fon, ssomc, sw, st, no3):
        s = state.replace(
            fpool=fpool, fon=fon, ssomc=ssomc, sw=sw, soil_temp=state.soil_temp.replace(st=st),
            soil_n_conc=state.soil_n_conc.replace(no3_ppm=no3),
        )  # fmt: skip
        o = soilorg_rate.fn(s, params, forcing)
        return jnp.sum(o.dltfpool) + jnp.sum(o.dlthumc) + jnp.sum(o.som_flux.mnr) - jnp.sum(o.som_flux.imm)

    args = (state.fpool, state.fon, state.ssomc, state.sw, state.soil_temp.st, state.soil_n_conc.no3_ppm)
    grads = jax.grad(f, argnums=tuple(range(6)))(*args)
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g)))


def test_temperature_factor() -> None:
    t = np.asarray(temp_factor(jnp.asarray([-5.0, 4.99, 5.0, 20.0, 35.0, 50.0])))
    np.testing.assert_allclose(t, [0.0, 0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-7)
