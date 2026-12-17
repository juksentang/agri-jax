"""value guards of the nitrogen day with computed soil nitrogen
(:func:`agrijax.models.day_dssat486_n.day_dssat486_n` with ``soil_n="computed"``) on three synthetic
seasons of :func:`tests.unit.test_day_dssat486_n.soil_inputs` (120 days, float64): no fertiliser, a
split urea application (days 2 and 41, incorporated) and an incorporated residue (day 11).

Each season's end-of-season values are pinned (:data:`PINS`, measured on the committed code; a change
of any of them is a change of the model's numbers and must be explained in the commit that makes it),
with structural checks: the fertiliser total is the applied nitrogen, no fertiliser leaves it 0, the
residue enters the litter on its day.
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
import pytest

from agrijax.core import run

from .test_day_dssat486_n import _compiled_soil, soil_inputs

pytestmark = [
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the pinned seasons run in float64"),
    pytest.mark.allow_skip(reason="float64 seasons, skipped in the float32 tier"),
]

N_DAYS = 120
SEASONS: dict[str, dict[str, Any]] = {
    "no_fertiliser": {"fert": "none"},
    "split_urea": {"fert": "split_urea"},
    "incorporated_residue": {"fert": "none", "residue": True},
}
#: relative tolerance of a pinned value (one season of float64 arithmetic on another CPU; the pins hold
#: with XLA_FLAGS=--xla_cpu_max_isa=AVX2 and =SSE4_2 as with the node's AVX-512)
RTOL = 1e-9
#: the pinned end-of-season values of each season (measured on the committed code, float64 on a
#: CPU node of the cluster)
PINS: dict[str, dict[str, float]] = {
    "incorporated_residue": {
        "gwad": 4427.5615747990005,
        "cwad": 13549.24432971538,
        "wtnup": 14.467330618882597,
        "soil_mineral_n": 12.066034457454318,
        "urea": 0.0,
        "cumsumfert": 0.0,
        "cminern": 70.5279617855363,
        "cimmobn": 0.5542194736591096,
        "cnitrify": 85.5932730523598,
        "cleach": 1.816125003470061,
        "cnox": 0.5005597913519174,
        "totaml": 0.0,
        "organic_n": 13367.957868693213,
        "st1_mean": 26.415925,
    },
    "no_fertiliser": {
        "gwad": 4006.614171247841,
        "cwad": 12864.052258162612,
        "wtnup": 13.162470947749819,
        "soil_mineral_n": 11.411163121443781,
        "urea": 0.0,
        "cumsumfert": 0.0,
        "cminern": 56.70529489897096,
        "cimmobn": 0.5596520107848598,
        "cnitrify": 73.11746828530026,
        "cleach": 1.8382373373818406,
        "cnox": 0.4711676411304544,
        "totaml": 0.0,
        "organic_n": 13357.671612456352,
        "st1_mean": 26.41533333333333,
    },
    "split_urea": {
        "gwad": 4740.037292306325,
        "cwad": 14208.972396110748,
        "wtnup": 18.68253537621312,
        "soil_mineral_n": 91.72689408378974,
        "urea": 6.440413945884898e-07,
        "cumsumfert": 140.0,
        "cminern": 55.00932171814313,
        "cimmobn": 0.6321619889995941,
        "cnitrify": 183.22019383298758,
        "cleach": 1.8581287596272265,
        "cnox": 0.9928493042990242,
        "totaml": 0.0,
        "organic_n": 13357.74413562618,
        "st1_mean": 26.427158333333335,
    },
}


def _season(name: str) -> dict[str, Any]:
    params, forcing, state = soil_inputs(N_DAYS, **SEASONS[name])
    _, model = _compiled_soil()
    out = jax.jit(lambda p, f, s: run(model, p, f, s))(params, forcing, state)
    return jax.tree.map(np.asarray, out)


def _values(o: dict[str, Any]) -> dict[str, float]:
    ni, om = o["solutes"], o["soil_om"]
    last = -1
    return {
        "gwad": float(o["gwad"][last, 0]),
        "cwad": float(o["cwad"][last, 0]),
        "wtnup": float(o["wtnup"][last, 0]),
        "soil_mineral_n": float(o["sno3"][last].sum() + o["snh4"][last].sum()),
        "urea": float(ni.urea[last].sum()),
        "cumsumfert": float(ni.cumsumfert[last]),
        "cminern": float(ni.cminern[last]),
        "cimmobn": float(ni.cimmobn[last]),
        "cnitrify": float(ni.cnitrify[last]),
        "cleach": float(ni.cleach[last]),
        "cnox": float(ni.cnox[last]),
        "totaml": float(ni.totaml[last]),
        "organic_n": float(om.tsome[last] + om.tlite[last]),
        "st1_mean": float(o["st"][:, 0].mean()),
    }


@pytest.fixture(scope="module")
def seasons() -> dict[str, dict[str, Any]]:
    return {name: _season(name) for name in SEASONS}


@pytest.mark.parametrize("name", sorted(SEASONS))
def test_pinned_season_values(seasons, name) -> None:
    got = _values(seasons[name])
    print(name, got)
    assert all(np.isfinite(v) for v in got.values()), got
    want = PINS.get(name)
    assert want is not None, f"no pinned values for {name}: {got}"
    assert set(got) == set(want)
    for k, v in want.items():
        assert got[k] == pytest.approx(v, rel=RTOL, abs=1e-12), (name, k, got[k], v)


def test_structure_of_the_seasons(seasons) -> None:
    none, urea, res = (seasons[k] for k in ("no_fertiliser", "split_urea", "incorporated_residue"))
    assert float(none["solutes"].cumsumfert[-1]) == 0.0
    # urea 30 + nitrate 5 kg N ha-1 in each of the top two layers, twice
    assert float(urea["solutes"].cumsumfert[-1]) == pytest.approx(140.0, rel=1e-12)
    assert float(urea["wtnup"][-1, 0]) > float(none["wtnup"][-1, 0])
    # the residue of day 11 enters the litter (FON) on its day, not the day before
    fon_res, fon_none = res["soil_om"].fon.sum(-1), none["soil_om"].fon.sum(-1)
    assert np.array_equal(fon_res[:10], fon_none[:10])
    assert fon_res[10] > fon_none[10] + 10.0
    for o in seasons.values():
        for leaf in jax.tree_util.tree_leaves(o):
            assert np.all(np.isfinite(np.asarray(leaf, dtype=float))), "a non-finite output"
