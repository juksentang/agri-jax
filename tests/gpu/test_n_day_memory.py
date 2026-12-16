"""GPU memory of the nitrogen day with computed soil nitrogen (``day_dssat486_n(..., soil_n="computed")``)
against the maize day: the gradient of the season's grain weight with respect to the cultivar's
potential kernel number ``G2`` for :data:`SAMPLES` parameter samples (``vmap`` of ``grad``), float64,
on one GPU, for both days on synthetic seasons of :data:`DAYS` days (the nitrogen day's of
``tests/unit/test_day_dssat486_n.py``, ``soil_inputs``; the maize day's of the nitrogen day's harness,
``synthetic_inputs(..., nitrogen=False)``, the same crop and weather).

Recorded (``<data-dir>/n/validation/n_day/n_mem.json``), not gated: the compiled programs' memory
(``memory_analysis``: arguments, outputs, temporaries) and the device's peak after each run; the ratio
of the nitrogen day's to the maize day's. Asserted: finite gradients of both days.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

_TESTS = Path(__file__).resolve().parents[1]
for p in (_TESTS, _TESTS / "integration"):  # the synthetic seasons of the unit and integration tiers
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

#: parameter samples of the gradient
SAMPLES = int(os.environ.get("AGRI_JAX_N_MEM_SAMPLES", "10000"))
#: days of the synthetic season
DAYS = 120

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the nitrogen day runs in float64")


def _with_g2(params: dict[str, Any], g2: Any) -> dict[str, Any]:
    crop = eqx.tree_at(lambda c: c.cultivar.g2, params["crop"], g2)
    return {**params, "crop": crop}


def _gradient(model: Any, params: dict[str, Any], forcing: Any, state: Any) -> tuple[Any, Any]:
    from agrijax.core import run

    def grain(g2: Any) -> Any:
        out = run(model, _with_g2(params, g2), forcing, state)
        return out["gwad"][-1, 0]

    g0 = jnp.asarray(params["crop"].cultivar.g2, jnp.float64)
    thetas = g0 * (1.0 + 0.1 * jnp.linspace(-1.0, 1.0, SAMPLES))
    fn = jax.jit(jax.vmap(jax.grad(grain)))
    return fn, thetas


def _measure(name: str, model: Any, params: Any, forcing: Any, state: Any) -> dict[str, Any]:
    fn, thetas = _gradient(model, params, forcing, state)
    compiled = fn.lower(thetas).compile()
    ma = compiled.memory_analysis()
    grads = np.asarray(compiled(thetas))
    dev = jax.devices()[0]
    stats = dev.memory_stats() or {}
    rec = {
        "name": name,
        "samples": SAMPLES,
        "days": DAYS,
        "device": str(dev.device_kind),
        "argument_bytes": int(getattr(ma, "argument_size_in_bytes", -1)),
        "output_bytes": int(getattr(ma, "output_size_in_bytes", -1)),
        "temp_bytes": int(getattr(ma, "temp_size_in_bytes", -1)),
        "peak_bytes_in_use": int(stats.get("peak_bytes_in_use", -1)),
        "finite": bool(np.all(np.isfinite(grads))),
        "grad_range": [float(np.min(grads)), float(np.max(grads))],
    }
    rec["program_bytes"] = rec["argument_bytes"] + rec["output_bytes"] + rec["temp_bytes"]
    return rec


def test_gradient_memory_against_the_maize_day(data_dir: Path) -> None:
    import day_dssat486_n_harness as h  # pyright: ignore[reportMissingImports]

    from agrijax.models.day_dssat486 import day_dssat486, day_outputs, day_processes
    from unit.test_day_dssat486_n import _compiled_soil, soil_inputs

    maize = day_dssat486(h.N_SLOT).compile(day_processes(h.N_SLOT), outputs=day_outputs(h.N_SLOT))
    mp, mf, ms = h.synthetic_inputs(7, 1.0, nitrogen=False)
    mf = jax.tree.map(lambda a: a[:DAYS], mf)
    rec_maize = _measure("maize", maize, mp, mf, ms)
    _, n_model = _compiled_soil(check=False)
    np_, nf, ns = soil_inputs(DAYS, fert="split_urea")
    rec_n = _measure("nitrogen_computed", n_model, np_, nf, ns)
    ratio = rec_n["program_bytes"] / rec_maize["program_bytes"]
    report = {"maize": rec_maize, "nitrogen": rec_n, "program_ratio": ratio}
    print(json.dumps(report, indent=1))
    d = data_dir / "n" / "validation" / "n_day"
    d.mkdir(parents=True, exist_ok=True)
    (d / "n_mem.json").write_text(json.dumps(report, indent=1))
    assert rec_maize["finite"] and rec_n["finite"], report
