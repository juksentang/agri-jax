"""The nitrogen ledger (``agrijax.core.ledger_n``).

* a synthetic transfer chain (fertiliser -> urea -> ammonium -> nitrate -> leaching and uptake,
  mineralisation from an organic pool as a transfer) closes to 1e-10 kg ha-1 in float64 and, with
  the compensated sums, to the float32 tolerance over a long run;
* under ``AGRI_JAX_CHECK=1`` a leak (a channel left out) and a transfer that does not net to zero
  raise inside ``jit``, ``scan`` and ``vmap``; without the check they are only reported;
* declarations: channels both in and out are refused; a ledger whose channels differ from the
  entry's is refused at trace time.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array

from agrijax.core.ledger_n import NitrogenLedger, nitrogen_ledger
from agrijax.core.process import CHECK_ENV
from agrijax.core.state import State, field

pytestmark = pytest.mark.allow_skip(
    reason="the float64 cases need jax_enable_x64 (skipped in the float32 tier)"
)

X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="float64 needs x64")


class Chain(State):
    """Pools and the day's flows of a toy nitrogen chain [kg ha-1]."""

    urea: Array = field(dims=(), unit="kg ha-1")
    nh4: Array = field(dims=(), unit="kg ha-1")
    no3: Array = field(dims=(), unit="kg ha-1")
    org: Array = field(dims=(), unit="kg ha-1")
    fert: Array = field(dims=(), unit="kg ha-1 d-1")
    leach: Array = field(dims=(), unit="kg ha-1 d-1")
    uptake: Array = field(dims=(), unit="kg ha-1 d-1")
    miner: Array = field(dims=(), unit="kg ha-1 d-1")
    miner_lost: Array = field(dims=(), unit="kg ha-1 d-1")


class World(State):
    chain: Chain
    ledger: dict[str, NitrogenLedger]


def _chain_day(c: Chain, t: Array, leak: float) -> Chain:
    fert = jnp.where(t % 30 == 0, 50.0, 0.0).astype(c.urea.dtype)
    hyd = 0.3 * c.urea
    nit = 0.1 * c.nh4
    miner = 0.002 * c.org
    leach = 0.05 * c.no3
    uptake = 0.02 * c.no3
    return c.replace(
        urea=c.urea + fert - hyd,
        nh4=c.nh4 + hyd - nit + miner,
        no3=c.no3 + nit - leach - uptake + leak,
        org=c.org - miner,
        fert=fert,
        leach=leach,
        uptake=uptake,
        miner=miner,
        miner_lost=miner,
    )


def _setup(dtype, *, leak: float = 0.0, bad_transfer: bool = False):
    led = nitrogen_ledger(
        pools={"urea": "chain.urea", "nh4": "chain.nh4", "no3": "chain.no3", "organic": "chain.org"},
        inflows={"fertiliser": "chain.fert"},
        outflows={"leaching": "chain.leach", "uptake": "chain.uptake"},
        transfers={"mineralisation": ("chain.miner", "chain.miner_lost")},
        at="ledger.n",
    )
    c0 = Chain(
        urea=jnp.asarray(0.0, dtype), nh4=jnp.asarray(5.0, dtype), no3=jnp.asarray(10.0, dtype),
        org=jnp.asarray(5000.0, dtype), fert=jnp.asarray(0.0, dtype), leach=jnp.asarray(0.0, dtype),
        uptake=jnp.asarray(0.0, dtype), miner=jnp.asarray(0.0, dtype), miner_lost=jnp.asarray(0.0, dtype),
    )  # fmt: skip
    ledger = NitrogenLedger.init(
        {"urea": c0.urea, "nh4": c0.nh4, "no3": c0.no3, "organic": c0.org},
        inflows=["fertiliser"],
        outflows=["leaching", "uptake"],
        transfers=["mineralisation"],
    )
    w0 = World(chain=c0, ledger={"n": ledger})

    def body(w: World, t: Array) -> tuple[World, None]:
        c = _chain_day(w.chain, t, leak)
        if bad_transfer:
            c = c.replace(miner_lost=c.miner_lost * 0.5)
        w = w.replace(chain=c)
        return led.fn(w, None, None), None

    return w0, body


@X64
def test_closes_in_float64() -> None:
    w0, body = _setup(jnp.float64)
    w, _ = jax.lax.scan(body, w0, jnp.arange(365))
    led = w.ledger["n"]
    assert float(jnp.abs(led.closure())) <= 1e-10
    assert float(led.max_abs_residual) <= 1e-10
    assert float(led.max_abs_transfer) == 0.0
    assert float(led.total_in()["fertiliser"]) == pytest.approx(13 * 50.0)


def test_closes_in_float32_with_compensation() -> None:
    w0, body = _setup(jnp.float32)
    w, _ = jax.lax.scan(body, w0, jnp.arange(3650))
    led = w.ledger["n"]
    # the toy chain's own float32 pool updates drift by a few ulp of the 5000 kg ha-1 storage a day
    assert float(jnp.abs(led.closure())) <= 0.2
    assert float(led.max_abs_residual) <= 1e-2
    ch = led.inflow["fertiliser"]
    assert float(ch.total + ch.comp) == pytest.approx(122 * 50.0, rel=1e-7)


def test_leak_raises_under_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CHECK_ENV, "1")
    w0, body = _setup(jnp.float32, leak=0.01)
    with pytest.raises(Exception, match=r"nitrogen ledger at 'ledger\.n' does not close"):
        jax.block_until_ready(jax.jit(lambda w: jax.lax.scan(body, w, jnp.arange(5))[0])(w0))
    # vmap over samples
    ws = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), w0)
    with pytest.raises(Exception, match="does not close"):
        jax.block_until_ready(jax.vmap(lambda w: jax.lax.scan(body, w, jnp.arange(5))[0])(ws))
    monkeypatch.setenv(CHECK_ENV, "0")
    w0, body = _setup(jnp.float32, leak=0.01)  # a fresh body: scan caches the traced one
    w, _ = jax.jit(lambda w: jax.lax.scan(body, w, jnp.arange(5)))(w0)
    # the 0.01 leak read back through pools of about 5000: one float32 ulp there is 4.9e-4, and with
    # x64 off the ledger sums carry it too, so allow five steps of it (x64 on gives 0.01 to 5 %)
    assert float(w.ledger["n"].max_abs_residual) == pytest.approx(0.01, abs=5 * 4.9e-4)


def test_transfer_gap_raises_under_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CHECK_ENV, "1")
    w0, body = _setup(jnp.float32, bad_transfer=True)
    with pytest.raises(Exception, match="a transfer does not net to zero"):
        jax.block_until_ready(jax.jit(lambda w: jax.lax.scan(body, w, jnp.arange(5))[0])(w0))


def test_declarations() -> None:
    with pytest.raises(ValueError, match="both in and out"):
        nitrogen_ledger(pools={"a": "x"}, inflows={"f": "y"}, outflows={"f": "z"})
    w0, _ = _setup(jnp.float32)
    led = nitrogen_ledger(pools={"urea": "chain.urea"}, inflows={}, outflows={}, at="ledger.n")
    with pytest.raises(ValueError, match="differ from the entry"):
        led.fn(w0, None, None)
    assert "ledger.n" in led.writes
    assert eqx.is_array(w0.ledger["n"].storage)
