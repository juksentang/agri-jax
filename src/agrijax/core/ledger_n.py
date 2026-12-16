"""Nitrogen ledger: cumulative inputs, outputs and internal transfers as state, and a daily closure
residual, in kg N ha-1.

``ledger.nitrogen`` is a :class:`NitrogenLedger`, updated every day by the framework entry
:func:`nitrogen_ledger` (placed last in the day, the ``ledger`` phase), built like the water ledger
(:func:`agrijax.core.ledger.water_ledger`) and reusing its channel record
:class:`~agrijax.core.ledger.LedgerChannel`, its accumulator dtype and its compensated sum:

* the cumulative total of every **inflow** (fertiliser nitrate, ammonium and urea, residue and
  senescence N, ...) and **outflow** channel (plant uptake, leaching, N2 and N2O of the
  denitrification, NO, N2O of the nitrification, NH3 volatilisation, ...), each a scalar or one
  value per crop slot;
* the **storage** by pool (inorganic nitrate, ammonium, urea; organic pools), and their sum at the
  end of the day;
* the **transfers** between pools that the ledger sees inside its storage (mineralisation,
  immobilisation): each a pair ``(into, out_of)`` of daily amounts that must be equal, accumulated
  both ways and checked to net zero;
* the daily residual ``residual = dS - (in - out)`` (``S`` the summed storage) and its running
  maximum.

A ledger whose storage holds only the inorganic pools lists the mineralisation as an inflow and
the immobilisation as an outflow instead: which flows are transfers depends on the storage the
assembly gives it.

Accumulators are float64 whenever JAX runs with x64 enabled; in a float32 run every cumulative total
carries a Neumaier compensation term. The closure tolerance follows the precision of the model's
pools (float32 pools in an x64 run are checked with the float32 tolerance).
Under ``AGRI_JAX_CHECK=1`` the entry asserts per-day closure
``|residual| <= atol + rtol * scale`` (``scale`` = storage plus the day's gross flows) and
``|into - out_of| <= atol + rtol * |into|`` for every transfer, with :func:`equinox.error_if`, so the
check also runs inside ``jit``, ``scan`` and ``vmap``. The check is decided at trace time. (The unit
metadata of :class:`~agrijax.core.ledger.LedgerChannel`, shared with the water ledger, reads cm;
here every amount is kg N ha-1.)
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array

from agrijax.core.coefficients import numerical_guard
from agrijax.core.ledger import Channel, LedgerChannel, _neumaier, ledger_dtype
from agrijax.core.process import Process, check_enabled, process
from agrijax.core.state import State, field, get_path, set_path

__all__ = ["NitrogenLedger", "nitrogen_ledger"]

#: default closure tolerances under ``AGRI_JAX_CHECK=1``: ``|residual| <= atol + rtol * scale``
_ATOL_F64: float = numerical_guard(
    "ledger_n.atol_f64", 1e-10, "absolute N closure tolerance in float64 [kg ha-1]"
)
_RTOL_F64: float = numerical_guard("ledger_n.rtol_f64", 1e-12, "relative N closure tolerance in float64")
_ATOL_F32: float = numerical_guard(
    "ledger_n.atol_f32", 1e-4, "absolute N closure tolerance in float32 [kg ha-1]"
)
_RTOL_F32: float = numerical_guard("ledger_n.rtol_f32", 1e-6, "relative N closure tolerance in float32")


def _zeros(ch: Mapping[str, tuple[int, ...]] | Iterable[str], dt: Any) -> dict[str, LedgerChannel]:
    shapes = dict(ch) if isinstance(ch, Mapping) else {str(n): () for n in ch}
    for k, v in shapes.items():
        if len(tuple(v)) > 1:
            raise ValueError(f"channel {k!r}: a scalar or one value per crop slot, got shape {v}")
    return {
        k: LedgerChannel(total=jnp.zeros(tuple(v), dt), comp=jnp.zeros(tuple(v), dt))
        for k, v in shapes.items()
    }


class NitrogenLedger(State):
    """Cumulative nitrogen inputs, outputs and transfers [kg N ha-1], storage by pool and the daily
    closure residual."""

    inflow: dict[str, LedgerChannel]
    outflow: dict[str, LedgerChannel]
    transfer_in: dict[str, LedgerChannel]
    transfer_out: dict[str, LedgerChannel]
    pools: dict[str, Array] = field(
        dims=(), unit="kg ha-1", description="storage of each pool at the end of the day"
    )
    storage0: Array = field(dims=(), unit="kg ha-1", description="storage at the start of the run")
    storage: Array = field(dims=(), unit="kg ha-1", description="storage at the end of the last closed day")
    residual: Array = field(dims=(), unit="kg ha-1", description="last day's dS - (in - out)")
    max_abs_residual: Array = field(
        dims=(), unit="kg ha-1", description="max |residual| over the closed days"
    )
    max_abs_transfer: Array = field(
        dims=(), unit="kg ha-1", description="max |into - out_of| of a transfer over the closed days"
    )

    @classmethod
    def init(
        cls,
        pools0: Mapping[str, Any],
        *,
        inflows: Mapping[str, tuple[int, ...]] | Iterable[str],
        outflows: Mapping[str, tuple[int, ...]] | Iterable[str],
        transfers: Iterable[str] = (),
    ) -> NitrogenLedger:
        """A zero ledger with the given channels (``{name: shape}`` or names for scalars), the
        transfers by name and the initial storage by pool (each pool's total, a scalar)."""
        dt = ledger_dtype()
        pools = {k: jnp.asarray(v, dt) for k, v in pools0.items()}
        s0 = sum(pools.values(), jnp.zeros((), dt))
        z = jnp.zeros((), dt)
        names = tuple(transfers)
        return cls(
            inflow=_zeros(inflows, dt),
            outflow=_zeros(outflows, dt),
            transfer_in=_zeros(names, dt),
            transfer_out=_zeros(names, dt),
            pools=pools,
            storage0=s0,
            storage=s0,
            residual=z,
            max_abs_residual=z,
            max_abs_transfer=z,
        )

    def total_in(self) -> dict[str, Array]:
        """Compensated cumulative inflow per channel."""
        return {k: v.value for k, v in self.inflow.items()}

    def total_out(self) -> dict[str, Array]:
        """Compensated cumulative outflow per channel."""
        return {k: v.value for k, v in self.outflow.items()}

    def closure(self) -> Array:
        """Whole-run residual ``storage - storage0 - (sum in - sum out)`` [kg ha-1]."""
        z = jnp.zeros((), self.storage.dtype)
        tin = sum((jnp.sum(v) for v in self.total_in().values()), z)
        tout = sum((jnp.sum(v) for v in self.total_out().values()), z)
        return (self.storage - self.storage0) - (tin - tout)


def _channel_reads(ch: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    for v in ch.values():
        for x in v if isinstance(v, tuple) else (v,):
            if isinstance(x, str):
                out.append(x)
    return out


def _value(ch: Channel, state: Any, params: Any, forcing_t: Any) -> Any:
    return get_path(state, ch) if isinstance(ch, str) else ch(state, params, forcing_t)


def nitrogen_ledger(
    *,
    pools: Mapping[str, Channel],
    inflows: Mapping[str, Channel],
    outflows: Mapping[str, Channel],
    transfers: Mapping[str, tuple[Channel, Channel]] | None = None,
    reads: Iterable[str] = (),
    at: str = "ledger.nitrogen",
    atol: float | None = None,
    rtol: float | None = None,
    name: str = "ledger.close_n",
) -> Process:
    """The daily nitrogen ledger entry: accumulate every channel and transfer, compute the residual,
    check closure.

    Parameters
    ----------
    pools:
        ``{pool: end-of-day amount}`` [kg N ha-1] (summed over the layers when an array), each a
        state path or a callable ``(state, params, forcing_t) -> Array``.
    inflows, outflows:
        ``{channel: daily amount}`` [kg N ha-1 d-1], each a state path or a callable (summed over
        layers when an array of more than one value per crop slot is returned: give per-layer
        amounts already summed).
    transfers:
        ``{name: (into, out_of)}``: the daily amount a pool of the storage gains and the amount
        another loses by the same flow (both >= 0, equal when the flow conserves nitrogen).
    reads:
        State paths read by the callables (string channels are added automatically).
    at:
        Path of the :class:`NitrogenLedger` in the state.
    atol, rtol:
        Closure tolerance under ``AGRI_JAX_CHECK=1``. Defaults: ``1e-10`` kg ha-1 and ``1e-12`` in
        float64, ``1e-4`` kg ha-1 and ``1e-6`` in float32.
    name:
        Entry name (default ``"ledger.close_n"``).
    """
    inflows, outflows = dict(inflows), dict(outflows)
    transfers = dict(transfers or {})
    pools = dict(pools)
    overlap = sorted(set(inflows) & set(outflows))
    if overlap:
        raise ValueError(f"channels both in and out: {overlap}")
    all_reads = (
        *_channel_reads(pools),
        *_channel_reads(inflows),
        *_channel_reads(outflows),
        *_channel_reads(transfers),
        *reads,
        at,
    )

    def close(state: Any, params: Any, forcing_t: Any) -> Any:
        """Accumulate the day's nitrogen channels and transfers into the ledger and compute the
        closure residual.

        Source: nitrogen mass balance dS = in - out; Neumaier (1974) compensated summation.
        """
        led: NitrogenLedger = get_path(state, at)
        dt = led.storage.dtype
        if (
            set(led.inflow) != set(inflows)
            or set(led.outflow) != set(outflows)
            or set(led.transfer_in) != set(transfers)
            or set(led.pools) != set(pools)
        ):
            raise ValueError(
                f"ledger channels in={sorted(led.inflow)} out={sorted(led.outflow)} "
                f"transfers={sorted(led.transfer_in)} pools={sorted(led.pools)} differ from the entry's "
                f"in={sorted(inflows)} out={sorted(outflows)} transfers={sorted(transfers)} "
                f"pools={sorted(pools)}"
            )

        def total(x: Any) -> Array:
            return jnp.sum(jnp.asarray(x, dt))

        def flow(x: Any, shape: tuple[int, ...]) -> Array:
            a = jnp.asarray(x, dt)
            return a if a.shape == shape else jnp.sum(a)

        raw_pools = {k: _value(v, state, params, forcing_t) for k, v in pools.items()}
        # the tolerance follows the model's precision (a float32 model in an x64 run: float32's)
        model64 = all(jnp.asarray(v).dtype == jnp.float64 for v in raw_pools.values())
        pool_new = {k: total(v) for k, v in raw_pools.items()}
        zero = jnp.zeros((), dt)
        s_new = sum(pool_new.values(), zero)
        d_in = {
            k: flow(_value(v, state, params, forcing_t), led.inflow[k].total.shape)
            for k, v in inflows.items()
        }
        d_out = {
            k: flow(_value(v, state, params, forcing_t), led.outflow[k].total.shape)
            for k, v in outflows.items()
        }
        t_in = {k: total(_value(a, state, params, forcing_t)) for k, (a, _) in transfers.items()}
        t_out = {k: total(_value(b, state, params, forcing_t)) for k, (_, b) in transfers.items()}
        day_in = sum((jnp.sum(v) for v in d_in.values()), zero)
        day_out = sum((jnp.sum(v) for v in d_out.values()), zero)
        residual = (s_new - led.storage) - (day_in - day_out)
        gap = (
            jnp.max(jnp.stack([jnp.abs(t_in[k] - t_out[k]) for k in transfers]), initial=0.0)
            if transfers
            else zero
        )
        if check_enabled():
            eps64 = dt == jnp.float64 and model64
            a = (_ATOL_F64 if eps64 else _ATOL_F32) if atol is None else atol
            r = (_RTOL_F64 if eps64 else _RTOL_F32) if rtol is None else rtol
            gross = sum((jnp.sum(jnp.abs(v)) for v in (*d_in.values(), *d_out.values())), zero)
            scale = jnp.abs(s_new) + gross
            residual = eqx.error_if(
                residual,
                ~(jnp.abs(residual) <= a + r * scale),
                f"nitrogen ledger at {at!r} does not close: |dS - (in - out)| > {a} + {r} * scale",
            )
            if transfers:
                tscale = sum((jnp.abs(v) for v in t_in.values()), zero)
                gap = eqx.error_if(
                    gap,
                    ~(gap <= a + r * tscale),
                    f"nitrogen ledger at {at!r}: a transfer does not net to zero "
                    f"(|into - out_of| > {a} + {r} * scale)",
                )

        def add(ch: LedgerChannel, x: Array) -> LedgerChannel:
            t, comp = _neumaier(ch.total, ch.comp, x)
            return LedgerChannel(total=t, comp=comp)

        new = led.replace(
            inflow={k: add(led.inflow[k], x) for k, x in d_in.items()},  # static, over the channels
            outflow={k: add(led.outflow[k], x) for k, x in d_out.items()},
            transfer_in={k: add(led.transfer_in[k], x) for k, x in t_in.items()},
            transfer_out={k: add(led.transfer_out[k], x) for k, x in t_out.items()},
            pools=pool_new,
            storage=s_new,
            residual=residual,
            max_abs_residual=jnp.maximum(led.max_abs_residual, jnp.abs(residual)),
            max_abs_transfer=jnp.maximum(led.max_abs_transfer, gap),
        )
        return set_path(state, at, new)

    return process(
        close,
        reads=tuple(dict.fromkeys(all_reads)),
        writes=(at,),
        name=name,
        register=False,
        source="nitrogen ledger (framework primitive, no reference equation)",
    )
