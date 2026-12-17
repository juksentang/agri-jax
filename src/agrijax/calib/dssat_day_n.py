"""Batched evaluation of the DSSAT-CSM v4.8.6.0 day with nitrogen on for cultivar calibration.

:class:`NDaySimulator` is the :class:`~agrijax.calib.dssat_day.DaySimulator` of the nitrogen day with the
soil nitrogen computed (:func:`agrijax.models.day_dssat486_n.day_dssat486_n` with ``soil_n="computed"``:
the CERES soil organic matter, the inorganic soil nitrogen and the soil temperature simulated beside the
maize day) on the run objects of :func:`agrijax.sites.ceres_n_free_run.ceres_n_free_run_inputs`. The
entries, the season readout, the censoring, the batching (runs grouped by soil layer count and
``MESEV``, each group run over its longest season plus ``pad_days`` days), the chunking, the per-treatment
loss and the statistics are the base class's; this class builds the nitrogen day's program instead of
the maize day's. The run objects pad their own forcing (:meth:`~agrijax.sites.ceres_n_free_run.
CeresNFreeRun.forcing`: nothing is applied on a padded day). A run's last real day is its season's last
day plus up to ``pad_days`` real days of its extension (``extend_days``: the real weather after the
season, harvest at maturity); the readout reads the season's own days, never a padded day, and no run of
a group reads another.

The soil properties are the runs' own (:attr:`~agrijax.sites.ceres_n_free_run.CeresNFreeRun.
soilprop_form`): the series of the slot (the replayed or the static soil) or ``SOILDYN`` computed in the
day (``soilprop="computed"``); every run of the simulator has the same form.

The parameter space is the base class's default (the six ``MZCER048.CUL`` coefficients) or any space of
cultivar coefficients (``"cultivar.<name>"``, e.g. the opt-in nitrogen space of
:mod:`agrijax.calib.ceres_n` once wired); soil values (:func:`agrijax.calib.soil.soil_space`) are refused:
the soil writer of the maize day does not know the nitrogen day's soil records.

Source: DSSAT-CSM v4.8.6.0 Soil/SOIL.for:127-167, Soil/Inorganic_N/SOILNI.for,
Soil/CERES_OrganicMatter/SoilOrg.for, Plant/CERES-Maize/MZ_CERES.for:638, 661, 740, BSD-3.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from agrijax.calib.dssat_day import (
    CROP_OUT_NAMES,
    PAD_DAYS,
    DaySimulator,
    Entry,
    _coordinates,
    _gather_one,
    _gather_season,
)

__all__ = ["SOIL_N", "NDaySimulator"]

#: the soil nitrogen of the nitrogen day this simulator runs (passed explicitly to every function of
#: :mod:`agrijax.models.day_dssat486_n`): simulated by the soil modules
SOIL_N = "computed"


class NDaySimulator(DaySimulator):
    """The nitrogen day on samples ``(theta, treatment)`` (module docstring; the interface of
    :class:`~agrijax.calib.dssat_day.DaySimulator`). ``runs`` are
    :class:`~agrijax.sites.ceres_n_free_run.CeresNFreeRun`. Needs ``jax_enable_x64`` (the nitrogen day
    runs in float64) unless ``dtype`` stores the inputs in float32."""

    def __init__(
        self,
        runs: Sequence[Any],
        entries: Sequence[Sequence[Entry]],
        *,
        space: Any = None,
        sites: Sequence[str] | None = None,
        soil: Sequence[Any] | None = None,
        pad_days: int = PAD_DAYS,
        devices: Sequence[Any] | None = None,
        dtype: Any = None,
        readout: str = "season",
    ) -> None:
        super().__init__(
            runs,
            entries,
            space=space,
            sites=sites,
            soil=soil,
            pad_days=pad_days,
            devices=devices,
            dtype=dtype,
            readout=readout,
        )

    def _build(
        self,
        runs: Sequence[Any],
        entries: Sequence[Sequence[Entry]],
        *,
        space: Any,
        sites: Sequence[str] | None,
        soil: Sequence[Any] | None,
        pad_days: int,
        devices: Sequence[Any] | None,
        dtype: Any,
    ) -> None:
        """The base class's build (groups, padded forcing of every run, entry tables) on the nitrogen
        day's run objects, after refusing a space that writes soil values."""
        from agrijax.calib.dssat_day import default_space
        from agrijax.calib.space import ParamBlocks

        blocks = ParamBlocks.of(default_space() if space is None else space)
        for site in [None, *blocks.per_site]:
            kinds = {k for k, _, _ in _coordinates(blocks.space_of(site))}
            if "soil" in kinds:
                raise ValueError(
                    "NDaySimulator: soil values cannot be calibrated on the nitrogen day "
                    "(its soil records are not written by agrijax.calib.day_soil); use cultivar coefficients"
                )
        if soil is not None and any(m is not None for m in soil):
            raise ValueError("NDaySimulator: soil layer maps are not used on the nitrogen day (soil=None)")
        forms = {getattr(r, "soilprop_form", "series") for r in runs}
        if len(forms) > 1:
            raise ValueError(f"NDaySimulator: the runs mix the soil properties' forms {sorted(forms)}")
        self.soilprop_form = forms.pop() if forms else "series"
        super()._build(
            runs,
            entries,
            space=space,
            sites=sites,
            soil=None,
            pad_days=pad_days,
            devices=devices,
            dtype=dtype,
        )

    def _sim_fn(
        self, g: tuple[int, str], forcing_hook: Callable[..., Any] | None = None
    ) -> Callable[..., Any]:
        """``sim(inputs, tab, theta [S, P], tid [S]) -> [S, E]`` of group ``g`` (traceable), as
        :meth:`DaySimulator._sim_fn <agrijax.calib.dssat_day.DaySimulator._sim_fn>` builds it, on the
        nitrogen day (``soil_n="computed"``) with the group's ``MESEV``."""
        import equinox as eqx
        import jax
        import jax.numpy as jnp

        from agrijax.core.state import get_path
        from agrijax.models.day_dssat486 import day_outputs
        from agrijax.models.day_dssat486_n import N_SLOT, day_dssat486_n, n_day_processes
        from agrijax.processes.crop.ceres_maize import plantgro_outputs

        water = self.water[g]
        plan = self.plans[g]
        day_out = day_outputs(N_SLOT)
        names_out = (*CROP_OUT_NAMES, *water)
        season = self.readout == "season"

        def outputs(state: Any, params: Any, forcing_t: Any) -> dict[str, Any]:
            crop = get_path(state, f"crops.{N_SLOT}")
            pg = plantgro_outputs(crop, params["crop"], forcing_t["crop"])
            first = lambda x: jnp.ravel(x)[0]  # noqa: E731
            out = {**{n: first(pg[n]) for n in CROP_OUT_NAMES}, "istage": first(pg["istage"])}
            if season:
                out["mdate"] = first(crop.phen.mdate)
            if water:
                d = day_out(state, params, forcing_t)
                for w in water:
                    out[w] = first(d["evap"]) + first(d["ep"]) if w == "et" else d["soil_sw"][int(w[2:]) - 1]
            return out

        form = self.soilprop_form
        model = day_dssat486_n(N_SLOT, soil_n=SOIL_N, soilprop=form).compile(
            n_day_processes(N_SLOT, mesev=g[1], soil_n=SOIL_N, soilprop=form),
            outputs=outputs,
            exact_lags=True,
        )
        step = jax.vmap(model.compile(), in_axes=(0, 0, 0))
        n_days = self.n_days[g]
        names = plan.cul

        def take(theta: Any, cols: Any) -> Any:
            """``theta[s, cols[s, ...]]`` (columns -1 read column 0; callers mask them)."""
            c = jnp.maximum(cols, 0)
            flat = jnp.take_along_axis(theta, c.reshape(c.shape[0], -1), axis=1)
            return flat.reshape(c.shape)

        def set_cultivar(params: Any, theta: Any, tid: Any) -> Any:
            if not names:
                return params
            c = params["crop"].cultivar
            if plan.cul_static is not None:
                cols = plan.cul_static
                vals = tuple(
                    theta[:, cols[i]].astype(getattr(c, f).dtype).reshape(getattr(c, f).shape)
                    for i, f in enumerate(names)
                )
            else:
                ct = jnp.asarray(plan.cul_col, jnp.int32)[tid]
                got = take(theta, ct)
                vals = tuple(
                    jnp.where(
                        (ct[:, i] >= 0).reshape(getattr(c, f).shape[:1] + (1,) * (getattr(c, f).ndim - 1)),
                        got[:, i].astype(getattr(c, f).dtype).reshape(getattr(c, f).shape),
                        getattr(c, f),
                    )
                    for i, f in enumerate(names)
                )
            cul = eqx.tree_at(lambda x: tuple(getattr(x, f) for f in names), c, vals)
            crop = eqx.tree_at(lambda x: x.cultivar, params["crop"], cul)
            return {**params, "crop": crop}

        def sim(inputs: Any, tab: Any, theta: Any, tid: Any, *extra: Any) -> Any:
            params_tr, forcing_tr, state_tr = inputs
            params = set_cultivar(jax.tree.map(lambda x: x[tid], params_tr), theta, tid)
            state0 = jax.tree.map(lambda x: x[tid], state_tr)

            def day_forcing(t: Any) -> Any:
                return jax.tree.map(lambda x: x[tid, t], forcing_tr)

            if forcing_hook is None:

                def body(s: Any, t: Any) -> Any:
                    return step(s, params, day_forcing(t))

            else:
                hook = forcing_hook

                def body(s: Any, t: Any) -> Any:
                    return step(s, params, hook(day_forcing(t), t, tid, *extra))

            _, outs = jax.lax.scan(body, state0, jnp.arange(n_days))
            y = jnp.stack([outs[n] for n in names_out], axis=0)  # [O, T, S]
            if season:
                return jax.vmap(_gather_season, in_axes=(2, 1, 1, 0, 0, 0, 0, 0))(
                    y,
                    outs["istage"],
                    outs["mdate"],
                    tab["last"][tid],
                    tab["open"][tid],
                    tab["type"][tid],
                    tab["out"][tid],
                    tab["t"][tid],
                )
            return jax.vmap(_gather_one, in_axes=(2, 1, 0, 0, 0))(
                y, outs["istage"], tab["type"][tid], tab["out"][tid], tab["t"][tid]
            )

        return sim
