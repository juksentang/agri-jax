"""The nitrogen day's free-run builder (``agrijax.sites.ceres_n_free_run``) on the synthetic set
``tests/fixtures/dssat/n_calib`` (no data, no DSSAT run):

* the static measurement form without a run directory (``soilprop="static"``, ``out=None``): every
  nitrogen-side record finite and of the season's length, ``soilprop: static`` in the notes; the replay
  form without the run directory and the nitrogen-on tables is refused;
* :func:`missing_n_tables` on an empty data directory names the nitrogen-on files by path;
* the padding of :meth:`CeresNFreeRun.forcing`: over ``n_days + k`` days the real days are the unpadded
  build, every state-like series holds its last real day, the additions (fertiliser, organic matter, rain,
  irrigation) are zero although the fixture applies fertiliser and irrigation in the season, fewer days
  than the season raise, and a season of the nitrogen day over ``n_days + 60`` days is finite on every
  output and equal to the unpadded season on the real days;
* the module imports nothing from ``tests``.

The builder and the nitrogen day run in float64 only (the CI float32 pass skips those tests).
"""

from __future__ import annotations

import ast
import dataclasses
import shutil
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.iface.nitrogen import SoilNAdditions, SoilOmAdditions
from agrijax.sites import ceres_n_free_run as cnf

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "dssat"
NCAL = FIX / "n_calib"
EXP = "NCAL9001"
#: padded days of the padding checks (one, and the calibration's :data:`~agrijax.calib.dssat_day.PAD_DAYS`)
PADS = (1, 60)
#: the leaves of the day's forcing that are additions (zero on a padded day): the water side's rain and
#: irrigation and the nitrogen records' fields of ``N_ADDITIONS`` / ``OM_ADDITIONS``
ADDITION_PATHS = (
    "['soil'].rain",
    "['soil'].irrigation",
    *(f"['n_soil'].additions.{f}" for f in cnf.N_ADDITIONS),
    *(f"['n_soil'].om_additions.{f}" for f in cnf.OM_ADDITIONS),
)
#: the season over the padded days equals the unpadded one on the real days (the scan is causal; the
#: two programs differ in length only)
SEASON_RTOL = 1e-12


def needs_x64(fn: Any) -> Any:
    """The nitrogen day and its builder run in float64 only (the CI float32 pass skips these)."""
    fn = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the nitrogen day runs in float64 only")(fn)
    return pytest.mark.allow_skip(reason="the nitrogen day is float64-only (CI float32 pass)")(fn)


def engine_tree(root: Path) -> tuple[Path, Path]:
    """A DSSAT root with the committed genotype files, the synthetic standard data and weather, and the
    experiment directory with the FileX and its soil file: ``(engine, filex)``."""
    eng = root / "eng"
    gen = eng / "source" / "Data" / "Genotype"
    std = eng / "source" / "Data" / "StandardData"
    wth = eng / "example_data" / "Weather"
    for d in (gen, std, wth):
        d.mkdir(parents=True)
    for f in ("MZCER048.CUL", "MZCER048.ECO", "MZCER048.SPE"):
        shutil.copy2(FIX / f, gen / f)
    shutil.copy2(NCAL / "FERCH_NCAL.SDA", std / "FERCH048.SDA")
    shutil.copy2(NCAL / "RESCH_NCAL.SDA", std / "RESCH048.SDA")
    (std / "CO2048.WDA").write_text(
        "*CO2\n@  CO2BAS\n   330.0\n@  YEAR DOY  CO2\n  1989   1  353.0\n  1990   1  354.0\n  1991   1  355.0\n"
    )
    shutil.copy2(NCAL / f"{EXP}.WTH", wth / f"{EXP}.WTH")
    exp = root / "exp"
    exp.mkdir()
    shutil.copy2(NCAL / f"{EXP}.MZX", exp / f"{EXP}.MZX")
    shutil.copy2(NCAL / "NCAL.SOL", exp / "SOIL.SOL")
    return eng, exp / f"{EXP}.MZX"


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Any:
    if not jax.config.jax_enable_x64:
        pytest.skip("the nitrogen day runs in float64 only")
    eng, fx = engine_tree(tmp_path_factory.mktemp("ncal"))
    return cnf.ceres_n_free_run_inputs(fx, 1, None, None, engine=eng, soilprop="static")


def leaves(tree: Any) -> dict[str, np.ndarray]:
    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    return {jax.tree_util.keystr(p): np.asarray(v) for p, v in flat}


def test_missing_n_tables_on_an_empty_directory(tmp_path: Path) -> None:
    miss = cnf.missing_n_tables(EXP, 1, tmp_path)
    names = {p.name for p in miss}
    assert {f"{EXP}_t01_soil_drivers.npz", f"{EXP}_t01_soilprop_n_on.npz"} <= names
    assert all(p.is_relative_to(tmp_path) for p in miss)
    assert any(p.is_relative_to(tmp_path / cnf.N_ON) for p in miss)  # the nitrogen-on water tables


def test_padding_classifies_every_field_of_the_nitrogen_records() -> None:
    for cls, add, held in (
        (SoilNAdditions, cnf.N_ADDITIONS, cnf.N_HELD),
        (SoilOmAdditions, cnf.OM_ADDITIONS, cnf.OM_HELD),
    ):
        names = {f.name for f in dataclasses.fields(cls)}
        assert set(add) | set(held) == names, cls.__name__
        assert not set(add) & set(held), cls.__name__


@pytest.mark.parametrize("pad", PADS)
def test_padding_zeroes_an_application_on_the_last_real_day(pad: int) -> None:
    """A residue application on the last real day (the fixture applies none in season): its day, dry
    matter, nitrogen, chemistry and type are zero on the padded days, the season's sums hold."""
    nd, nl = 5, 3
    rec = SoilOmAdditions.none(nd, nl)
    last = np.arange(nd) == nd - 1
    rec = dataclasses.replace(
        rec,
        res_day=jnp.asarray(last),
        res_wt=jnp.where(last[:, None], 1000.0, rec.res_wt),
        res_n=jnp.where(last[:, None], 20.0, rec.res_n),
        res_frac=jnp.where(last[:, None], 0.25, rec.res_frac),
        restype=jnp.where(last, 1, rec.restype),
        cum_res_wt=jnp.where(last, 4000.0, rec.cum_res_wt),
        cum_res_n=jnp.where(last, 80.0, rec.cum_res_n),
    )
    out = cnf._pad_record(rec, nd, nd + pad, cnf.OM_ADDITIONS, cnf.OM_HELD)
    for f in cnf.OM_ADDITIONS:
        v, v0 = np.asarray(getattr(out, f)), np.asarray(getattr(rec, f))
        assert v.shape[0] == nd + pad, f
        np.testing.assert_array_equal(v[:nd], v0, err_msg=f)
        assert v0[-1].any() and not v[nd:].any(), f
    for f in cnf.OM_HELD:
        v, v0 = np.asarray(getattr(out, f)), np.asarray(getattr(rec, f))
        np.testing.assert_array_equal(v[:nd], v0, err_msg=f)
        np.testing.assert_array_equal(v[nd:], np.full(pad, v0[-1]), err_msg=f)


def test_the_builder_imports_nothing_from_tests() -> None:
    tree = ast.parse(Path(cnf.__file__).read_text())
    mods = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    mods += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [m for m in mods if m == "tests" or m.startswith(("tests.", "conftest"))]


@needs_x64
def test_static_form_without_a_run_directory(built: Any) -> None:
    r = built
    n = r.n_days
    assert r.notes["soilprop"] == "static" and r.x.notes["soilprop"] == "static"
    assert r.out is None and r.n_ext == 0 and r.last_real_day(60) == n - 1 and not r.tables
    assert Path(r.notes["weather_file"]).name == f"{EXP}.WTH"
    for name, v in {**leaves(r.n_soil), **leaves(r.hourly)}.items():
        assert v.shape[0] == n, name
        if np.issubdtype(v.dtype, np.floating):
            assert np.all(np.isfinite(v)), name
    for name, v in {**leaves(r.params()), **leaves(r.state())}.items():
        if np.issubdtype(v.dtype, np.floating):
            assert np.all(np.isfinite(v)), name
    # the fixture applies fertiliser (treatment 1) and irrigation in the season
    a = r.n_soil.additions
    assert float(np.sum(np.asarray(a.add_no3) + np.asarray(a.add_nh4))) > 0.0
    assert float(np.sum(np.asarray(r.forcing()["soil"].irrigation))) > 0.0


@needs_x64
def test_replay_needs_the_run_directory_and_tables(tmp_path: Path) -> None:
    eng, fx = engine_tree(tmp_path)
    with pytest.raises(ValueError, match="replay needs"):
        cnf.ceres_n_free_run_inputs(fx, 1, None, tmp_path, engine=eng)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(FileNotFoundError, match="nitrogen-on tables missing"):
        cnf.ceres_n_free_run_inputs(fx, 1, out, tmp_path, engine=eng)
    with pytest.raises(ValueError, match="soilprop"):
        cnf.ceres_n_free_run_inputs(fx, 1, None, None, engine=eng, soilprop="dynamic")


@needs_x64
def test_padded_forcing(built: Any) -> None:
    r = built
    n = r.n_days
    base = leaves(r.forcing())
    same = leaves(r.forcing(n))
    assert set(same) == set(base)
    for name, v in base.items():  # NaN marks the crop forcing's day-soil entries the day fills in
        np.testing.assert_array_equal(same[name], v, err_msg=name)
    for k in PADS:
        got = leaves(r.forcing(n + k))
        assert set(got) == set(base)
        for name, v in got.items():
            assert v.shape[0] == n + k, name
            np.testing.assert_array_equal(v[:n], base[name], err_msg=name)
            pad = v[n:]
            if name in ADDITION_PATHS:
                assert not np.any(pad), name
            else:
                np.testing.assert_array_equal(pad, np.broadcast_to(base[name][-1], pad.shape), err_msg=name)
    assert all(p in base for p in ADDITION_PATHS)
    with pytest.raises(ValueError, match="cannot pad"):
        r.forcing(n - 1)


@needs_x64
def test_padded_season_of_the_nitrogen_day(built: Any) -> None:
    from agrijax.core.runtime import run_sites
    from agrijax.models.day_dssat486_n import N_SLOT, day_dssat486_n, n_day_outputs, n_day_processes
    from agrijax.sites.dssat_free_run import stack_trees

    r = built
    n = r.n_days
    model = day_dssat486_n(N_SLOT, soil_n="computed").compile(
        n_day_processes(N_SLOT, mesev=r.mesev, soil_n="computed"),
        outputs=n_day_outputs(N_SLOT, soil_n="computed"),
        exact_lags=True,
    )
    p = r.params()

    def season(days: int) -> dict[str, np.ndarray]:
        out = run_sites(model, stack_trees([p]), stack_trees([r.forcing(days)]), stack_trees([r.state(p)]))
        return {k: v[0] for k, v in leaves(out).items()}

    short = season(n)
    long = season(n + PADS[-1])
    assert set(short) == set(long)
    for name, v in long.items():
        assert v.shape[0] == n + PADS[-1], name
        if np.issubdtype(v.dtype, np.floating):
            assert np.all(np.isfinite(v)), name
            np.testing.assert_allclose(v[:n], short[name], rtol=SEASON_RTOL, atol=0.0, err_msg=name)
        else:
            np.testing.assert_array_equal(v[:n], short[name], err_msg=name)
