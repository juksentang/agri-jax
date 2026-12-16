"""The scope of ``calibrate(nitrogen=...)`` (:mod:`agrijax.calib.workflow`), without DSSAT and without
data: minimal synthetic FileX of the measured experiments' names in a temporary engine tree, empty
table files where the scope looks for them, and (for a call that runs to the end) the input building
and the day simulator patched with a small analytic twin.

* ``nitrogen="off"``: the refusals and warnings of the 20 nitrogen-limited treatments and of SIAZ9601
  t07 unchanged (the refusal now names ``nitrogen='ceres'``), the default space holds no nitrogen
  coefficient, :func:`_resolve_inputs` unchanged;
* ``nitrogen="ceres"``: the 20 and SIAZ9601 t07 admitted without the nitrogen-stress warning, one
  :class:`CalibrationWarning` with the replay text per call (none under ``"off"``), the experiments of
  ``OUT_OF_SCOPE`` and the treatments outside the measured set refused by name, the input source always
  the tables (``"native"`` refused naming the block), the missing nitrogen-on tables named, a gradient
  method, ``dssat_check=True`` and the deferred ``check_dssat`` refused;
* the order of the checks on the synthetic ``NCAL9001.MZX`` (outside the measured set): the crop, the
  soil evaporation, the measured set, and check (5), the measured file itself.
"""

from __future__ import annotations

import dataclasses
import shutil
import types
import warnings
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

import agrijax.calib.workflow as wf
from agrijax.calib.dssat_day import CROP_END, E_DATE, E_DAY, E_FINAL, E_STATUS, OUT_NAMES
from agrijax.calib.fit import CalibrationWarning
from agrijax.calib.workflow import (
    CERES_N_ADMITTED,
    CERES_N_NOTES,
    CERES_N_WARNING,
    NITROGEN_DATES_DIFFER,
    NITROGEN_STRESS,
    NITROGEN_STRESS_MAX,
    NITROGEN_STRESS_OK,
    ObservationError,
    ScopeError,
    _resolve_inputs,
    _resolve_inputs_n,
)
from agrijax.sites.ceres_n_free_run import missing_n_tables
from agrijax.sites.dssat_free_run import missing_tables, treatment_key
from agrijax.sites.dssat_inputs import yrdoy_range

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "dssat"
NCAL = FIX / "n_calib" / "NCAL9001.MZX"
#: the 20 treatments of the measured set that nitrogen="off" refuses or warns about for their nitrogen
#: stress (|dHWAM| above NITROGEN_STRESS_OK), and the one whose dates move with nitrogen on
N_LIMITED = sorted(k for k in CERES_N_ADMITTED if abs(NITROGEN_STRESS[k]) > NITROGEN_STRESS_OK)
DATES_ONLY = "SIAZ9601_t07"
#: the measured set's size and its experiments
N_ADMITTED = 43
EXPERIMENTS = sorted({k.split("_t")[0] for k in CERES_N_ADMITTED})
#: a call stops right after the scope and the warnings with this target (not mapped to an output)
STOP = ("HWUM",)
CUL = FIX / "MZCER048.CUL"
#: the twin's simulation start and days (a full call on patched inputs)
T0 = 1982056
DAYS = np.asarray(yrdoy_range(T0, T0 + 199), dtype=np.int64)
#: the twin's truth and its published cultivar (P1, P2, P5, G2, G3, PHINT)
TRUTH = np.asarray([259.0, 1.193, 947.1, 924.3, 8.17, 43.0])
PUBLISHED = (280.0, 1.0, 900.0, 800.0, 9.0, 46.0)
I_GWAD, I_CWAD, I_GAD = (OUT_NAMES.index(n) for n in ("gwad", "cwad", "g_ad"))

METHODS_BLOCK = """
*SIMULATION CONTROLS
@N GENERAL     NYERS NREPS START SDATE RSEED SNAME.................... SMODEL
 1 GE              1     1     S 82056  2150 SYNTHETIC
@N OPTIONS     WATER NITRO SYMBI PHOSP POTAS DISES  CHEM  TILL   CO2
 1 OP              Y     Y     N     N     N     N     N     N     M
@N METHODS     WTHER INCON LIGHT EVAPO INFIL PHOTO HYDRO NSWIT MESOM MESEV MESOL
 1 ME              M     M     E     R     S     R     R     1     G     {mesev}     2
@N MANAGEMENT  PLANT IRRIG FERTI RESID HARVS
 1 MA              R     N     R     N     M
"""


def needs_x64(fn: Any) -> Any:
    """``calibrate`` runs in float64 only (the CI float32 pass skips these)."""
    fn = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="calibrate runs in float64 only")(fn)
    return pytest.mark.allow_skip(reason="calibrate is float64-only (CI float32 pass)")(fn)


def filex_text(exp: str, trnos: list[int], mesev: str = "R") -> str:
    """A minimal FileX of ``exp``: the treatments ``trnos``, one cultivar (IB0035), one simulation control."""
    rows = "".join(
        f"{t:2d} 1 0 0 {'T' + str(t):<25} {1:2d}"
        + "".join(f"{v:3d}" for v in (1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1))
        + "\n"
        for t in trnos
    )
    return (
        f"*EXP.DETAILS: {exp}MZ synthetic\n\n"
        "*TREATMENTS                        -------------FACTOR LEVELS------------\n"
        "@N R O C TNAME.................... CU FL SA IC MP MI MF MR MC MT ME MH SM\n"
        + rows
        + "\n*CULTIVARS\n@C CR INGENO CNAME\n 1 MZ IB0035 McCurdy 84aa\n"
        + METHODS_BLOCK.format(mesev=mesev)
    )


def _twin(theta: np.ndarray, kind: np.ndarray, out: np.ndarray, env: np.ndarray) -> np.ndarray:
    """Entry values of the analytic twin: silking and maturity day indices, grain yield, tops, grain number."""
    p1, p5, g2, g3, phint = (theta[..., i : i + 1] for i in (0, 2, 3, 4, 5))
    silk = np.floor(10.0 + p1 / 10.0 + phint / 5.0)
    mat = silk + np.floor(p5 / 12.0)
    gn = 4.0 * g2 * env
    hw = gn * g3 * (mat - silk) / 400.0
    cw = 2.0 * hw + 60.0 * phint
    date = np.where(out == 4, silk, np.where((out == 10) | (out == CROP_END), mat, 5.0))
    final = np.where(out == I_GWAD, hw, np.where(out == I_CWAD, cw, np.where(out == I_GAD, gn, 0.0)))
    return np.where(kind == E_DATE, date, np.where(kind == E_FINAL, final, np.where(kind == E_DAY, 1.0, 0.0)))


class _TwinDay:
    """Stands in for the nitrogen day's simulator (same interface) on the fake runs."""

    def __init__(self, runs: Any, entries: Any) -> None:
        e_n = max(len(e) for e in entries)
        self.tab = {n: np.zeros((len(runs), e_n)) for n in ("kind", "out")}
        for b, ent in enumerate(entries):
            for j, e in enumerate(ent):
                self.tab["kind"][b, j], self.tab["out"][b, j] = e.kind, e.out
        self.env = np.asarray([1.0 if r.trno == 4 else 0.8 for r in runs])

    def __call__(self, theta: np.ndarray, tid: np.ndarray) -> np.ndarray:
        k, o = self.tab["kind"][tid], self.tab["out"][tid]
        v = _twin(np.asarray(theta), k, o, self.env[tid][:, None])
        return np.where(k == E_STATUS, 0.0, v)

    def jax_loss(self, obs: Any, winv: Any) -> Any:
        raise NotImplementedError

    def stats(self) -> dict[str, Any]:
        return {"seasons": 0, "program_calls": 0, "compile_s": 0.0, "n_devices": 1}


def _observed(maize: Path) -> None:
    """The UFGA8201 A file of treatments 4 and 6 at the twin's truth."""
    rows = []
    for t, env in ((4, 1.0), (6, 0.8)):
        k = np.asarray([E_DATE, E_DATE, E_FINAL, E_FINAL, E_FINAL])
        o = np.asarray([4, CROP_END, I_GWAD, I_CWAD, I_GAD])
        a, m, hw, cw, gn = _twin(TRUTH[None], k, o, np.asarray([[env]]))[0]
        rows.append(f"{t:6d}{int(T0 % 1000 + a):6d}{int(T0 % 1000 + m):6d}{hw:7.1f}{cw:7.1f}{gn:7.1f}\n")
    (maize / "UFGA8201.MZA").write_text(
        "*EXP. DATA (A): UFGA8201MZ synthetic\n\n@TRNO   ADAT  MDAT   HWAM   CWAM   H#AM\n" + "".join(rows)
    )


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The temporary engine (fake ``dscsm048``, the committed ``MZCER048.CUL``, minimal FileX of the seven
    measured experiments and of the two out-of-scope ones), the data directory with every nitrogen-off and
    nitrogen-on table file present (empty), and the patched input building and simulator."""
    eng, data = tmp_path / "eng", tmp_path / "data"
    exe = eng / "source" / "build486" / "bin" / "dscsm048"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    gen = eng / "source" / "Data" / "Genotype"
    gen.mkdir(parents=True)
    shutil.copy2(CUL, gen / "MZCER048.CUL")
    maize = eng / "example_data" / "Maize"
    maize.mkdir(parents=True)
    for e in EXPERIMENTS:
        trs = sorted(int(k.split("_t")[1]) for k in CERES_N_ADMITTED if k.startswith(e))
        (maize / f"{e}.MZX").write_text(filex_text(e, trs))
        for t in trs:
            for p in [*missing_tables(e, t, data), *missing_n_tables(e, t, data)]:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"")
    for e in wf.OUT_OF_SCOPE:
        (maize / f"{e}.MZX").write_text(filex_text(e, [1, 2]))
    _observed(maize)
    pub = dict(zip(("P1", "P2", "P5", "G2", "G3", "PHINT"), PUBLISHED, strict=True))
    built: list[str] = []

    def reference_inputs_n(
        filex: Path, trno: int, dest: Path, data_: Path, engine: Path, root: Path | None = None
    ):
        built.append(treatment_key(filex.stem.upper(), trno))
        return types.SimpleNamespace(
            key=treatment_key(filex.stem.upper(), trno), exp=filex.stem.upper(), trno=trno, days=DAYS, nl=4,
            mesev="R", published=lambda: dict(pub), summary={"HWAM": 1.0},
        )  # fmt: skip

    def nitrogen_off(*a: Any, **k: Any) -> Any:
        raise AssertionError("the nitrogen-off inputs or simulator were built")

    monkeypatch.setattr(wf, "_reference_inputs_n", reference_inputs_n)
    monkeypatch.setattr(wf, "_day_simulator_n", _TwinDay)
    monkeypatch.setattr(wf, "_reference_inputs", nitrogen_off)
    monkeypatch.setattr(wf, "_day_simulator", nitrogen_off)
    return {"eng": eng, "data": data, "maize": maize, "built": built}


def _call(e: dict[str, Any], exp: Any, **kw: Any) -> None:
    from agrijax.calib import calibrate

    calibrate(exp, data_dir=e["data"], engine=e["eng"], **kw)


def _split(key: str) -> tuple[str, int]:
    exp, t = key.split("_t")
    return exp, int(t)


# ------------------------------------------------------------------ the constants
def test_the_admitted_set() -> None:
    assert len(CERES_N_ADMITTED) == N_ADMITTED and len(N_LIMITED) == 20
    assert (
        DATES_ONLY in CERES_N_ADMITTED and DATES_ONLY not in N_LIMITED and DATES_ONLY in NITROGEN_DATES_DIFFER
    )
    assert CERES_N_ADMITTED <= set(NITROGEN_STRESS)
    assert not {k for k in CERES_N_ADMITTED if k.split("_t")[0] in wf.OUT_OF_SCOPE}
    # 13 refused and 7 warned with nitrogen off
    assert sum(abs(NITROGEN_STRESS[k]) > NITROGEN_STRESS_MAX for k in N_LIMITED) == 13
    for needle in ("replay", "5.1e-3", "SIAZ9501 t03", "not longer than the published"):
        assert needle in CERES_N_WARNING
    assert set(CERES_N_NOTES) == {
        "nitrogen: ceres",
        "inputs: tables",
        "soilprop: replay (published cultivar)",
        "season: not longer than the published run (later maturity censored)",
    }


def test_the_gradient_methods() -> None:
    """The refused set is every gradient method of fit.METHODS: the others are derivative-free."""
    from agrijax.calib.fit import METHODS

    assert set(wf.GRADIENT_METHODS) <= set(METHODS)
    assert set(METHODS) - set(wf.GRADIENT_METHODS) == {"cma", "staged"}


def test_the_default_space_holds_no_nitrogen_coefficient() -> None:
    from agrijax.calib.ceres_n import N_SPECS
    from agrijax.crops import MAIZE

    space = MAIZE.adapter.space(MAIZE.cultivar)
    assert not {s.path for s in space.specs} & {s.path for s in N_SPECS.values()}


def test_resolve_inputs(tmp_path: Path) -> None:
    keys = [("UFGA8201", 4)]
    assert _resolve_inputs("auto", keys, tmp_path) == "native"
    for p in missing_tables("UFGA8201", 4, tmp_path):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    assert _resolve_inputs("auto", keys, tmp_path) == "tables"
    assert _resolve_inputs("native", keys, tmp_path) == "native"
    assert _resolve_inputs("tables", [], tmp_path) == "tables"
    assert _resolve_inputs_n("auto") == _resolve_inputs_n("tables") == "tables"
    with pytest.raises(ScopeError, match=r"SOILDYN.*1193-1416.*inputs='tables'"):
        _resolve_inputs_n("native")
    with pytest.raises(ValueError, match="inputs"):
        _resolve_inputs_n("dumps")


# ------------------------------------------------------------------ nitrogen off: unchanged
@needs_x64
@pytest.mark.parametrize("key", [*N_LIMITED, DATES_ONLY])
def test_off_refusals_and_warnings(env: dict[str, Any], key: str) -> None:
    exp, t = _split(key)
    d = NITROGEN_STRESS[key]
    if abs(d) > NITROGEN_STRESS_MAX:
        with pytest.raises(ScopeError, match="nitrogen matters") as ei:
            _call(env, exp, treatments=[t], targets=STOP)
        assert f"{key}:" in str(ei.value) and "nitrogen='ceres'" in str(ei.value)
        return
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with pytest.raises(ObservationError, match="not mapped"):
            _call(env, exp, treatments=[t], targets=STOP)
    msgs = [str(w.message) for w in rec if issubclass(w.category, CalibrationWarning)]
    assert len(msgs) == 1 and CERES_N_WARNING not in msgs
    (m,) = msgs
    assert m.startswith(f"{key}: ") and m.endswith("the calibrated model runs nitrogen off)")
    if key == DATES_ONLY:
        assert "silking (ADAT) or maturity (MDAT) date changes with nitrogen on" in m
        assert "differs by" not in m
    else:
        assert f"nitrogen on differs by {d:+.1%} from nitrogen off" in m
        assert f"above +-{NITROGEN_STRESS_OK:.0%}" in m


# ------------------------------------------------------------------ nitrogen ceres
@needs_x64
@pytest.mark.parametrize("key", [*N_LIMITED, DATES_ONLY])
def test_ceres_admits_the_measured_treatments(env: dict[str, Any], key: str) -> None:
    exp, t = _split(key)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with pytest.raises(ObservationError, match="not mapped"):
            _call(env, exp, treatments=[t], targets=STOP, nitrogen="ceres")
    msgs = [str(w.message) for w in rec if issubclass(w.category, CalibrationWarning)]
    assert msgs == [CERES_N_WARNING], msgs  # one warning, no nitrogen-stress warning


@needs_x64
def test_ceres_runs_to_the_end_on_the_tables(env: dict[str, Any]) -> None:
    kw = {"treatments": [4], "holdout": [6], "starts": 1, "budget": 60, "nitrogen": "ceres"}
    for inputs in ("tables", "auto"):
        env["built"].clear()
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            from agrijax.calib import calibrate

            res = calibrate("UFGA8201", data_dir=env["data"], engine=env["eng"], inputs=inputs, **kw)
        assert env["built"] == ["UFGA8201_t04", "UFGA8201_t06"]
        assert res.inputs == "tables" and res.context is not None and res.context["nitrogen"] == "ceres"
        assert [m for m in res.warnings if m == CERES_N_WARNING] == [CERES_N_WARNING]
        assert [str(w.message) for w in rec].count(CERES_N_WARNING) == 1
        assert all(n in res.notes for n in CERES_N_NOTES)
        assert "nitrogen on" in str(res)
        with pytest.raises(ScopeError, match=r"check_dssat.*5\.1e-3"):
            res.check_dssat()
    # without the nitrogen-off tables "auto" is still the tables (the nitrogen-on ones are what is read)
    shutil.rmtree(env["data"] / "validation")
    assert missing_tables("UFGA8201", 4, env["data"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from agrijax.calib import calibrate

        assert calibrate("UFGA8201", data_dir=env["data"], engine=env["eng"], **kw).inputs == "tables"


@needs_x64
def test_ceres_refusals(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    kw = {"targets": STOP, "nitrogen": "ceres"}
    for e in wf.OUT_OF_SCOPE:
        with pytest.raises(ScopeError, match=f"{e} is outside the supported scope"):
            _call(env, e, treatments=[1], **kw)
    with pytest.raises(ScopeError, match=r"inputs='native'.*SOILDYN"):
        _call(env, "UFGA8201", treatments=[4], inputs="native", **kw)
    with pytest.raises(ScopeError, match="takes gradients"):
        _call(env, "UFGA8201", treatments=[4], method="adam", **kw)
    with pytest.raises(ScopeError, match=r"dssat_check=True.*SIAZ9501 t03"):
        _call(env, "UFGA8201", treatments=[4], dssat_check=True, **kw)
    with pytest.raises(ValueError, match="nitrogen"):
        _call(env, "UFGA8201", treatments=[4], targets=STOP, nitrogen="on")
    # the nitrogen-on tables: the missing file named
    gone = missing_n_tables("UFGA8201", 4, Path("/nonexistent"))[-1].name
    (env["data"] / "n" / "dumps" / "tables" / "ceres_n486" / gone).unlink()
    with pytest.raises(ScopeError, match=gone):
        _call(env, "UFGA8201", treatments=[4], **kw)
    # the admitted set with one treatment taken out: that treatment is refused by name
    monkeypatch.setattr(wf, "CERES_N_ADMITTED", CERES_N_ADMITTED - {"BRPI0202_t01"})
    with pytest.raises(ScopeError, match="BRPI0202_t01 is outside the treatments measured"):
        _call(env, "BRPI0202", treatments=[1], **kw)


# ------------------------------------------------------------------ the order of the checks
@needs_x64
def test_order_on_a_file_outside_the_measured_set(
    env: dict[str, Any], tmp_path: Path, monkeypatch: Any
) -> None:
    from agrijax.crops import MAIZE

    kw = {"treatments": [1], "targets": STOP, "nitrogen": "ceres"}
    ex = env["maize"] / NCAL.name
    shutil.copy2(NCAL, ex)
    # the file itself, its own MESEV: outside the measured set, by name
    with pytest.raises(ScopeError, match="NCAL9001_t01 is outside the treatments measured"):
        _call(env, "NCAL9001", **kw)
    # a copy with another MESEV, as the facade's soil_evaporation= stages it (inputs="native")
    staged = tmp_path / "staged" / NCAL.name
    staged.parent.mkdir()
    staged.write_text(NCAL.read_text().replace("     G     R     2", "     G     S     2"))
    with pytest.raises(ScopeError, match="soil_evaporation") as ei:
        _call(env, staged, inputs="native", **kw)
    assert "SOILDYN" not in str(ei.value) and "NCAL9001_t01" not in str(ei.value)
    # another crop: refused naming it before anything else
    other = dataclasses.replace(MAIZE, code="ZZ", name="Other crop")
    monkeypatch.setattr(wf, "crop_of_filex", lambda p: other)
    with pytest.raises(ScopeError, match=r"nitrogen='ceres'.*Other crop"):
        _call(env, staged, inputs="native", **kw)
    monkeypatch.undo()
    # no example of that name: check (4) is skipped, the treatment refused as outside the measured set
    ex.unlink()
    with pytest.raises(ScopeError, match="NCAL9001_t01 is outside the treatments measured") as ei:
        _call(env, _own(tmp_path), inputs="tables", **kw)
    assert "no maize experiment file" not in str(ei.value)


def _own(tmp_path: Path) -> Path:
    p = tmp_path / "own" / NCAL.name
    p.parent.mkdir(exist_ok=True)
    shutil.copy2(NCAL, p)
    return p


@needs_x64
def test_check_5_the_measured_file(env: dict[str, Any], tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(wf, "CERES_N_ADMITTED", frozenset({"NCAL9001_t01", "NCAL9001_t02"}))
    kw = {"treatments": [1], "targets": STOP, "nitrogen": "ceres"}
    ex = env["maize"] / NCAL.name
    shutil.copy2(NCAL, ex)
    for t in (1, 2):
        for p in missing_n_tables("NCAL9001", t, env["data"]):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"")
    # the same file by path (and with CRLF line endings): passes (5), stops at the targets
    same = tmp_path / "copy" / NCAL.name
    same.parent.mkdir()
    shutil.copy2(NCAL, same)
    crlf = tmp_path / "crlf" / NCAL.name
    crlf.parent.mkdir()
    crlf.write_bytes(NCAL.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    for p in (same, crlf, "NCAL9001"):
        with warnings.catch_warnings(), pytest.raises(ObservationError, match="not mapped"):
            warnings.simplefilter("ignore")
            _call(env, p, **kw)
    # one fertiliser amount changed: refused naming the file
    changed = tmp_path / "changed" / NCAL.name
    changed.parent.mkdir()
    text = NCAL.read_text()
    assert " AP002     5    60 " in text
    changed.write_text(text.replace(" AP002     5    60 ", " AP002     5    70 "))
    with pytest.raises(ScopeError, match="differs from the measured example file") as ei:
        _call(env, changed, **kw)
    assert str(changed) in str(ei.value)
    # another MESEV: refused for the soil evaporation first (check 4 before check 5)
    mesev = tmp_path / "mesev" / NCAL.name
    mesev.parent.mkdir()
    mesev.write_text(text.replace("     G     R     2", "     G     S     2"))
    with pytest.raises(ScopeError, match="soil_evaporation"):
        _call(env, mesev, **kw)
    # no example of that name under the engine: refused for the missing example
    ex.unlink()
    with pytest.raises(ScopeError, match=r"no example file NCAL9001\.MZX"):
        _call(env, same, **kw)


@needs_x64
def test_check_5_against_the_engine_not_the_data_root(
    env: dict[str, Any], tmp_path: Path, monkeypatch: Any
) -> None:
    """With ``data=`` a second tree, the file of an admitted name is compared with the engine's example
    (whose dscsm048 wrote the tables), not with itself."""
    monkeypatch.setattr(wf, "CERES_N_ADMITTED", frozenset({"NCAL9001_t01", "NCAL9001_t02"}))
    kw = {"treatments": [1], "targets": STOP, "nitrogen": "ceres"}
    shutil.copy2(NCAL, env["maize"] / NCAL.name)
    for t in (1, 2):
        for p in missing_n_tables("NCAL9001", t, env["data"]):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"")
    other = tmp_path / "other"
    shutil.copytree(env["eng"] / "source", other / "source")
    (other / "example_data" / "Maize").mkdir(parents=True)
    mine = other / "example_data" / "Maize" / NCAL.name
    # the same file under the data root: passes (5), stops at the targets
    shutil.copy2(NCAL, mine)
    with warnings.catch_warnings(), pytest.raises(ObservationError, match="not mapped"):
        warnings.simplefilter("ignore")
        _call(env, "NCAL9001", data=other, **kw)
    # one fertiliser amount changed under the data root: refused against the engine's file
    text = NCAL.read_text()
    assert " AP002     5    60 " in text
    mine.write_text(text.replace(" AP002     5    60 ", " AP002     5    70 "))
    with pytest.raises(ScopeError, match="differs from the measured example file") as ei:
        _call(env, "NCAL9001", data=other, **kw)
    assert str(env["maize"] / NCAL.name) in str(ei.value)
    # an extra treatment in the user's file only: not refused for the soil evaporation
    extra = tmp_path / "extra" / NCAL.name
    extra.parent.mkdir()
    extra.write_text(filex_text("NCAL9001", [1, 2, 9]))
    with pytest.raises(ScopeError) as ei:
        _call(env, extra, **kw)
    assert "soil_evaporation" not in str(ei.value) and "differs from the measured example file" in str(
        ei.value
    )
    # nitrogen='ceres' without dscsm048: refused naming it, even on the native inputs
    (env["eng"] / "source" / "build486" / "bin" / "dscsm048").unlink()
    monkeypatch.setattr("agrijax.port.run_fortran.DSSAT_ENGINE", tmp_path / "none")
    for inputs in ("tables", "native"):
        with pytest.raises(FileNotFoundError, match="dscsm048 not found"):
            _call(env, "NCAL9001", data=other, inputs=inputs, **kw)
