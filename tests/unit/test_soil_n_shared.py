"""The shared soil half of the DSSAT nitrogen day (data-free):

* the shared modules name no crop and import none (AST of their source: no import of a crop package,
  of a crop's nitrogen producer, of a crop's day, contract or builder; no crop name in their text);
* the maize nitrogen day's contract is the composition of the soil side's rows and ports with
  CERES-Maize's: the soil side's rows are the very objects of the maize tables, and the rows and ports
  the nitrogen day declares are those of the day before the split, row by row and port by port (pinned
  digests of their ``repr``, taken on the tree before the split; a deliberate change of a row updates
  its digest here);
* a crop's part of a shared port only adds its producers and readers (and its default text), and a part
  for a port the soil side does not declare is refused;
* the maize day's entries of the soil side are the shared module's (same names, reads and writes);
* the shared soil-nitrogen input builder of ``sites`` requires the crop's code (no maize default).
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
import re
from pathlib import Path
from typing import Any

import pytest

import agrijax.iface.contract.dssat_day_n as c
import agrijax.iface.contract.dssat_day_soil_n as s
from agrijax.iface.contract.dssat_day import DSSAT_PORTS
from agrijax.models import day_dssat486_n as nday
from agrijax.models import day_dssat486_soil_n as soil_side

SRC = Path(__file__).resolve().parents[2] / "src"
#: the modules of the shared soil half (relative to ``src``)
SHARED = (
    "agrijax/models/day_dssat486_soil_n.py",
    "agrijax/models/day_dssat486_soil_n_adapters.py",
    "agrijax/iface/contract/dssat_day_soil_n.py",
    "agrijax/sites/soil_n_side.py",
    "agrijax/processes/solutes/plant_n.py",
)
#: imports a shared module must not make: crop packages, crop-specific nitrogen producers, the crop
#: days, their contracts, the crop builders and the crop catalogue
FORBIDDEN = (
    "agrijax.processes.crop",
    "agrijax.processes.n_supply",
    "agrijax.crops",
    "agrijax.models.day_dssat486",
    "agrijax.models.day_dssat486_n",
    "agrijax.models.day_dssat486_n_adapters",
    "agrijax.iface.contract.dssat_day_n",
    "agrijax.sites.ceres_n_free_run",
    "agrijax.sites.dssat_free_run",
)
#: crop names and crop-model names that the shared text must not contain (``CERES`` alone is the soil
#: organic matter model's name, ``Soil/CERES_OrganicMatter``)
CROP_WORDS = re.compile(
    r"maize|corn|soybean|wheat|barley|sorghum|millet|rice|ceres[-_ ]maize|\bmz_|\bmz[A-Z]",
    re.IGNORECASE,
)


def _module_name(path: Path) -> tuple[str, bool]:
    parts = list(path.relative_to(SRC).with_suffix("").parts)
    is_pkg = parts[-1] == "__init__"
    return ".".join(parts[:-1] if is_pkg else parts), is_pkg


def imported_modules(path: Path) -> set[str]:
    """Every module a file imports, absolute (relative imports resolved; ``from x import y`` gives
    ``x`` and ``x.y``); imports anywhere in the module count."""
    name, is_pkg = _module_name(path)
    package = name if is_pkg else name.rpartition(".")[0]
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                mod = ".".join(base) + (f".{node.module}" if node.module else "")
            else:
                mod = node.module or ""
            out.add(mod)
            out.update(f"{mod}.{a.name}" for a in node.names if a.name != "*")
    return out


def _forbidden(mod: str) -> bool:
    for f in FORBIDDEN:
        if f == "agrijax.models.day_dssat486":  # the maize day itself, not every module with the prefix
            if mod == f or mod.startswith(f + "."):
                return True
        elif mod == f or mod.startswith(f + "."):
            return True
    return False


@pytest.mark.parametrize("rel", SHARED)
def test_a_shared_module_imports_no_crop(rel: str) -> None:
    path = SRC / rel
    bad = sorted(m for m in imported_modules(path) if _forbidden(m))
    assert not bad, f"{rel} imports {bad}"


@pytest.mark.parametrize("rel", SHARED)
def test_a_shared_module_names_no_crop(rel: str) -> None:
    text = (SRC / rel).read_text(encoding="utf-8")
    hits = [(i + 1, m.group(0)) for i, ln in enumerate(text.splitlines()) for m in CROP_WORDS.finditer(ln)]
    assert not hits, f"{rel}: {hits[:10]}"


def test_the_checks_catch_what_they_look_for(tmp_path: Path) -> None:
    """The predicates themselves: a relative import of a crop package and a crop name are caught; the
    soil organic matter model's ``CERES`` and the maize day's sibling modules' prefixes are not."""
    assert _forbidden("agrijax.processes.crop.ceres_maize.n_model")
    assert _forbidden("agrijax.models.day_dssat486")
    assert not _forbidden("agrijax.models.day_dssat486_soil_n_adapters")
    assert not CROP_WORDS.search("Soil/CERES_OrganicMatter/SoilOrg.for")
    assert CROP_WORDS.search("CERES-Maize") and CROP_WORDS.search("MZ_NUPTAK")
    mods = imported_modules(SRC / "agrijax/models/day_dssat486_n.py")
    assert any(_forbidden(m) for m in mods)  # the maize day does import the crop
    rel = imported_modules(SRC / "agrijax/iface/contract/dssat_day_soil_n.py")
    assert "agrijax.iface.contract.dssat_day" in rel and "agrijax.iface.nitrogen" in rel


# ------------------------------------------------------------------ the maize contract is a composition
#: digests (sha256 of ``repr``, 16 hex) of the rows the nitrogen day declares, taken before the split;
#: N4 since the CERES-Maize nitrogen factor moved into the crop package: its registry key is
#: ``crop/ceres_maize.nfacto@...`` (formerly ``n_supply/ceres_maize_nfacto@...``), the only change of
#: the row (:mod:`agrijax.processes.crop.ceres_maize.nfacto`)
ROWS = {
    "replay": {
        "D7n": "b85e51ab5f6e1252", "N1": "6fd1981c80440b6d", "N2": "c2c887fb581a6a6d",
        "N3": "fdcd24469f2637f7", "N4": "4a0a52e605f45ada", "D13n": "369ef565f54af2be",
        "N5": "c6988578f7426f5b", "N6": "e4c5184090735a51", "N7": "30122a7063e2fd4e",
        "D14n": "294d7eb7915e5f0a", "N8": "e4071571a4cfab2e",
    },
    "computed": {
        "N9": "38e7ae5439820826", "N10": "767c54f6513cfb6b", "N11": "96782c9821f08043",
        "D7n": "b85e51ab5f6e1252", "N12": "0e8a71a65082783b", "N13": "884fa62a30224aea",
        "N2": "c2c887fb581a6a6d", "N3": "fdcd24469f2637f7", "N4": "4a0a52e605f45ada",
        "D13n": "369ef565f54af2be", "N5": "c6988578f7426f5b", "N6": "e4c5184090735a51",
        "N7": "30122a7063e2fd4e", "D14n": "294d7eb7915e5f0a", "N8": "e4071571a4cfab2e",
    },
}  # fmt: skip
#: digests of the ports the nitrogen day declares or changes (the soil side's and CERES-Maize's); P16, the
#: hourly weather, without the sunrise and sunset fields, which no reader of the maize day reads
PORTS = {
    "replay": {
        "P10": "e87fff6618768e6d", "P18": "05356162cbf2d0e1", "P19": "1b4614b30e18cf80",
        "P20": "267030d5844fd9ba", "P21": "cd8b5c411d7783af", "P22": "ae470296544432ac",
        "PN4": "e4c138bb826ec8cb", "PN6": "110feecdc393ee89", "PN7": "e33be4c2602bc961",
    },
    "computed": {
        "P10": "e87fff6618768e6d", "P18": "3ef4845cd18247e9", "P19": "b891bb4c4780c543",
        "P20": "267030d5844fd9ba", "P21": "cd8b5c411d7783af", "P22": "55f0af38cdc97e6d",
        "PN4": "e4c138bb826ec8cb", "PN6": "110feecdc393ee89", "PN7": "e7e78b4f8eb36d8a",
        "P16": "e108f4b38f79d065", "PN5": "4d4cb06c2cf5e022", "PC3": "e967219b5a20d688",
    },
}  # fmt: skip
#: digests of the soil side's lags and its season initialisation
SOIL_LAGS = "9d53d610537f6e2b"
SEASINIT = "5767e9ce5b4a877f"


def _h(obj: object) -> str:
    return hashlib.sha256(repr(obj).encode()).hexdigest()[:16]


@pytest.mark.parametrize("form", ["replay", "computed"])
def test_the_nitrogen_rows_are_todays_row_by_row(form: str) -> None:
    table = c.N_DAY_TABLE if form == "replay" else c.N_DAY_SOIL_TABLE
    got = {e.row: _h(e) for e in table if e.row in ROWS[form]}
    assert got == ROWS[form]
    # the soil side's rows are its objects, placed in the maize tables
    for e in table:
        if e.row in s.SOIL_N_ROWS:
            assert e is s.SOIL_N_ROWS[e.row], e.row
    want = {"N1", "N2", "N8"} if form == "replay" else {"N2", "N8", "N9", "N10", "N11", "N12", "N13"}
    assert {e.row for e in table if e.row in s.SOIL_N_ROWS} == want


@pytest.mark.parametrize("form", ["replay", "computed"])
def test_the_nitrogen_ports_are_todays_port_by_port(form: str) -> None:
    ports = c.N_PORTS if form == "replay" else c.N_SOIL_PORTS
    assert {k: _h(ports[k]) for k in PORTS[form]} == PORTS[form]
    shared = s.SOIL_N_REPLAY_PORTS if form == "replay" else s.soil_n_computed_ports(stemp=True)
    composed = s.compose_ports(shared, c.CERES_MAIZE_PORT_PARTS)
    assert all(ports[k] == v for k, v in composed.items())


def test_the_soil_lags_and_seasinit_are_todays() -> None:
    lags, seasinit = s.soil_n_lags(stemp=True), s.soil_n_seasinit(stemp=True)
    assert c.N_SOIL_LAGS == lags and c.N_SOIL_SEASINIT == seasinit
    assert _h(seasinit) == SEASINIT
    assert _h(lags) == SOIL_LAGS
    assert c.N_DAY_SOIL_LAGS == (*c.N_DAY_LAGS, *lags)
    # without the soil side's STEMP: the same, less STEMP's own lag and SEASINIT
    assert s.soil_n_lags(stemp=False) == tuple(lag for lag in lags if lag.reader != "soil_heat.stemp")
    assert s.soil_n_seasinit(stemp=False) == tuple(x for x in seasinit if x[0] != "soil_heat")
    assert [x[0] for x in seasinit] == ["soil_om", "solutes", "soil_heat"]  # SOIL SEASINIT, then SPAM


def test_the_overlays_only_add_the_soil_readers() -> None:
    """P6, P7, PD1, PD2, PD4, PD7 of the computed form are the maize day's ports with the soil modules'
    readers, lags and (PD4) fluxes appended; nothing of the base is changed or dropped."""
    without = s.soil_n_overlays(DSSAT_PORTS, stemp=False)
    for k, v in s.soil_n_overlays(DSSAT_PORTS, stemp=True).items():
        w = without[k]
        assert "soil_heat.stemp" not in w.consumers and all(lag.reader != "soil_heat.stemp" for lag in w.lags)
        assert [x for x in v.consumers if x != "soil_heat.stemp"] == list(w.consumers), k
        base = DSSAT_PORTS[k]
        assert c.N_SOIL_PORTS[k] == v, k
        assert v.consumers[: len(base.consumers)] == base.consumers, k
        assert v.lags[: len(base.lags)] == base.lags, k
        assert v.fields[: len(base.fields)] == base.fields, k
        assert (v.id, v.path, v.record, v.producers) == (base.id, base.path, base.record, base.producers), k
        added = [x.split(" ", 1)[0] for x in v.consumers[len(base.consumers) :]]
        assert added and {a.split(".", 1)[0] for a in added} <= {"solutes", "soil_om", "soil_heat"}, k


def test_a_crop_part_only_adds_its_entries() -> None:
    part = s.CropPortPart(producers=("crops.{slot}.uptake_x",), consumers=("crops.{slot}.reader_x",))
    for k, spec in s.soil_n_computed_ports(stemp=True).items():
        got = s.with_crop(spec, part)
        assert got.producers == (*part.producers, *spec.producers), k
        assert got.consumers == (*part.consumers, *spec.consumers), k
        assert dataclasses.replace(got, producers=spec.producers, consumers=spec.consumers) == spec, k
    assert s.with_crop(s.SOIL_N_REPLAY_PORTS["P21"], s.CropPortPart(default="x")).default == "x"
    with pytest.raises(KeyError, match="PN4"):
        s.compose_ports(s.SOIL_N_REPLAY_PORTS, {"PN4": part})


def test_the_shared_ports_have_no_crop_entry() -> None:
    """Before a crop's part the shared ports name only the soil side's entries and the two adapters."""
    adapters = {"crops.{slot}.n_remap_in", "crops.{slot}.publish_n_uptake"}
    for table in (
        s.SOIL_N_REPLAY_PORTS,
        s.soil_n_computed_ports(stemp=True),
        s.soil_n_computed_ports(stemp=False),
    ):
        for k, spec in table.items():
            for e in (*spec.producers, *spec.consumers, *(al.reader for al in spec.lags)):
                name = e.split(" ", 1)[0]
                assert not name.startswith("crops.") or name in adapters, (k, e)


# ------------------------------------------------------------------ the day's entries of the soil side
@pytest.mark.parametrize("form", ["replay", "computed"])
def test_the_maize_day_takes_the_soil_sides_entries(form: str) -> None:
    procs = nday.n_day_processes("maize", soil_n=form)
    soil = soil_side.soil_n_processes("maize", soil_n=form, plant_n=False, stemp=form == "computed")
    for k, v in soil.items():
        assert procs[k].name == v.name and procs[k].reads == v.reads and procs[k].writes == v.writes, k
    rows = {e.name("maize") for e in s.SOIL_N_ROWS.values()}
    assert set(soil) <= rows


def test_the_shared_functions_take_no_default_slot_or_form() -> None:
    for f in (
        soil_side.soil_n_processes, soil_side.solutes_entries, soil_side.soil_om_entries,
        soil_side.n_remap_in_entry, soil_side.publish_n_uptake_entry, soil_side.soil_n_initial_entries,
        soil_side.soil_n_outputs, soil_side.soil_n_paths,
    ):  # fmt: skip
        sig = inspect.signature(f)
        for name in ("slot", "soil_n"):
            if name in sig.parameters:
                assert sig.parameters[name].default is inspect.Parameter.empty, (f.__name__, name)


def test_the_soil_input_builders_require_the_crop() -> None:
    from agrijax.sites.soil_n_side import native_soil_n_records
    from agrijax.sites.soil_om_inputs import soil_om_inputs

    for f in (native_soil_n_records, soil_om_inputs):
        assert inspect.signature(f).parameters["crop"].default is inspect.Parameter.empty, f.__name__


# ------------------------------------------------------------------ PN8: plant-available N at RATE
def test_the_maize_day_has_no_plant_n_entry_or_write() -> None:
    """CERES-Maize reads no PN8: its day has no ``solutes.plant_n`` entry, nothing writes
    ``iface.soil_n_plant``, and its tables have neither N14 nor PN8."""
    for form in ("replay", "computed"):
        procs = nday.n_day_processes("maize", soil_n=form)
        assert "solutes.plant_n" not in procs, form
        assert not [k for k, p in procs.items() if any("soil_n_plant" in w for w in p.writes)], form
        assert not [k for k, p in procs.items() if any("soil_n_plant" in r for r in p.reads)], form
    assert not [e for e in (*c.N_DAY_TABLE, *c.N_DAY_SOIL_TABLE) if e.row in s.SOIL_N_PLANT_ROWS]
    assert "PN8" not in c.N_PORTS and "PN8" not in c.N_SOIL_PORTS


def test_the_plant_n_row_and_port_are_ready() -> None:
    from agrijax.core.process import registry
    from agrijax.iface.nitrogen import SoilNPlant
    from agrijax.processes.solutes.plant_n import PLANT_N_KEY, solutes_plant_n

    row = s.SOIL_N_PLANT_ROWS["N14"]
    assert (row.phase, row.entry, row.key, row.ports_out) == (
        "rate",
        "solutes.plant_n",
        PLANT_N_KEY,
        ("PN8",),
    )
    assert PLANT_N_KEY not in set(registry) and solutes_plant_n.writes == ("plant_out",)
    port = s.SOIL_N_PLANT_PORTS["PN8"]
    assert port.record is SoilNPlant and port.path == "iface.soil_n_plant"
    assert port.producers == ("solutes.plant_n",) and port.consumers == ()
    assert [n for n, _ in port.fields] == ["no3_plant_ppm", "nh4_plant_ppm"]
    part = s.CropPortPart(consumers=("crops.{slot}.n_uptake (rate)",))
    assert s.compose_ports(s.SOIL_N_PLANT_PORTS, {"PN8": part})["PN8"].consumers == part.consumers
    with pytest.raises(ValueError, match="computed"):
        soil_side.soil_n_processes("x", soil_n="replay", plant_n=True, stemp=False)
    # plant_n adds exactly the entry, right after the soil modules' RATE in the table
    for stemp in (True, False):
        on = soil_side.soil_n_processes("x", soil_n="computed", plant_n=True, stemp=stemp)
        off = soil_side.soil_n_processes("x", soil_n="computed", plant_n=False, stemp=stemp)
        assert set(on) - set(off) == {"solutes.plant_n"} and set(off) <= set(on)
        assert on["solutes.plant_n"].writes == ("iface.soil_n_plant",)


def _soil_case() -> tuple[Any, Any, Any, Any, Any]:
    """The computed nitrogen day's synthetic season (``tests/unit/test_day_dssat486_n.py``): params, the
    day-0 forcing, the maize day's morning state, the soil side's SEASINIT inputs and the initial SW."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from agrijax.models.day_dssat486_soil_n_adapters import NSoilSeasinit
    from agrijax.processes.soil_heat.stemp import SoilTempWeather

    from .test_day_dssat486_n import _BD, _site, crop_case, soil_inputs

    params, forcing, state = soil_inputs()
    dt = state["solutes"].kg2ppm.dtype
    a = lambda x: jnp.asarray(np.asarray(x, dtype=float), dt)  # noqa: E731
    dl, site, f = np.asarray(crop_case.DLAYR), _site(), forcing["crop"]
    soil = params["soil"].soil
    seasinit = NSoilSeasinit(
        ds=a(np.cumsum(dl)), dlayr=a(dl), bd=a(_BD), ll=a(site.ll), dul=a(site.dul),
        weather=SoilTempWeather(
            doy=a(np.asarray(f.yrdoy)[0] % 1000), srad=f.srad[0], tmax=f.tmax[0], tavg=forcing["hourly"].tgroav[0]
        ),
    )  # fmt: skip
    sw0 = soil.ll + 0.7 * (soil.dul - soil.ll)
    return params, jax.tree.map(lambda x: x[0], forcing), state, seasinit, sw0


def _plant_n_inputs() -> tuple[Any, Any, Any, Any]:
    """:func:`_soil_case` and the soil side's morning entries with PN8."""
    params, f0, state, seasinit, sw0 = _soil_case()
    entries = soil_side.soil_n_initial_entries(
        state, slot="maize", soil_n="computed", sw=sw0, n_crop=1, plant_n=True, stemp=True, params=params,
        seasinit=seasinit,
    )  # fmt: skip
    return params, f0, state, entries


def test_plant_n_is_the_soilni_rate_pseudo_integration() -> None:
    """At SEASINIT PN8 is ``NO3``, ``NH4`` (PN7's concentrations, ``SOILNI.for:998-999``); after
    ``solutes.rate`` it is ``(SNO3 + DLTSNO3) KG2PPM`` as the ``SoilNi`` RATE kernel forms it itself
    (its ``no3_plant``, ``nh4_plant``), bit for bit, and the day's RATE changed it."""
    import numpy as np

    params, f0, state, entries = _plant_n_inputs()
    b = lambda x: np.asarray(x).tobytes()  # noqa: E731
    for k in ("sno3", "snh4", "kg2ppm", "no3_plant", "nh4_plant"):  # the same SEASINIT as the day's
        assert b(getattr(entries["solutes"], k)) == b(getattr(state["solutes"], k)), k
    pn8 = entries["iface.soil_n_plant"]
    conc = state["iface"]["soil_n_conc"]
    assert b(pn8.no3_plant_ppm) == b(conc.no3_ppm) and b(pn8.nh4_plant_ppm) == b(conc.nh4_ppm)
    procs = nday.n_day_processes("maize", soil_n="computed")
    s1 = soil_side.insert_paths(procs["solutes.rate"](state, params, f0), {"iface.soil_n_plant": pn8})
    s2 = soil_side.soil_n_plant_entry()(s1, params, f0)
    got = s2["iface"]["soil_n_plant"]
    assert b(got.no3_plant_ppm) == b(s1["solutes"].no3_plant)
    assert b(got.nh4_plant_ppm) == b(s1["solutes"].nh4_plant)
    assert np.all(np.isfinite(np.asarray(got.no3_plant_ppm))) and b(got.no3_plant_ppm) != b(pn8.no3_plant_ppm)
    assert b(s2["solutes"].sno3) == b(s1["solutes"].sno3)  # reads only


# ------------------------------------------------------------------ a crop's rows
@pytest.mark.parametrize("form", ["replay", "computed"])
def test_the_table_composer_gives_the_maize_tables(form: str) -> None:
    """:func:`soil_n_day_table` on the maize day without nitrogen and CERES-Maize's nitrogen rows gives
    the nitrogen day's table, object for object; with ``plant_n`` it adds only N14 after N10."""
    from agrijax.iface.contract import DSSAT_DAY_TABLE

    r = {e.row: e for e in c.N_DAY_SOIL_TABLE}
    kw: dict[str, Any] = {
        "replace": {"D7": r["D7n"], "D13": r["D13n"], "D14": r["D14n"]},
        "insert_before": {
            "crops.{slot}.growth": (r["N3"], r["N4"]),
            "crops.{slot}.roots": (r["N5"], r["N6"], r["N7"]),
        },
        "remap_before": "crops.{slot}.n_conc",
        "publish_after": "crops.{slot}.publish",
    }
    want = c.N_DAY_TABLE if form == "replay" else c.N_DAY_SOIL_TABLE
    stemp = form == "computed"  # the maize day has no STEMP of its own
    got = s.soil_n_day_table(form, DSSAT_DAY_TABLE, plant_n=False, stemp=stemp, **kw)
    assert len(got) == len(want) and all(a is b for a, b in zip(got, want, strict=True))
    if form == "computed":
        more = s.soil_n_day_table(form, DSSAT_DAY_TABLE, plant_n=True, stemp=True, **kw)
        i = [e.row for e in more].index("N10")
        assert more[i + 1] is s.SOIL_N_PLANT_ROWS["N14"]
        assert more[: i + 1] + more[i + 2 :] == got
    else:
        with pytest.raises(ValueError, match="computed"):
            s.soil_n_day_table(form, DSSAT_DAY_TABLE, plant_n=True, stemp=False, **kw)
        with pytest.raises(ValueError, match="computed"):
            s.soil_n_day_table(form, DSSAT_DAY_TABLE, plant_n=False, stemp=True, **kw)
    with pytest.raises(ValueError, match="no_such"):
        s.soil_n_day_table(
            form, DSSAT_DAY_TABLE, plant_n=False, stemp=stemp, **{**kw, "remap_before": "no_such"}
        )


# ------------------------------------------------------------------ the crop code reaches the records
def test_native_soil_n_records_passes_the_crop(monkeypatch: pytest.MonkeyPatch) -> None:
    """``native_soil_n_records`` hands the crop code it is given to ``soil_om_inputs`` (the senescence
    fractions of SoilOrg are the crop's), whatever the code; nothing else is read (stubs)."""
    import dataclasses

    import agrijax.io.dssat.native_management as mgmt
    import agrijax.io.dssat.native_soil as nsoil
    import agrijax.sites.soil_n_inputs as sni
    import agrijax.sites.soil_om_inputs as som
    from agrijax.sites.soil_n_side import native_soil_n_records

    @dataclasses.dataclass
    class _Rec:
        pass

    seen: list[str] = []

    def om(*a: Any, crop: str, **k: Any) -> tuple[_Rec, _Rec]:
        seen.append(crop)
        return _Rec(), _Rec()

    monkeypatch.setattr(mgmt, "treatment_levels", lambda x, t: {"FL": 1})
    monkeypatch.setattr(mgmt, "switches", lambda x, t: type("S", (), {"mesol": "2"})())
    monkeypatch.setattr(nsoil, "find_soil_profile", lambda sid, dirs: object())
    monkeypatch.setattr(nsoil, "native_soil", lambda prof, mesol: object())
    monkeypatch.setattr(sni, "soil_n_inputs", lambda *a, **k: (_Rec(), _Rec()))
    monkeypatch.setattr(som, "soil_om_inputs", om)
    x = {"FIELDS": {1: {"ID_SOIL": "XX"}}}
    for crop in ("XA", "XB", "MZ"):
        native_soil_n_records("a.MZX", x, 1, days=[2000001], nl=2, engine="e", standard_data="d", crop=crop)
    assert seen == ["XA", "XB", "MZ"]


# ------------------------------------------------------------------ another slot, with or without STEMP
def test_the_ports_with_the_crops_own_stemp() -> None:
    """Without the soil side's STEMP: no P16, and PC3 lists the soil modules' readers with no producer
    until the crop's part names its STEMP."""
    on, off = s.soil_n_computed_ports(stemp=True), s.soil_n_computed_ports(stemp=False)
    assert "P16" in on and "P16" not in off and set(off) == set(on) - {"P16"}
    assert on["PC3"].producers == ("soil_heat.stemp",) and off["PC3"].producers == ()
    assert off["PC3"].consumers == on["PC3"].consumers and off["PC3"].lags == on["PC3"].lags
    part = s.CropPortPart(producers=("soil_heat.stemp",), consumers=("crops.{slot}.growth (st)",))
    pc3 = s.compose_ports(off, {"PC3": part})["PC3"]
    assert pc3.producers == ("soil_heat.stemp",) and pc3.consumers[0] == "crops.{slot}.growth (st)"


def _reslot(tree: Any, a: str, b: str) -> Any:
    if isinstance(tree, dict):
        return {(b if k == a else k): _reslot(v, a, b) for k, v in tree.items()}
    return tree


def _drop(tree: dict[str, Any], path: str) -> dict[str, Any]:
    head, _, rest = path.partition(".")
    out = dict(tree)
    if rest:
        out[head] = _drop(out[head], rest)
    else:
        del out[head]
    return out


def _same(a: Any, b: Any) -> None:
    import jax
    import numpy as np

    fa, ta = jax.tree_util.tree_flatten_with_path(a)
    fb, tb = jax.tree_util.tree_flatten_with_path(b)
    assert ta == tb
    for (pa, va), (pb, vb) in zip(fa, fb, strict=True):
        assert pa == pb and np.asarray(va).tobytes() == np.asarray(vb).tobytes(), jax.tree_util.keystr(pa)


@pytest.mark.parametrize("stemp", [True, False])
def test_another_slot_with_and_without_its_own_stemp(stemp: bool) -> None:
    """The soil side for the slot ``crop2`` on the synthetic season: its morning entries added to a
    crop state that lacks them rebuild the maize day's (renamed) state leaf for leaf; without the soil
    side's STEMP they hold no ``soil_heat`` and no PC3 and use the crop's (and refuse a state without
    it); every entry traces with the jaxpr of the maize slot's, and without the soil side's STEMP reads
    no ``soil_heat`` and no hourly weather (the crop's day owns P16, with its PAR)."""
    import jax

    from agrijax.iface.nitrogen import SoilNPlant

    params, f0, state, seasinit, sw0 = _soil_case()
    full = _reslot(state, "maize", "crop2")
    soil = [
        "iface.root_n_uptake.crop2", "iface.crop_soil_n.crop2", "solutes", "soil_om", "iface.som_n_flux",
        "iface.soil_n", "iface.soil_n_conc", *(["soil_heat", "iface.soil_temp_dssat"] if stemp else []),
    ]  # fmt: skip
    crop_state = full
    for p in soil:
        crop_state = _drop(crop_state, p)
    si = seasinit if stemp else seasinit.replace(weather=None)
    kw: dict[str, Any] = {
        "slot": "crop2", "soil_n": "computed", "sw": sw0, "n_crop": 1, "stemp": stemp,
        "params": params, "seasinit": si,
    }  # fmt: skip
    entries = soil_side.soil_n_initial_entries(crop_state, plant_n=True, **kw)
    assert ("soil_heat" in entries) is stemp and ("iface.soil_temp_dssat" in entries) is stemp
    pn8 = entries.pop("iface.soil_n_plant")
    assert isinstance(pn8, SoilNPlant)
    st = soil_side.insert_paths(crop_state, entries)
    _same(st, full)
    if not stemp:
        with pytest.raises(ValueError, match="PC3"):
            soil_side.soil_n_initial_entries(_drop(crop_state, "iface.soil_temp_dssat"), plant_n=False, **kw)
        with pytest.raises(ValueError, match="soil_heat"):
            soil_side.soil_n_params(solutes=None, soil_om=None, soil_heat=params["soil_heat"], stemp=False)
    st = soil_side.insert_paths(st, {"iface.soil_n_plant": pn8})
    procs = soil_side.soil_n_processes("crop2", soil_n="computed", plant_n=True, stemp=stemp)
    assert ("soil_heat.stemp" in procs) is stemp
    maize = soil_side.soil_n_processes("maize", soil_n="computed", plant_n=True, stemp=True)
    stm = soil_side.insert_paths(state, {"iface.soil_n_plant": pn8})
    fs = f0 if stemp else {k: v for k, v in f0.items() if k != "hourly"}
    for k, p in procs.items():
        if not stemp:
            assert not [r for r in p.reads if r.startswith("soil_heat")], k
        j = str(jax.make_jaxpr(lambda x, p=p: p(x, params, fs))(st))
        m = maize[k.replace("crop2", "maize")]
        assert j == str(jax.make_jaxpr(lambda x, m=m: m(x, params, f0))(stm)), k
    out = soil_side.soil_n_outputs(st, slot="crop2", soil_n="computed")
    assert out["st"] is st["iface"]["soil_temp_dssat"].st


def test_another_slot_replay_places_what_its_entries_read() -> None:
    """The replay form for a slot that is not maize: the soil side places P20 and PN7 (and P19, P22),
    so ``n_remap_in`` and the outputs run with only the crop's own P21 and P18 added."""
    import jax.numpy as jnp

    from agrijax.iface.crop import CropNUptake, CropResidueOut

    nl = 4
    entries = soil_side.soil_n_initial_entries(
        {}, slot="crop2", soil_n="replay", sw=jnp.full((nl,), 0.2), n_crop=1, plant_n=False, stemp=False
    )
    assert {"iface.crop_soil_n.crop2", "iface.soil_n_conc", "iface.soil_n"} <= set(entries)
    crop = {
        "iface.n_uptake.crop2": CropNUptake.zeros(1, nl),
        "iface.crop_residue.crop2": CropResidueOut.zeros(1, nl),
    }
    st = soil_side.insert_paths({}, {**entries, **crop})
    st = soil_side.n_remap_in_entry("crop2")(st, {}, {})
    out = soil_side.soil_n_outputs(st, slot="crop2", soil_n="replay")
    assert out["crop_sno3"].shape == (nl,)
    with pytest.raises(ValueError, match="computed"):
        soil_side.soil_n_initial_entries(
            {}, slot="crop2", soil_n="replay", sw=jnp.full((nl,), 0.2), n_crop=1, plant_n=False, stemp=True
        )
