"""The nitrogen records of :mod:`agrijax.iface.nitrogen` (PN4-PN7, the soil-nitrogen inputs
:class:`SoilNInitial`, :class:`SoilNAdditions` and the organic-matter inputs :class:`SoilOmInitial`,
:class:`SoilOmAdditions`), data-free.

* every record has the fields, units, dims, grids and Fortran names of the nitrogen design, and
  its constructors give the declared shapes and the documented defaults;
* the module docstring's port table and :data:`N_PORT_ROWS` agree with each other and with the
  producers, consumers and phases of the nitrogen day's order, for PN4-PN7 and the reused P18-P22;
* the records validate: :func:`check_tree_dims` and ``AGRI_JAX_CHECK=1`` accept a process writing
  them, and :func:`record_problems` finds nothing against a port spec built from the same fields;
* no clash: none of the four class names is defined elsewhere in ``agrijax.iface``, none of the four
  paths is a path of ``PORTS`` or ``DSSAT_PORTS``, and the reused records are the classes ``PORTS``
  names for P18-P22;
* the inputs: :class:`SoilNInitial` and :class:`SoilOmInitial` are ``Params``, :class:`SoilNAdditions`
  and :class:`SoilOmAdditions` ``Forcing`` (time axis first); their fields, units, dims and Fortran
  names are the frozen interface of the inorganic-nitrogen and organic-matter slots, their constructors give the declared shapes, dtypes and defaults in both precisions, and a
  one-day slice of the forcing has the per-day shapes;
* the grid-override probe: the P19/P22 records declare ``grid="rzwqm2_nodes"``; an override of their grid
  to ``dssat_layers`` is rejected by :func:`record_problems` (the record metadata wins), while a
  binding that leaves the grid to the day (``grid=None``, the precedent of ``DSSAT_PORTS["P4"]``)
  passes.
"""

from __future__ import annotations

import dataclasses
import importlib
import pkgutil
import re
import types

import jax
import jax.numpy as jnp
import pytest

import agrijax.iface
import agrijax.iface.nitrogen as nmod
from agrijax.core.dims import check_tree_dims
from agrijax.core.process import CHECK_ENV, process
from agrijax.core.state import Forcing, Params, State, field
from agrijax.iface.contract import DSSAT_PORTS, PORTS, FieldSpec, PortSpec, record_problems
from agrijax.iface.nitrogen import (
    N_PORT_ROWS,
    REUSED_RECORDS,
    SOM_GRID,
    CropNFactor,
    CropTissueN,
    SoilNAdditions,
    SoilNConc,
    SoilNInitial,
    SoilOmAdditions,
    SoilOmInitial,
    SomNFlux,
)

NEW = {"PN4": CropTissueN, "PN5": SomNFlux, "PN6": CropNFactor, "PN7": SoilNConc}
INPUTS = (SoilNInitial, SoilNAdditions, SoilOmInitial, SoilOmAdditions)
PATHS = {
    "PN4": "iface.crop_tissue_n.{slot}",
    "PN5": "iface.som_n_flux",
    "PN6": "iface.crop_nfac.{slot}",
    "PN7": "iface.soil_n_conc",
}
C, L, L0 = ("n_crop",), ("n_layer",), ("n_layer+1",)

# field -> (unit, dims, grid, fortran_name) of the nitrogen design (PN4 carries grosub_stage, see
# the CropTissueN docstring)
FIELDS: dict[type, dict[str, tuple[str, tuple[str, ...], str | None, str]]] = {
    CropTissueN: {
        "tanc": ("g g-1", C, None, "TANC"),
        "tcnp": ("g g-1", C, None, "TCNP"),
        "tmnc": ("g g-1", C, None, "TMNC"),
        "rmnc": ("g g-1", C, None, "RMNC"),
        "stovwt": ("g plant-1", C, None, "STOVWT"),
        "rtwt": ("g plant-1", C, None, "RTWT"),
        "stovn": ("g plant-1", C, None, "STOVN"),
        "rootn": ("g plant-1", C, None, "ROOTN"),
        "ranc": ("g g-1", C, None, "RANC"),
        "vmnc": ("g g-1", C, None, "VMNC"),
        "xstage": ("-", C, None, "XSTAGE"),
        "grosub_stage": ("-", C, None, "ISTAGE"),
    },
    SomNFlux: {
        "mnr": ("kg ha-1 d-1", L0, SOM_GRID, "MNR"),
        "imm": ("kg ha-1 d-1", L0, SOM_GRID, "IMM"),
        "ssomc": ("kg ha-1", L0, SOM_GRID, "SSOMC"),
        "litc": ("kg ha-1", L0, SOM_GRID, "LITC"),
        "somlitc": ("kg ha-1", L0, SOM_GRID, "SomLitC"),
    },
    CropNFactor: {
        "nfac": ("-", C, None, "NFAC"),
        "xnf": ("-", C, None, "XNF"),
        "tnlab": ("g plant-1", C, None, "TNLAB"),
        "rnlab": ("g plant-1", C, None, "RNLAB"),
        "npool1": ("g plant-1", C, None, "NPOOL1"),
        "npool2": ("g plant-1", C, None, "NPOOL2"),
    },
    SoilNConc: {
        "no3_ppm": ("mg kg-1", L, "dssat_layers", "NO3"),
        "nh4_ppm": ("mg kg-1", L, "dssat_layers", "NH4"),
        "kg2ppm": ("mg kg-1 ha kg-1", L, "dssat_layers", "KG2PPM"),
    },
}

T, TL, TL0 = ("T",), ("T", "n_layer"), ("T", "n_layer+1")
P3, TP3 = ("3",), ("T", "3")
# field -> (unit, dims, grid, fortran_name) of the soil-nitrogen inputs (frozen: a change is a record
# commit of its own)
INPUT_FIELDS: dict[type, dict[str, tuple[str, tuple[str, ...], str | None, str]]] = {
    SoilNInitial: {
        "no3_init": ("mg kg-1", L, "dssat_layers", "NO3"),
        "nh4_init": ("mg kg-1", L, "dssat_layers", "NH4"),
        "ph": ("-", L, "dssat_layers", "PH"),
        "cec": ("-", L, "dssat_layers", "CEC"),
        "adcoef": ("cm3 g-1", L, "dssat_layers", "ADCOEF"),
        "oc": ("%", L, "dssat_layers", "OC"),
    },
    SoilNAdditions: {
        "add_no3": ("kg ha-1 d-1", TL, "dssat_layers", "ADDSNO3"),
        "add_nh4": ("kg ha-1 d-1", TL, "dssat_layers", "ADDSNH4"),
        "add_urea": ("kg ha-1 d-1", TL, "dssat_layers", "ADDUREA"),
        "add_oxu": ("kg ha-1 d-1", T, None, "ADDOXU"),
        "add_oxh4": ("kg ha-1 d-1", T, None, "ADDOXH4"),
        "add_oxn3": ("kg ha-1 d-1", T, None, "ADDOXN3"),
        "fert_day": ("-", T, None, "FERTDAY"),
        "fertype": ("-", T, None, "FERTYPE"),
        "uninco": ("-", T, None, "UNINCO"),
        "iuon": ("-", T, None, "IUON"),
        "urea_flush": ("-", T, None, "IUOF"),
        "lfd10": ("YYYYDDD", T, None, "LFD10"),
    },
    SoilOmInitial: {
        "icrt": ("kg ha-1", (), None, "ICRT"),
        "icnod": ("kg ha-1", (), None, "ICNOD"),
        "icres": ("kg ha-1", (), None, "ICRES"),
        "icren": ("%", (), None, "ICREN"),
        "icrip": ("%", (), None, "ICRIP"),
        "icrid": ("cm", (), None, "ICRID"),
        "init_frac": ("-", P3, None, "PRCHO"),
        "init_rcn": ("%", (), None, "RCN"),
        "sen_frac": ("-", P3, None, "SEN_PRCHO"),
        "oc": ("%", L, "dssat_layers", "OC"),
        "totn": ("%", L, "dssat_layers", "TOTN"),
        "bd": ("g cm-3", L, "dssat_layers", "BD"),
        "dmod": ("-", (), None, "DMOD"),
    },
    SoilOmAdditions: {
        "res_day": ("-", T, None, "RESDAT"),
        "res_wt": ("kg ha-1 d-1", TL0, SOM_GRID, "ResWt"),
        "res_n": ("kg ha-1 d-1", TL0, SOM_GRID, "ResE"),
        "res_frac": ("-", TP3, None, "PRCHO"),
        "restype": ("-", T, None, "RESTYPE"),
        "cum_res_wt": ("kg ha-1", T, None, "CumResWt"),
        "cum_res_n": ("kg ha-1", T, None, "CumResE"),
    },
}
_FLOAT_INPUTS = {"no3_init", "nh4_init", "ph", "cec", "adcoef", "oc", "add_no3", "add_nh4", "add_urea"}
_FLOAT_INPUTS |= {"add_oxu", "add_oxh4", "add_oxn3"}
_BOOL_INPUTS = {"fert_day", "uninco", "iuon", "urea_flush"}

# producer and (consumer, phase) of every port of the nitrogen day, in the DSSAT-CSM day order
EXPECTED_ROWS = {
    "PN4": (
        "crops.{slot}.n_conc",
        {
            "n_supply.{slot}.ceres_maize_nfacto": "same day",
            "crops.{slot}.n_tissue": "same day",
            "crops.{slot}.n_uptake": "same day",
            "crops.{slot}.n_floor": "same day",
        },
    ),
    "PN5": (
        "soil_om.rate (mnr, imm); soil_om.integr (ssomc, litc, somlitc)",
        {"solutes.rate": "mnr, imm: same day; ssomc, litc, somlitc: lag 1"},
    ),
    "PN6": ("n_supply.{slot}.ceres_maize_nfacto", {"crops.{slot}.n_tissue": "same day"}),
    "PN7": (
        "solutes.integr (replay: solutes.forcing_replay)",
        {
            "crops.{slot}.n_uptake": "kg2ppm: same day",
            "crops.{slot}.roots": "kg2ppm: same day",
            "soil_om.rate": "no3_ppm, nh4_ppm, kg2ppm: lag 1",
        },
    ),
    "P18": ("crops.{slot}.n_uptake", {"soil_om.rate": "lag 1"}),
    "P19": (
        "solutes.integr (replay: solutes.forcing_replay)",
        {"crops.{slot}.n_remap_in": "same day"},
    ),
    "P20": (
        "crops.{slot}.n_remap_in",
        {"crops.{slot}.n_uptake": "same day", "crops.{slot}.roots": "same day"},
    ),
    "P21": ("crops.{slot}.n_uptake", {"crops.{slot}.publish_n_uptake": "same day"}),
    "P22": ("crops.{slot}.publish_n_uptake", {"solutes.rate": "lag 1"}),
}


# ------------------------------------------------------------------------------------- fields
@pytest.mark.parametrize("cls", list(FIELDS), ids=lambda c: c.__name__)
def test_fields_units_dims_grids(cls: type) -> None:
    fs = {f.name: f.metadata for f in dataclasses.fields(cls)}
    assert list(fs) == list(FIELDS[cls]), "field names and order"
    for name, (unit, dims, grid, fname) in FIELDS[cls].items():
        m = fs[name]
        assert (m["unit"], m["dims"], m.get("grid"), m["fortran_name"]) == (unit, dims, grid, fname), name
        assert m["description"].strip(), name
        assert not m.get("port", False), name


def test_at_most_twelve_fields_per_record() -> None:
    """AJ014 (``MAX_PORT_FIELDS = 12``) holds when the nitrogen day declares these records as ports."""
    from agrijax.iface.contract import MAX_PORT_FIELDS

    for cls in NEW.values():
        assert len(dataclasses.fields(cls)) <= MAX_PORT_FIELDS, cls.__name__


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_constructors_shapes_and_defaults(dtype) -> None:
    if dtype is jnp.float64 and not jax.config.read("jax_enable_x64"):
        pytest.skip("needs float64")
    n_crop, n_layer = 2, 20
    t = CropTissueN.zeros(n_crop, dtype)
    for name in FIELDS[CropTissueN]:
        x = getattr(t, name)
        assert x.shape == (n_crop,), name
        assert jnp.all(x == 0), name
    assert t.tanc.dtype == dtype and t.grosub_stage.dtype == jnp.int32

    s = SomNFlux.zeros(n_layer, dtype)
    for name in FIELDS[SomNFlux]:
        x = getattr(s, name)
        assert x.shape == (n_layer + 1,) and x.dtype == dtype and jnp.all(x == 0), name

    f = CropNFactor.initial(n_crop, dtype)
    assert jnp.all(f.nfac == 1.0) and f.nfac.dtype == dtype
    for name in ("xnf", "tnlab", "rnlab", "npool1", "npool2"):
        assert jnp.all(getattr(f, name) == 0.0), name

    c = SoilNConc.zeros(n_layer, dtype)
    for name in FIELDS[SoilNConc]:
        x = getattr(c, name)
        assert x.shape == (n_layer,) and x.dtype == dtype and jnp.all(x == 0), name

    sizes = check_tree_dims({"t": t, "s": s, "f": f, "c": c})
    assert sizes == {"n_crop": n_crop, "n_layer": n_layer}


@pytest.mark.parametrize("cls", INPUTS, ids=lambda c: c.__name__)
def test_input_fields_units_dims_grids(cls: type) -> None:
    from agrijax.core.units import parse_unit

    fs = {f.name: f.metadata for f in dataclasses.fields(cls)}
    assert list(fs) == list(INPUT_FIELDS[cls]), "field names and order"
    for name, (unit, dims, grid, fname) in INPUT_FIELDS[cls].items():
        m = fs[name]
        assert (m["unit"], m["dims"], m.get("grid"), m["fortran_name"]) == (unit, dims, grid, fname), name
        assert m["description"].strip(), name
        assert not m.get("port", False), name
        parse_unit(m["unit"])
    assert issubclass(SoilNInitial, Params) and issubclass(SoilNAdditions, Forcing)
    assert issubclass(SoilOmInitial, Params) and issubclass(SoilOmAdditions, Forcing)


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_input_constructors_shapes_and_defaults(dtype) -> None:
    if dtype is jnp.float64 and not jax.config.read("jax_enable_x64"):
        pytest.skip("needs float64")
    n_days, n_layer, yrsim = 7, 20, 1982056
    p = SoilNInitial.zeros(n_layer, dtype)
    for name in INPUT_FIELDS[SoilNInitial]:
        x = getattr(p, name)
        assert x.shape == (n_layer,) and x.dtype == dtype and jnp.all(x == 0), name
    a = SoilNAdditions.none(n_days, n_layer, yrsim, dtype)
    assert a.n_days == n_days
    for name, (_, dims, _, _) in INPUT_FIELDS[SoilNAdditions].items():
        x = getattr(a, name)
        assert x.shape == ((n_days, n_layer) if dims == TL else (n_days,)), name
        if name in _FLOAT_INPUTS:
            assert x.dtype == dtype and jnp.all(x == 0), name
        elif name in _BOOL_INPUTS:
            assert x.dtype == jnp.bool_ and not jnp.any(x), name
    assert a.fertype.dtype == jnp.int32 and jnp.all(a.fertype == 0)
    assert a.lfd10.dtype == jnp.int32 and jnp.all(a.lfd10 == yrsim)
    sizes = check_tree_dims({"p": p, "a": a})
    assert sizes == {"n_layer": n_layer, "T": n_days}
    # one day of the forcing (the runtime's scan slice) has the per-day shapes
    day = jax.tree_util.tree_map(lambda x: x[3], a)
    assert day.add_no3.shape == (n_layer,) and day.add_oxu.shape == () and day.lfd10.shape == ()


def test_initial_oc_is_required() -> None:
    """``oc`` (the season-start organic carbon of the oxidation layer) has no default: a record
    built without it is refused, one built with it validates."""
    z = jnp.zeros((20,))
    with pytest.raises(TypeError, match="oc"):
        SoilNInitial(no3_init=z, nh4_init=z, ph=z, cec=z, adcoef=z)  # type: ignore[call-arg]
    p = SoilNInitial(no3_init=z, nh4_init=z, ph=z, cec=z, adcoef=z, oc=z)
    assert p.oc.shape == (20,)
    assert check_tree_dims({"p": p}) == {"n_layer": 20}
    oc = SoilNInitial.zeros(20).replace(oc=jnp.ones(20)).oc
    assert oc.shape == (20,) and float(oc[0]) == 1.0


@pytest.mark.allow_skip(reason="the float64 case needs jax_enable_x64 (skipped in the float32 pass)")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_om_input_constructors_shapes_and_defaults(dtype) -> None:
    if dtype is jnp.float64 and not jax.config.read("jax_enable_x64"):
        pytest.skip("needs float64")
    n_days, n_layer = 6, 20
    p = SoilOmInitial.zeros(n_layer, dtype)
    for name, (_, dims, _, _) in INPUT_FIELDS[SoilOmInitial].items():
        x = getattr(p, name)
        want = {(): (), P3: (3,), L: (n_layer,)}[dims]
        assert x.shape == want and x.dtype == dtype and jnp.all(x == 0), name
    a = SoilOmAdditions.none(n_days, n_layer, dtype)
    assert a.n_days == n_days
    for name, (_, dims, _, _) in INPUT_FIELDS[SoilOmAdditions].items():
        x = getattr(a, name)
        want = {T: (n_days,), TL0: (n_days, n_layer + 1), TP3: (n_days, 3)}[dims]
        assert x.shape == want and not jnp.any(x), name
    assert a.res_day.dtype == jnp.bool_ and a.restype.dtype == jnp.int32
    for name in ("res_wt", "res_n", "res_frac", "cum_res_wt", "cum_res_n"):
        assert getattr(a, name).dtype == dtype, name
    sizes = check_tree_dims({"p": p, "a": a, "n": SoilNInitial.zeros(n_layer, dtype)})
    assert sizes == {"n_layer": n_layer, "T": n_days}
    day = jax.tree_util.tree_map(lambda x: x[2], a)
    assert day.res_wt.shape == (n_layer + 1,) and day.res_frac.shape == (3,) and day.res_day.shape == ()


def test_input_dims_mismatch_is_caught() -> None:
    from agrijax.core.dims import DimsError

    a = SoilNAdditions.none(5, 20, 1982056)
    with pytest.raises(DimsError):
        check_tree_dims({"a": a.replace(add_urea=jnp.zeros((5, 19))), "p": SoilNInitial.zeros(20)})
    with pytest.raises(DimsError):
        check_tree_dims({"a": a.replace(lfd10=jnp.zeros((4,), jnp.int32))})


def test_dims_mismatch_is_caught() -> None:
    from agrijax.core.dims import DimsError

    bad = SomNFlux.zeros(20).replace(mnr=jnp.zeros(19))
    with pytest.raises(DimsError):
        check_tree_dims({"s": bad, "c": SoilNConc.zeros(20)})


# --------------------------------------------------------------------------------- port table
def _doc_rows() -> dict[str, dict[str, object]]:
    """``{id: {"record", "path", "from", "to"}}`` of the module docstring's port table."""
    out: dict[str, dict[str, object]] = {}
    cur: dict[str, object] | None = None
    for line in (nmod.__doc__ or "").splitlines():
        m = re.match(r"^    (PN\d|P\d\d)  (\S+)  (\S+)$", line)
        if m:
            cur = {"record": m.group(2), "path": m.group(3), "from": "", "to": []}
            out[m.group(1)] = cur
            continue
        m = re.match(r"^         (from|to  ) (.+)$", line)
        if m and cur is not None:
            if m.group(1) == "from":
                cur["from"] = m.group(2)
            else:
                to = cur["to"]
                assert isinstance(to, list)
                to.append(m.group(2))
    return out


def test_port_rows_match_the_plan() -> None:
    rows = {r.id: r for r in N_PORT_ROWS}
    assert list(rows) == ["PN4", "PN5", "PN6", "PN7", "P18", "P19", "P20", "P21", "P22"]
    for pid, (producer, consumers) in EXPECTED_ROWS.items():
        r = rows[pid]
        assert r.producer == producer, pid
        assert dict(r.consumers) == consumers, pid
    for pid, cls in NEW.items():
        assert rows[pid].path == PATHS[pid] and rows[pid].record is cls
    for pid, cls in REUSED_RECORDS.items():
        assert rows[pid].record is cls and rows[pid].path == PORTS[pid].path


def test_docstring_table_matches_the_rows() -> None:
    doc = _doc_rows()
    assert list(doc) == [r.id for r in N_PORT_ROWS]
    for r in N_PORT_ROWS:
        d = doc[r.id]
        assert (d["record"], d["path"], d["from"]) == (r.record.__name__, r.path, r.producer), r.id
        assert d["to"] == [f"{entry} ({phase})" for entry, phase in r.consumers], r.id


# ---------------------------------------------------------------------------------- validation
class _Holder(State):
    tissue: CropTissueN
    flux: SomNFlux
    nfac: CropNFactor
    conc: SoilNConc
    k: jnp.ndarray = field(unit="-", dims=())


def test_records_validate_under_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """A process that writes every record field passes the ``AGRI_JAX_CHECK=1`` write check; one that
    writes a record it does not declare fails it."""

    def fill(state: _Holder, params, forcing) -> _Holder:
        t = state.tissue.replace(tanc=state.tissue.tanc + 0.04, grosub_stage=state.tissue.grosub_stage + 1)
        return state.replace(
            tissue=t,
            flux=state.flux.replace(ssomc=state.flux.ssomc + 1.0),
            nfac=state.nfac.replace(xnf=state.nfac.xnf + 0.15),
            conc=state.conc.replace(kg2ppm=state.conc.kg2ppm + 0.5),
        )

    ok = process(
        fill,
        reads=("tissue", "flux", "nfac", "conc"),
        writes=("tissue", "flux", "nfac", "conc"),
        register=False,
        source="fixture",
    )
    sneaky = process(
        fill, reads=("tissue",), writes=("tissue", "flux", "nfac"), register=False, source="fixture"
    )
    s = _Holder(
        tissue=CropTissueN.zeros(1),
        flux=SomNFlux.zeros(4),
        nfac=CropNFactor.initial(1),
        conc=SoilNConc.zeros(4),
        k=jnp.zeros(()),
    )
    monkeypatch.setenv(CHECK_ENV, "1")
    out = ok(s, None, None)
    check_tree_dims(out)
    assert float(out.tissue.tanc[0]) == pytest.approx(0.04)
    with pytest.raises(Exception, match="conc"):
        sneaky(s, None, None)


def _spec_from(pid: str, path: str, cls: type) -> PortSpec:
    meta = {f.name: f.metadata for f in dataclasses.fields(cls)}
    fields = tuple((n, FieldSpec(m["unit"], m["dims"], m.get("grid"))) for n, m in meta.items())
    return PortSpec(
        id=pid,
        path=path,
        record=cls,
        fields=fields,
        producers=("x.y",),
        consumers=("x.z",),
        time="same_day",
        default="zeros",
        stage="post_m3",
        off="unbound",
    )


@pytest.mark.parametrize("pid", list(NEW))
def test_records_match_a_port_spec_of_their_own_fields(pid: str) -> None:
    assert record_problems(_spec_from(pid, PATHS[pid], NEW[pid])) == []


# ------------------------------------------------------------------------------------ no clash
def _iface_modules() -> list[types.ModuleType]:
    mods: list[types.ModuleType] = [agrijax.iface]
    for info in pkgutil.walk_packages(agrijax.iface.__path__, prefix="agrijax.iface."):
        mods.append(importlib.import_module(info.name))
    return mods


def test_no_class_name_clash() -> None:
    names = {cls.__name__ for cls in (*NEW.values(), *INPUTS)}
    for mod in _iface_modules():
        if mod is nmod:
            continue
        for name in names:
            obj = getattr(mod, name, None)
            assert obj is None or getattr(obj, "__module__", "") == nmod.__name__, (mod.__name__, name)
            # a module that defines a class of that name in its own source is a clash too
            src = getattr(mod, "__file__", None)
            if src:
                text = open(src, encoding="utf-8").read()
                assert not re.search(rf"^class {name}\b", text, re.M), (mod.__name__, name)


def test_no_path_clash() -> None:
    taken = {s.path for s in PORTS.values()} | {s.path for s in DSSAT_PORTS.values()}
    for pid, path in PATHS.items():
        assert path not in taken, (pid, path)
        assert not any(t.startswith(path.split("{")[0].rstrip(".") + ".") for t in taken), (pid, path)
    ids = set(PORTS) | set(DSSAT_PORTS)
    assert not set(NEW) & ids


def test_reused_records_are_the_contract_classes() -> None:
    for pid, cls in REUSED_RECORDS.items():
        assert PORTS[pid].record is cls, pid
    assert set(REUSED_RECORDS) == {"P18", "P19", "P20", "P21", "P22"}
    # imported, never redefined here
    for cls in REUSED_RECORDS.values():
        assert cls.__module__ in ("agrijax.iface.crop", "agrijax.iface.soil")


# ----------------------------------------------------------------------- risk 16: grid override
def _override(pid: str, grid: str | None, dim: str) -> PortSpec:
    base = PORTS[pid]
    lead = ("n_crop",) if pid == "P22" else ()
    return dataclasses.replace(
        base,
        fields=tuple((n, FieldSpec(fs.unit, (*lead, dim), grid)) for n, fs in base.fields),
        producers=("solutes.integr",) if pid == "P19" else ("crops.{slot}.publish_n_uptake",),
        consumers=("crops.{slot}.n_remap_in",) if pid == "P19" else ("solutes.rate",),
    )


@pytest.mark.parametrize("pid", ["P19", "P22"])
def test_risk16_record_grid_wins_over_an_explicit_override(pid: str) -> None:
    """Re-declaring P19/P22 on ``dssat_layers`` is rejected: the record's field metadata
    (``grid="rzwqm2_nodes"``, dims ``n_node``, iface/soil.py) wins in :func:`record_problems`, which
    ``dssat_day_problems`` applies to every port of a day's table."""
    meta = {f.name: f.metadata for f in dataclasses.fields(REUSED_RECORDS[pid])}
    assert {m["grid"] for m in meta.values()} == {"rzwqm2_nodes"}
    probs = record_problems(_override(pid, "dssat_layers", "n_layer"))
    assert any("grid" in p for p in probs) and any("dims" in p for p in probs), probs
    probs = record_problems(_override(pid, "dssat_layers", "n_node"))
    assert probs and all("grid" in p for p in probs), probs


@pytest.mark.parametrize("pid", ["P19", "P22"])
def test_risk16_grid_left_to_the_binding_passes(pid: str) -> None:
    """The binding that works: the record's dims (``n_node``) with the grid left to the day
    (``grid=None``), as ``DSSAT_PORTS["P4"]`` binds :class:`SinkInputs` on the DSSAT layers."""
    assert DSSAT_PORTS["P4"].field_map["uptake"].grid is None
    assert record_problems(_override(pid, None, "n_node")) == []
