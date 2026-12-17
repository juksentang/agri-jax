"""The records of the soil-dynamics slot (:class:`SoilProperties`, PS1; :class:`SomMass`, PS2) against
the contract data of :mod:`agrijax.iface.soil_prop`, data-free.

* the classes have exactly the fields, units and dims of :data:`SOIL_PROP_FIELD_ROWS`, in order, on
  the grid ``dssat_layers`` for the layer fields;
* :data:`SOIL_PROP_PORT_ROWS` and the module docstring's port table agree, and carry these classes;
* the classes are defined in ``iface/soil_prop.py`` (the field names of an ``iface`` record feed lint
  rule AJ011) and ``processes/soil_dyn`` re-exports the same objects; the module imports no process
  module;
* PS1 is a port of the DSSAT day (``DSSAT_PORTS``) at ``iface.soil_prop`` with the record of the row
  table, PS2 is in no day table yet, and neither path is taken by another port; the records validate
  (dims, a port spec of their own fields, the ``AGRI_JAX_CHECK=1`` write check).
"""

from __future__ import annotations

import ast
import dataclasses
import re
from pathlib import Path

import jax.numpy as jnp
import pytest

import agrijax.iface.soil_prop as spmod
from agrijax.core.dims import check_tree_dims
from agrijax.core.process import CHECK_ENV, process
from agrijax.core.state import State, field
from agrijax.core.units import parse_unit
from agrijax.iface.contract import DSSAT_PORTS, MAX_PORT_FIELDS, PORTS, FieldSpec, PortSpec, record_problems
from agrijax.iface.soil_prop import SOIL_PROP_FIELD_ROWS, SOIL_PROP_PORT_ROWS
from agrijax.processes import soil_dyn
from agrijax.processes.soil_dyn import SoilProperties, SomMass

RECORDS: dict[str, type] = {"SoilProperties": SoilProperties, "SomMass": SomMass}
PATHS = {"PS1": "iface.soil_prop", "PS2": "iface.som_mass"}
FORTRAN = {
    "dlayr": "DLAYR",
    "ds": "DS",
    "ll": "LL",
    "dul": "DUL",
    "sat": "SAT",
    "swcn": "SWCN",
    "bd": "BD",
    "kg2ppm": "KG2PPM",
    "oc": "OC",
    "poros": "POROS",
    "cn": "CN",
    "swcon": "SWCON",
    "somlit": "SomLit",
}
EXPECTED_ROWS = {
    "PS1": (
        "SoilProperties",
        "soil_dyn.integr (replay: soil_dyn.replay)",
        {
            "soil_water": "RATE entries: lag 1; INTEGR entries: same day",
            "spam": "lag 1",
            "water_supply.{slot}": "lag 1",
            "soil_heat": "lag 1",
            "soil_om": "lag 1",
            "solutes": "RATE entries: lag 1; INTEGR entries: same day",
            "crops.{slot}": "RATE entries: lag 1; INTEGR entries: same day",
        },
    ),
    "PS2": ("SomMass", "soil_om.integr (season start: soil_om.init)", {"soil_dyn.som_rate": "lag 1"}),
}


# ------------------------------------------------------------------------------------- fields
@pytest.mark.parametrize("name", list(RECORDS))
def test_fields_match_the_rows(name: str) -> None:
    cls = RECORDS[name]
    rows = [r for r in SOIL_PROP_FIELD_ROWS if r.record == name]
    fs = {f.name: f.metadata for f in dataclasses.fields(cls)}
    assert list(fs) == [r.field for r in rows], "field names and order"
    for r in rows:
        m = fs[r.field]
        assert (m["unit"], m["dims"]) == (r.unit, r.dims), r.field
        assert m.get("grid") == ("dssat_layers" if r.dims == ("n_layer",) else None), r.field
        assert m["fortran_name"] == FORTRAN[r.field], r.field
        assert m["description"].strip(), r.field
        assert not m.get("port", False), r.field
        parse_unit(r.unit)
    assert len(fs) <= MAX_PORT_FIELDS, name


def test_field_rows_name_only_the_two_records() -> None:
    assert {r.record for r in SOIL_PROP_FIELD_ROWS} == set(RECORDS)
    assert len({(r.record, r.field) for r in SOIL_PROP_FIELD_ROWS}) == len(SOIL_PROP_FIELD_ROWS)


# --------------------------------------------------------------------------------- port table
def _doc_rows() -> dict[str, dict[str, object]]:
    """``{id: {"record", "path", "from", "to"}}`` of the module docstring's port table."""
    out: dict[str, dict[str, object]] = {}
    cur: dict[str, object] | None = None
    for line in (spmod.__doc__ or "").splitlines():
        m = re.match(r"^    (PS\d)  (\S+)  (\S+)$", line)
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
    rows = {r.id: r for r in SOIL_PROP_PORT_ROWS}
    assert list(rows) == ["PS1", "PS2"]
    for pid, (record, producer, consumers) in EXPECTED_ROWS.items():
        r = rows[pid]
        assert r.path == PATHS[pid] and r.record.__name__ == record and r.producer == producer, pid
        assert dict(r.consumers) == consumers, pid
        assert RECORDS[record] is r.record


def test_docstring_table_matches_the_rows() -> None:
    doc = _doc_rows()
    assert list(doc) == [r.id for r in SOIL_PROP_PORT_ROWS]
    for r in SOIL_PROP_PORT_ROWS:
        d = doc[r.id]
        assert (d["record"], d["path"], d["from"]) == (r.record.__name__, r.path, r.producer), r.id
        assert d["to"] == [f"{entry} ({phase})" for entry, phase in r.consumers], r.id


def test_docstring_names_every_field() -> None:
    doc = spmod.__doc__ or ""
    for r in SOIL_PROP_FIELD_ROWS:
        assert f"``{FORTRAN[r.field]}``" in doc, r.field


# ------------------------------------------------------------------ the records live in iface
def test_iface_module_defines_the_record_classes() -> None:
    """The two ``State`` classes are defined in ``iface/soil_prop.py`` (lint AJ011 reads the field
    names of every such class in ``agrijax/iface``) and the slot re-exports the same objects; no
    import of a process package (lint AJ008)."""
    src = Path(spmod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    classes = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            classes[node.name] = {ast.unparse(b) for b in node.bases}
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("agrijax.processes"), node.module
    assert {k for k, b in classes.items() if "State" in b} == set(RECORDS)
    for name, cls in RECORDS.items():
        assert getattr(spmod, name) is cls and cls.__module__ == spmod.__name__, name
        assert getattr(soil_dyn, name) is cls, name
    assert {
        v for v in vars(spmod).values() if isinstance(v, type) and issubclass(v, State) and v is not State
    } == set(RECORDS.values())


def test_ps1_is_a_dssat_day_port_and_no_path_or_id_clashes() -> None:
    spec = DSSAT_PORTS["PS1"]
    assert spec.path == PATHS["PS1"] and spec.record is SoilProperties
    assert record_problems(spec) == []
    assert "PS2" not in DSSAT_PORTS and "PS2" not in PORTS
    others = [s for pid, s in {**PORTS, **DSSAT_PORTS}.items() if pid != "PS1"]
    taken = {s.path for s in others}
    for pid, path in PATHS.items():
        assert path not in taken, (pid, path)
        assert not any(t.startswith(path + ".") for t in taken), (pid, path)
    assert not set(PATHS) & set(PORTS)


# ---------------------------------------------------------------------------------- validation
def _record(n: int) -> SoilProperties:
    z = jnp.zeros((n,))
    s = jnp.zeros(())
    return SoilProperties(
        dlayr=z, ds=z, ll=z, dul=z, sat=z, swcn=z, bd=z, kg2ppm=z, oc=z, poros=z, cn=s, swcon=s
    )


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


@pytest.mark.parametrize("pid", list(PATHS))
def test_records_match_a_port_spec_of_their_own_fields(pid: str) -> None:
    cls = SoilProperties if pid == "PS1" else SomMass
    assert record_problems(_spec_from(pid, PATHS[pid], cls)) == []


def test_records_have_the_declared_dims() -> None:
    sizes = check_tree_dims({"p": _record(20), "m": SomMass.zeros(20)})
    assert sizes == {"n_layer": 20}
    m = SomMass.zeros(7, jnp.float32)
    assert m.somlit.shape == (7,) and m.somlit.dtype == jnp.float32 and not jnp.any(m.somlit)


class _Holder(State):
    soil: SoilProperties
    som: SomMass
    k: jnp.ndarray = field(unit="-", dims=())


def test_records_validate_under_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """A process that writes the record passes the ``AGRI_JAX_CHECK=1`` write check; one that writes a
    record it does not declare fails it."""

    def fill(state: _Holder, params, forcing) -> _Holder:
        return state.replace(
            soil=state.soil.replace(bd=state.soil.bd + 1.3),
            som=state.som.replace(somlit=state.som.somlit + 1.0),
        )

    ok = process(fill, reads=("soil", "som"), writes=("soil", "som"), register=False, source="fixture")
    sneaky = process(fill, reads=("soil",), writes=("soil",), register=False, source="fixture")
    s = _Holder(soil=_record(4), som=SomMass.zeros(4), k=jnp.zeros(()))
    monkeypatch.setenv(CHECK_ENV, "1")
    out = ok(s, None, None)
    check_tree_dims(out)
    assert float(out.soil.bd[0]) == pytest.approx(1.3)
    with pytest.raises(Exception, match="som"):
        sneaky(s, None, None)
