"""A missing DSSAT input file never changes the physics silently: the run is refused, or the reader
raises naming the file.

* **The pest file** (``Pest/MZCER048.PST``): with ``ISWDIS = Y`` and a T file, the pest-damage check
  needs the file's pest identifiers; without it the treatment is refused (the nitrogen day and the
  nitrogen-off free run), never run as if it had no damage. Without a T file there is no damage to
  apply (``PEST`` reads it from the T file, Plant/Generic-Pest/PEST.for:174-178) and the treatment runs.
* **The residue chemistry** (``RESCH048.SDA``): a path that does not exist raises; ``None`` keeps the
  built-in defaults of ``IPSOIL`` (as DSSAT without the file).
* **The fetched data** include the pest file, so a fresh install can check the damage.

Synthetic files only (the fixtures of ``tests/fixtures/dssat``), no DSSAT program, no data directory.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agrijax.io import examples
from agrijax.io.dssat import read_filex
from agrijax.io.dssat.native_n import read_residue_table
from agrijax.sites.ceres_n_free_run import PEST_FILE, _pest_refusal
from agrijax.sites.dssat_free_run import NativeInputError, _pest_check

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "dssat"
#: planting day of the test experiment (the T file observes the pest column PLAD after it)
YRPLT = 1991060


def _experiment(tmp: Path, *, dises: str, with_t: bool = True) -> Path:
    """``NTST9101.MZX``: the nitrogen fixture experiment with ``DISES`` of every options level set to
    ``dises``, and beside it the T file that observes ``PLAD`` in treatment 1 (when ``with_t``)."""
    lines = (FIX / "n" / "NTST9001.MZX").read_text().splitlines()
    out = []
    head = None
    for ln in lines:
        if ln.startswith("@N OPTIONS"):
            head = ln
        elif head is not None and ln[3:5] == "OP":
            col = head.index("DISES") + len("DISES") - 1  # right-aligned under its header
            ln = ln[:col] + dises + ln[col + 1 :]
            head = None
        out.append(ln)
    fx = tmp / "NTST9101.MZX"
    fx.write_text("\n".join(out).replace("NTST9001", "NTST9101") + "\n")
    if with_t:
        shutil.copy(FIX / "n_day" / "NTST9101.MZT", tmp / "NTST9101.MZT")
    return fx


def _data_root(tmp: Path, *, with_pest: bool) -> Path:
    """A DSSAT ``Data`` directory holding ``Pest/MZCER048.PST`` (the fixture's pest rows) or not."""
    d = tmp / "Data"
    (d / "Pest").mkdir(parents=True)
    if with_pest:
        shutil.copy(FIX / "n_day" / "NTST9101.PST", d / PEST_FILE)
    return d


def test_the_fixture_has_the_switch(tmp_path: Path) -> None:
    from agrijax.sites.ceres_n_free_run import filex_option

    for v in ("Y", "N"):
        (tmp_path / v).mkdir()
        x = read_filex(_experiment(tmp_path / v, dises=v))
        assert filex_option(x, 1, "OPTIONS", "DISES", "N") == v


@pytest.mark.parametrize("trno", [1, 2])
def test_a_missing_pest_file_refuses_with_a_t_file(tmp_path: Path, trno: int) -> None:
    fx = _experiment(tmp_path, dises="Y")
    x = read_filex(fx)
    gone = tmp_path / "Data" / PEST_FILE
    why = _pest_refusal(fx, x, trno, YRPLT, gone)
    # refused whether or not the treatment observes a pest column: the identifiers are unknown
    assert why is not None and "missing" in why and str(gone) in why


def test_the_pest_file_decides_when_present(tmp_path: Path) -> None:
    fx = _experiment(tmp_path, dises="Y")
    x = read_filex(fx)
    pst = _data_root(tmp_path, with_pest=True) / PEST_FILE
    why = _pest_refusal(fx, x, 1, YRPLT, pst)
    assert why is not None and "PLAD" in why  # damage observed after planting
    assert _pest_refusal(fx, x, 2, YRPLT, pst) is None  # the pest column not observed


def test_no_pest_switch_or_no_t_file_needs_no_pest_file(tmp_path: Path) -> None:
    gone = tmp_path / "nowhere" / PEST_FILE
    (tmp_path / "n").mkdir()
    fx = _experiment(tmp_path / "n", dises="N")
    assert _pest_refusal(fx, read_filex(fx), 1, YRPLT, gone) is None
    (tmp_path / "y").mkdir()
    fx = _experiment(tmp_path / "y", dises="Y", with_t=False)
    assert _pest_refusal(fx, read_filex(fx), 1, YRPLT, gone) is None


def test_the_free_run_refuses_without_the_pest_file(tmp_path: Path) -> None:
    """The nitrogen-off free run (``_pest_check``) takes the same rule: refused, not run."""
    fx = _experiment(tmp_path, dises="Y")
    x = read_filex(fx)
    crop = SimpleNamespace(yrplt=np.array([YRPLT]))
    with pytest.raises(NativeInputError, match="missing"):
        _pest_check("NTST9101_t02", fx, x, 2, crop, _data_root(tmp_path, with_pest=False))
    (tmp_path / "ok").mkdir()
    _pest_check("NTST9101_t02", fx, x, 2, crop, _data_root(tmp_path / "ok", with_pest=True))  # admitted


def test_a_missing_residue_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"RESCH048\.SDA"):
        read_residue_table(tmp_path / "RESCH048.SDA")
    assert read_residue_table(None)  # the built-in defaults, as IPSOIL without a file
    assert read_residue_table(FIX / "n" / "RESCH_TEST.SDA")


def test_the_fetched_data_hold_every_file_a_maize_run_reads() -> None:
    assert {
        "Data/StandardData/CO2048.WDA",
        "Data/StandardData/FERCH048.SDA",
        "Data/StandardData/RESCH048.SDA",
        "Data/Pest/MZCER048.PST",
    } <= set(examples.DATA_FILES)
