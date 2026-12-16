"""The read/write phases of the plant nitrogen blocks of ``MZ_GROSUB`` (lines 991-1802) against the
entries of the nitrogen day.

Running the whole growth entry between the P10 producer and ``n_tissue`` is valid only if every
variable an N block reads is supplied by a port value at the same phase as in DSSAT (pre- or
post-update). :data:`PHASES` lists, for every variable read by the emergence nitrogen (:991-996),
``TCNP``/``TMNC`` (:1028-1034), ``MZ_NFACTO`` (:1039-1047), the grain nitrogen block (:1527-1583),
the pest damage (:1712-1741), ``MZ_NUPTAK`` (:1766-1771 and its own reads) and the ``STOVN`` floor
(:1792): its last writer before the read in DSSAT and the value of the nitrogen day that supplies it.

Data-free checks: every supplying value is a declared read of its entry (so ``AGRI_JAX_CHECK`` and
the day's dataflow see it), the entries after growth never read the post-growth weights that DSSAT
reads before their update (``RTWT``, ``STOVWT``, the leaf and stem weights), and the entries run in
the order the last writers require. With the reference index of the pristine source
(``$AGRI_JAX_DATA/n/port_index/soil_n.json``, schema below) every variable the index lists as read
in the nitrogen blocks of ``MZ_GROSUB`` and in ``MZ_NUPTAK`` must have a row (a read without a
matching port value fails), and the blocks' indexed lines are the ones cited here.

Index schema (``port_index/soil_n.json``, the parts read): ``{"line_sets":
{"Plant/CERES-Maize/MZ_GROSUB.for": {"<block>": {"lines": [first, last], "reads": ["VAR", ...]}}},
"subroutines": [{"name": "MZ_NUPTAK", "read_vars": ["VAR", ...], ...}, ...]}``, names upper case.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agrijax.processes.crop.ceres_maize.growth import ceres_growth_nstress_replay
from agrijax.processes.crop.ceres_maize.n_model import N_CROP_ENTRIES
from agrijax.processes.crop.ceres_maize.n_tissue import ceres_n_conc, ceres_n_floor, ceres_n_tissue
from agrijax.processes.crop.ceres_maize.n_uptake import ceres_n_uptake
from agrijax.processes.n_supply.ceres_maize_nfacto import ceres_maize_nfacto

ENTRIES = {
    "n_conc": ceres_n_conc,
    "nfacto": ceres_maize_nfacto,
    "growth": ceres_growth_nstress_replay,
    "n_tissue": ceres_n_tissue,
    "n_uptake": ceres_n_uptake,
    "n_floor": ceres_n_floor,
}
#: the name of each entry in the module's order
ENTRY_NAMES = {
    "n_conc": "crops.{slot}.n_conc",
    "nfacto": "n_supply.{slot}.ceres_maize_nfacto",
    "growth": "crops.{slot}.growth",
    "n_tissue": "crops.{slot}.n_tissue",
    "n_uptake": "crops.{slot}.n_uptake",
    "n_floor": "crops.{slot}.n_floor",
}

#: (block, VARIABLE, last writer in DSSAT before the read, entry, read path supplying it).
#: ``param``/``coefficient``/``forcing`` paths are not state reads.
PHASES: tuple[tuple[str, str, str, str, str], ...] = (
    # emergence nitrogen :991-996 (MZ_GROSUB.for:978-996): the emergence weights of :980-983
    ("991-996", "RTWT", ":981 RTWT = RTWTE (emergence)", "n_conc", "growth"),
    ("991-996", "STOVWT", ":983 STOVWT = LFWT + STMWT (emergence)", "n_conc", "growth"),
    ("991-996", "TANCE", "species file", "n_conc", "coefficient"),
    ("991-996", "RANCE", "species file", "n_conc", "coefficient"),
    # TCNP / TMNC :1028-1034
    ("1028-1034", "XSTAGE", "MZ_PHENOL of today (MZ_CERES.for:638)", "n_conc", "phen.xstage"),
    ("1028-1034", "TMNC", ":1033 of the last day with XSTAGE < 4 (carried)", "n_conc", "n"),
    ("1028-1034", "CTCNP1", "species file", "n_conc", "coefficient"),
    ("1028-1034", "CTCNP2", "species file", "n_conc", "coefficient"),
    # MZ_NFACTO :1039-1047
    ("1039-1047", "TANC", "MZ_NUPTAK.for:286 of yesterday (or :993 today)", "nfacto", "tissue_n_in"),
    ("1039-1047", "TCNP", ":1029 today", "nfacto", "tissue_n_in"),
    ("1039-1047", "TMNC", ":1033 today or carried", "nfacto", "tissue_n_in"),
    ("1039-1047", "ISTAGE", "MZ_PHENOL of today; :1014 return", "nfacto", "tissue_n_in"),
    # grain nitrogen block :1527-1583
    ("1527-1583", "TURFAC", ":1066 today (stress block)", "n_tissue", "stress.turfac"),
    ("1527-1583", "TEMPM", ":1022 today (TMAX, TMIN)", "n_tissue", "forcing"),
    ("1527-1583", "NFAC", "MZ_NFACTO :1040 today", "n_tissue", "nfac_in"),
    ("1527-1583", "GROGRN", "stage-5 grain growth today (:1440-1524)", "n_tissue", "growth.grogrn"),
    ("1527-1583", "RCNP", "species file", "n_tissue", "coefficient"),
    ("1527-1583", "RANC", "MZ_NUPTAK.for:289 of yesterday", "n_tissue", "n"),
    ("1527-1583", "STOVN", ":1792 of yesterday", "n_tissue", "n"),
    ("1527-1583", "STOVWT", ":1802 of yesterday (pre-growth)", "n_tissue", "tissue_n_out"),
    ("1527-1583", "VMNC", ":927 on STGDOY(4)", "n_tissue", "tissue_n_out"),
    ("1527-1583", "RTWT", ":1787 of yesterday (pre-growth)", "n_tissue", "tissue_n_out"),
    ("1527-1583", "ROOTN", "MZ_NUPTAK.for:287 of yesterday", "n_tissue", "n"),
    ("1527-1583", "XNF", ":1551 today (n_supply)", "n_tissue", "nfac_in"),
    ("1527-1583", "TNLAB", ":1552 today (n_supply)", "n_tissue", "nfac_in"),
    ("1527-1583", "RNLAB", ":1553 today (n_supply)", "n_tissue", "nfac_in"),
    ("1527-1583", "NPOOL", ":1554 today (n_supply, P10)", "n_tissue", "n_in"),
    ("1527-1583", "PLTPOP", "unchanged by growth", "n_tissue", "growth.pltpop"),
    # pest damage :1712-1741 (no pest file: WLIDOT = WSIDOT = WRIDOT = SWIDOT = 0)
    ("1712-1741", "WLIDOT", "pest module (0 without a pest file)", "n_tissue", "none"),
    # MZ_NUPTAK :1766-1771 and its reads
    ("1766-1771", "PCARB", ":1129 today (pre-growth LAI)", "n_uptake", "n"),
    ("1766-1771", "GRORT", "today's stage block", "n_uptake", "growth.grort"),
    ("1766-1771", "CARBO", ":1762 floor today", "n_uptake", "growth.carbo"),
    ("1766-1771", "RANC", ":1574 today or yesterday's MZ_NUPTAK", "n_uptake", "n"),
    ("1766-1771", "ROOTN", ":1573 today or yesterday's", "n_uptake", "n"),
    ("1766-1771", "STOVN", ":1571/:1576 today or yesterday's", "n_uptake", "n"),
    ("1766-1771", "TANC", "MZ_NUPTAK.for:102 sets it from STOVN / STOVWT", "n_uptake", "n"),
    ("1766-1771", "RTWT", ":1787 of yesterday (pre-growth)", "n_uptake", "tissue_n_out"),
    ("1766-1771", "STOVWT", ":1802 of yesterday (pre-growth)", "n_uptake", "tissue_n_out"),
    ("1766-1771", "TCNP", ":1029 today", "n_uptake", "tissue_n_out"),
    (
        "1766-1771",
        "RLV",
        "MZ_ROOTGR of yesterday (MZ_CERES.for:740 after MZ_GROSUB)",
        "n_uptake",
        "roots.rlv",
    ),
    ("1766-1771", "NO3", "soil INTEGR today (SOILNI.for:926, from P20)", "n_uptake", "soil_n_in"),
    ("1766-1771", "NH4", "soil INTEGR today (SOILNI.for:927, from P20)", "n_uptake", "soil_n_in"),
    ("1766-1771", "KG2PPM", "soil INTEGR today", "n_uptake", "soil_n_conc_in.kg2ppm"),
    ("1766-1771", "SW", "SPAM today (the crop's water port)", "n_uptake", "water_in.sw"),
    ("1766-1771", "XSTAGE", "MZ_PHENOL of today", "n_uptake", "phen.xstage"),
    ("1766-1771", "PLTPOP", "unchanged by growth", "n_uptake", "growth.pltpop"),
    ("1766-1771", "PTF", ":1804 of the last growing day", "n_uptake", "n"),
    ("1766-1771", "LL", "soil parameters", "n_uptake", "param"),
    ("1766-1771", "SAT", "soil parameters", "n_uptake", "param"),
    ("1766-1771", "DLAYR", "soil parameters", "n_uptake", "param"),
    ("1766-1771", "SHF", "soil parameters", "n_uptake", "param"),
    ("1766-1771", "RCNP", "species file", "n_uptake", "coefficient"),
    ("1766-1771", "PDWI", ":1767 today", "n_uptake", "computed"),
    ("1766-1771", "PGRORT", ":1768 today", "n_uptake", "computed"),
    (
        "1766-1771",
        "PLIGRT",
        "species file (lignin of senesced roots: SoilOrg does not read ResLig)",
        "n_uptake",
        "none",
    ),
    # STOVN floor :1792
    ("1792", "STOVN", "MZ_NUPTAK.for:285 today", "n_floor", "n"),
    ("1792", "ISTAGE", "MZ_GROSUB reaches :1787 (stages 1-5)", "n_floor", "tissue_n_out"),
)
_NOT_STATE = frozenset({"coefficient", "forcing", "param", "computed", "none"})
#: weights DSSAT reads before their update at :1787 / :1802; the post-growth entries must not read them
_POST_GROWTH_WEIGHTS = ("growth.rtwt", "growth.leaf", "growth.stmwt", "growth")


def _reads(entry: str) -> tuple[str, ...]:
    return tuple(ENTRIES[entry].reads)


@pytest.mark.parametrize("row", PHASES, ids=[f"{r[0]}-{r[1]}-{r[3]}" for r in PHASES])
def test_every_supplying_value_is_a_declared_read(row) -> None:
    _block, _var, _writer, entry, path = row
    if path in _NOT_STATE:
        return
    reads = _reads(entry)
    assert any(path == r or path.startswith(r + ".") or r.startswith(path + ".") for r in reads), (
        entry,
        path,
        reads,
    )


def test_post_growth_entries_read_no_post_growth_weights() -> None:
    for entry in ("n_tissue", "n_uptake", "n_floor"):
        for r in _reads(entry):
            assert r not in _POST_GROWTH_WEIGHTS, (entry, r)


def test_entries_run_after_their_last_writers() -> None:
    order = [e.name for e in N_CROP_ENTRIES]
    pos = {k: order.index(v) for k, v in ENTRY_NAMES.items()}
    # n_conc before the producer before growth before the post-growth blocks; roots after the uptake
    assert pos["n_conc"] < pos["nfacto"] < pos["growth"] < pos["n_tissue"] < pos["n_uptake"] < pos["n_floor"]
    assert order.index("crops.{slot}.roots") > pos["n_uptake"]


DATA = Path(os.environ.get("AGRI_JAX_DATA", "~/agri_jax_data")).expanduser()
INDEX = DATA / "n" / "port_index" / "soil_n.json"
#: the nitrogen blocks of ``MZ_GROSUB`` in the index (``line_sets``) and their lines in the pristine
#: tree (MZ_GROSUB.for:991-996, :1029-1034, :1039-1048, :1527-1583, :1712-1741, :1771, :1792)
GROSUB_N_BLOCKS = {
    "emergence_n_init": [991, 996],
    "tcnp_tmnc": [1029, 1034],
    "nfacto_call": [1039, 1048],
    "grain_n": [1527, 1583],
    "pest_damage": [1712, 1741],
    "nuptak_call": [1771, 1771],
    "n_end": [1792, 1792],
}
#: names an indexed read may have without a row: locals set earlier in the same block (SFAC ... NPOOL
#: of :1532-1554, the pest-damage locals), switches, the layer count, the routine's outputs and the
#: non-nitrogen crop variables of the (zero) pest damage
LOCAL_OR_SWITCH = frozenset(
    {
        "ISWNIT", "NLAYR", "L", "DYNAMIC", "SFAC", "TFAC", "GNP", "NSINK", "NSDR", "RNOUT", "VANC",
        "NPOOL1", "NPOOL2", "RMNC", "ICSDUR", "GPP", "NDEF3", "AGEFAC", "NSTRES", "GRAINN",
        "LAIDOT", "WSIDOT", "WRIDOT", "SWIDOT", "PPLTD", "LFWT", "STMWT", "PLA", "SENLA", "LAI",
        "GRNWT", "EARWT", "EARS", "TRNU", "UNO3", "UNH4", "SENESCE", "RNO3U", "RNH4U", "SNO3", "SNH4",
        "TRLV", "DNG", "TNDEM", "RNDEM", "NDEM", "ANDEM", "L1", "SMDFR", "RFAC", "FNH4", "FNO3", "NUF",
        "XMIN", "XNDEM", "FACTOR", "RNLOSS", "TRNLOS", "DSTOVN", "DROOTN",
    }
)  # fmt: skip


@pytest.mark.allow_skip(reason="needs the reference Fortran index of the plant nitrogen routines")
@pytest.mark.skipif(not INDEX.is_file(), reason=f"reference index {INDEX} not present")
def test_every_indexed_read_has_a_port_value() -> None:
    index = json.loads(INDEX.read_text())
    have = {r[1] for r in PHASES}
    blocks = index["line_sets"]["Plant/CERES-Maize/MZ_GROSUB.for"]
    reads: list[tuple[str, str]] = []
    for name, lines in GROSUB_N_BLOCKS.items():
        assert list(blocks[name]["lines"]) == lines, (name, blocks[name]["lines"])
        reads += [(f"MZ_GROSUB {name}", v) for v in blocks[name]["reads"]]
    (nuptak,) = [r for r in index["subroutines"] if r["name"] == "MZ_NUPTAK"]
    reads += [("MZ_NUPTAK", v) for v in nuptak["read_vars"]]
    missing = [f"{where} {var}" for where, var in reads if var.upper() not in have | LOCAL_OR_SWITCH]
    assert missing == [], missing
