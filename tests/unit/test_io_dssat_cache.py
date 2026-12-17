"""The per-process cache of parsed DSSAT files (:mod:`agrijax.io.dssat._cache`) and the host-side
builders (:mod:`agrijax.io.dssat._host`): an edited file is parsed again (also with the same size and
modification time), two files of the same name are two entries, every call returns its own copy, the
reader's warnings come on every call (and only on the thread that called it, without touching the
process-wide warning state), options are keyed by content, the store is bounded by bytes, the per-profile soil reader gives what the whole-file reader
gives, and arrays made under :func:`~agrijax.io.dssat._host.on_host` live on the CPU."""

from __future__ import annotations

import os
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agrijax.io.dssat import _cache, read_filex, read_sol, read_wth
from agrijax.io.dssat._host import on_host
from agrijax.io.dssat.native_soil import find_soil_profile
from agrijax.io.dssat.native_weather import DSSAT_WEATHER_INPUT, read_co2_series
from agrijax.io.dssat.sol import read_sol_profile

_SOL = """*SOILS: cache test

*TEST000001  TEST        S       100 First profile
@SITE        COUNTRY          LAT     LONG SCS FAMILY
 Somewhere   Nowhere       30.000  -80.000 Test family
@ SCOM  SALB  SLU1  SLDR  SLRO  SLNF  SLPF  SMHB  SMPX  SMKE
    BN  0.13   6.0  0.60  73.0  1.00  1.00 IB001 IB001 IB001
@  SLB  SLMH  SLLL  SDUL  SSAT  SRGF  SSKS  SBDM  SLOC
    10    A1 0.050 0.150 0.400  1.00  1.32  1.20  1.55
    30    A2 0.060 0.160 0.410  0.50  2.50  1.30  0.80
*SOILS: a second title line inside the file
*TEST000002  TEST        S       100 Second profile
@SITE        COUNTRY          LAT     LONG SCS FAMILY
 Elsewhere   Nowhere       31.000  -81.000 Test family
@ SCOM  SALB  SLU1  SLDR  SLRO  SLNF  SLPF  SMHB  SMPX  SMKE
    BN  0.14   6.0  0.60  73.0  1.00  1.00 IB001 IB001 IB001
@  SLB  SLMH  SLLL  SDUL  SSAT  SRGF  SSKS  SBDM  SLOC
    15    A1 0.070 0.170 0.420  1.00  1.32  1.20  1.55
@  SLB  SLPX  SLKE
    15   -99   0.6

*TEST000001  TEST        S       100 First id again (DSSAT reads the first)
@SITE        COUNTRY          LAT     LONG SCS FAMILY
 Again       Nowhere       32.000  -82.000 Test family
@ SCOM  SALB  SLU1  SLDR  SLRO  SLNF  SLPF  SMHB  SMPX  SMKE
    BN  0.15   6.0  0.60  73.0  1.00  1.00 IB001 IB001 IB001
@  SLB  SLMH  SLLL  SDUL  SSAT  SRGF  SSKS  SBDM  SLOC
    20    A1 0.080 0.180 0.430  1.00  1.32  1.20  1.55
"""

_WTH = """*WEATHER DATA : cache test

@ INSI      LAT     LONG  ELEV   TAV   AMP REFHT WNDHT
  TEST   30.000  -80.000    10  20.0  10.0   -99   -99
@DATE  SRAD  TMAX  TMIN  RAIN
82001  10.0  30.0  20.0   0.0
82002  11.0  31.0  21.0   1.0
"""


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGRI_JAX_IO_CACHE", raising=False)
    _cache.clear()


def _write(path: Path, text: str, mtime_ns: int | None = None) -> Path:
    path.write_text(text)
    if mtime_ns is not None:
        os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


def test_an_edited_file_is_parsed_again_even_with_the_same_size_and_mtime(tmp_path: Path) -> None:
    f = _write(tmp_path / "TE.SOL", _SOL)
    st = f.stat()
    assert read_sol_profile(f, "TEST000002", dssat_spans=True).surface["SALB"] == 0.14
    edited = _SOL.replace("    BN  0.14", "    BN  0.24")
    assert len(edited) == len(_SOL)
    _write(f, edited, st.st_mtime_ns)
    assert f.stat().st_size == st.st_size and f.stat().st_mtime_ns == st.st_mtime_ns
    assert read_sol_profile(f, "TEST000002", dssat_spans=True).surface["SALB"] == 0.24
    assert read_sol(f, dssat_spans=True)["TEST000002"].surface["SALB"] == 0.24
    w = _write(tmp_path / "TEST8201.WTH", _WTH)
    assert read_wth(w, dssat_spans=True)["srad"].tolist() == [10.0, 11.0]
    _write(w, _WTH.replace("82002  11.0", "82002  12.0"), w.stat().st_mtime_ns)
    assert read_wth(w, dssat_spans=True)["srad"].tolist() == [10.0, 12.0]


def test_a_settled_file_is_not_read_again_until_its_stat_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the settling time 0 every file counts as settled: the second call hashes nothing; an
    edit (the same size, the modification time set back) changes the change time and is read."""
    monkeypatch.setattr(_cache, "SETTLED_NS", 0)
    f = _write(tmp_path / "TE.SOL", _SOL)
    st = f.stat()
    assert read_sol_profile(f, "TEST000002", dssat_spans=True).surface["SALB"] == 0.14
    assert read_sol_profile(f, "TEST000002", dssat_spans=True).surface["SALB"] == 0.14
    assert _cache.stats()["reads"] == 1 and _cache.stats()["hits"] == 1
    time.sleep(0.05)  # past the change time's granularity
    _write(f, _SOL.replace("    BN  0.14", "    BN  0.24"), st.st_mtime_ns)
    assert f.stat().st_mtime_ns == st.st_mtime_ns and f.stat().st_size == st.st_size
    assert read_sol_profile(f, "TEST000002", dssat_spans=True).surface["SALB"] == 0.24
    assert _cache.stats()["reads"] == 2
    _cache.clear()  # an entry dropped while its digest is kept: the bytes are read and parsed
    read_sol_profile(f, "TEST000002", dssat_spans=True)
    with _cache._lock:
        _cache._store.clear()
    assert read_sol_profile(f, "TEST000002", dssat_spans=True).surface["SALB"] == 0.24


def test_a_fresh_file_is_hashed_on_every_call(tmp_path: Path) -> None:
    """Within the settling time the digest is not kept (an edit in the same time-stamp tick)."""
    f = _write(tmp_path / "TE.SOL", _SOL)
    for _ in range(3):
        read_sol_profile(f, "TEST000002", dssat_spans=True)
    assert _cache.stats()["reads"] == 3 and _cache.stats()["misses"] == 1


def test_two_files_of_the_same_name_are_two_entries(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = _write(tmp_path / "a" / "TE.SOL", _SOL)
    b = _write(tmp_path / "b" / "TE.SOL", _SOL.replace("    BN  0.14", "    BN  0.34"))
    assert find_soil_profile("TEST000002", [a.parent]).surface["SALB"] == 0.14
    assert find_soil_profile("TEST000002", [b.parent]).surface["SALB"] == 0.34
    assert find_soil_profile("TEST000002", [a.parent]).surface["SALB"] == 0.14
    assert _cache.stats()["entries"] == 2


def test_every_call_returns_its_own_copy(tmp_path: Path) -> None:
    f = _write(tmp_path / "TE.SOL", _SOL)
    p1 = read_sol_profile(f, "TEST000002", dssat_spans=True)
    p1.layers.loc[0, "SLLL"] = -1.0
    p1.surface["SALB"] = -1.0
    p1.site["LAT"] = -1.0
    p2 = read_sol_profile(f, "TEST000002", dssat_spans=True)
    assert p2 is not p1 and p2.layers is not p1.layers
    assert p2.layers.loc[0, "SLLL"] == 0.07 and p2.surface["SALB"] == 0.14 and p2.site["LAT"] == 31.0
    all1 = read_sol(f, dssat_spans=True)
    del all1["TEST000002"]
    assert "TEST000002" in read_sol(f, dssat_spans=True)
    w = _write(tmp_path / "TEST8201.WTH", _WTH)
    d1 = read_wth(w, dssat_spans=True)
    d1.loc[0, "srad"] = -1.0
    d1.attrs["site"]["LAT"] = -1.0
    d2 = read_wth(w, dssat_spans=True)
    assert d2.loc[0, "srad"] == 10.0 and d2.attrs["site"]["LAT"] == 30.0
    assert _cache.stats()["hits"] >= 3


def test_the_profile_reader_gives_what_the_whole_file_gives(tmp_path: Path) -> None:
    f = _write(tmp_path / "TE.SOL", _SOL)
    for spans in (False, True):
        whole = read_sol(f, dssat_spans=spans)
        assert list(whole) == ["TEST000001", "TEST000002"]
        for pid, prof in whole.items():
            one = read_sol_profile(f, pid, dssat_spans=spans)
            assert one is not None
            pd.testing.assert_frame_equal(one.layers, prof.layers)
            assert (one.id, one.description, one.site, one.surface) == (
                prof.id,
                prof.description,
                prof.site,
                prof.surface,
            )
            assert (one.layer_groups, one.unread) == (prof.layer_groups, prof.unread)
        assert read_sol_profile(f, "NOSUCH0001", dssat_spans=spans) is None
    # the first block of a repeated id, as DSSAT takes it (IPSOIL_Inp)
    assert read_sol_profile(f, "TEST000001").site["SITE"] == "Somewhere"
    assert read_sol(f)["TEST000001"].site["SITE"] == "Somewhere"
    with pytest.raises(KeyError, match="soil profile TEST000003 is not in"):
        find_soil_profile("TEST000003", [tmp_path])


def test_warnings_come_on_every_call(tmp_path: Path) -> None:
    text = _SOL.replace("@  SLB  SLPX  SLKE\n    15   -99   0.6", "@  SLB  SLPX  SLKE\n    25   -99   0.6")
    f = _write(tmp_path / "TE.SOL", text)
    for _ in range(2):
        with pytest.warns(UserWarning, match="pairs the tables by row"):
            read_sol_profile(f, "TEST000002", dssat_spans=True)
    assert _cache.stats()["hits"] == 1


def test_an_exception_is_not_cached(tmp_path: Path) -> None:
    f = _write(tmp_path / "TEST8201.WTH", "*WEATHER DATA : no table\n")
    for _ in range(2):
        with pytest.raises(ValueError, match="no '@DATE' table"):
            read_wth(f)
    assert _cache.stats()["entries"] == 0


def test_the_cache_switched_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGRI_JAX_IO_CACHE", "0")
    f = _write(tmp_path / "TE.SOL", _SOL)
    for _ in range(2):
        assert read_sol_profile(f, "TEST000002", dssat_spans=True).surface["SALB"] == 0.14
    assert _cache.stats() == {"entries": 0, "bytes": 0, "hits": 0, "misses": 0, "reads": 0}


def test_the_filex_reader_copies_nested_levels(tmp_path: Path) -> None:
    fx = _write(
        tmp_path / "TEST8201.MZX",
        "*EXP.DETAILS: TEST8201MZ cache test\n\n*FIELDS\n@L ID_FIELD WSTA....  FLSA  FLOB  FLDT  FLDD  FLDS"
        "  FLST SLTX  SLDP  ID_SOIL    FLNAME\n 1 TEST0001 TEST       -99     0 DR000     0     0 00000 -99"
        "    180  TEST000001 -99\n",
    )
    x1 = read_filex(fx)
    x1["FIELDS"][1]["ID_SOIL"] = "CHANGED"
    assert read_filex(fx)["FIELDS"][1]["ID_SOIL"] == "TEST000001"


def test_arrays_made_on_host_live_on_the_cpu() -> None:
    import jax
    import jax.numpy as jnp

    @on_host()
    def build() -> jax.Array:
        return jnp.sin(jnp.arange(3.0))

    a = build()
    assert {d.platform for d in a.devices()} == {"cpu"}
    np.testing.assert_allclose(np.asarray(a), np.sin(np.arange(3.0)), rtol=1e-6)


def test_threads_keep_their_own_warnings_and_the_process_warning_state(tmp_path: Path) -> None:
    """Parallel misses (as ``calibrate`` builds inputs in a thread pool): the warning filters and the
    ``showwarning`` hook are untouched, a warning of another thread is never stored with an entry,
    and a warning raised after the pool still reaches the user."""
    text = _SOL.replace("@  SLB  SLPX  SLKE\n    15   -99   0.6", "@  SLB  SLPX  SLKE\n    25   -99   0.6")
    files = []
    for k in range(8):
        (tmp_path / str(k)).mkdir()
        files.append(_write(tmp_path / str(k) / "TE.SOL", text))
    filters, show = list(warnings.filters), warnings._showwarnmsg_impl  # type: ignore[attr-defined]
    start = threading.Barrier(16)

    def parse(f: Path) -> None:
        start.wait()
        read_sol_profile(f, "TEST000002", dssat_spans=True)

    def foreign(k: int) -> None:
        start.wait()
        for _ in range(50):
            warnings.warn(f"foreign {k}", RuntimeWarning, stacklevel=1)

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with ThreadPoolExecutor(16) as pool:
            jobs = [pool.submit(parse, f) for f in files] + [pool.submit(foreign, k) for k in range(8)]
            for j in jobs:
                j.result()
        inner = list(warnings.filters)
    assert any("foreign" in str(w.message) for w in seen)
    assert warnings.filters == filters and warnings._showwarnmsg_impl is show  # type: ignore[attr-defined]
    assert inner[0][0] == "always"
    for f in files:
        with warnings.catch_warnings(record=True) as again:
            warnings.simplefilter("always")
            read_sol_profile(f, "TEST000002", dssat_spans=True)
        messages = [str(w.message) for w in again]
        assert len(messages) == 1 and "pairs the tables by row" in messages[0]
        assert again[0].filename == __file__
    assert _cache.stats()["hits"] == len(files)
    with pytest.warns(UserWarning, match="after the pool"):
        warnings.warn("after the pool", UserWarning, stacklevel=1)


def test_replayed_warnings_follow_the_filters_of_their_location(tmp_path: Path) -> None:
    """The replayed warning is raised at the caller's line as without the cache, so a filter on this
    module silences it on a hit as on a miss."""
    text = _SOL.replace("@  SLB  SLPX  SLKE\n    15   -99   0.6", "@  SLB  SLPX  SLKE\n    25   -99   0.6")
    f = _write(tmp_path / "TE.SOL", text)
    for _ in range(2):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            warnings.filterwarnings("ignore", module=__name__.replace(".", r"\."))
            read_sol_profile(f, "TEST000002", dssat_spans=True)
        assert seen == []
    assert _cache.stats()["hits"] == 1


def test_options_are_keyed_by_content(tmp_path: Path) -> None:
    """``repr`` prints 0-d NumPy arrays to 8 digits: 0.5 and 0.4999999999 must be two keys."""
    f = _write(tmp_path / "CO2048.WDA", "*CO2 test\n@CO2BAS\n 0.49999999995\n@YEAR DOY CO2\n 2000 1 370.0\n")
    hi = DSSAT_WEATHER_INPUT.replace(co2_min=np.asarray(0.5))
    lo = DSSAT_WEATHER_INPUT.replace(co2_min=np.asarray(0.4999999999))
    assert repr(hi.co2_min) == repr(lo.co2_min)
    assert read_co2_series(f, hi).base == DSSAT_WEATHER_INPUT.co2_default
    assert read_co2_series(f, lo).base == pytest.approx(0.49999999995)
    assert read_co2_series(f, hi).base == DSSAT_WEATHER_INPUT.co2_default
    assert _cache.stats()["misses"] == 2 and _cache.stats()["hits"] == 1


def test_the_store_is_bounded_by_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = _write(tmp_path / "TE.SOL", _SOL)
    read_sol_profile(f, "TEST000001", dssat_spans=True)
    one = _cache.stats()["bytes"]
    assert one > 0
    monkeypatch.setattr(_cache, "MAX_BYTES", one + 1)
    read_sol_profile(f, "TEST000002", dssat_spans=True)
    assert _cache.stats()["entries"] == 1
    assert read_sol_profile(f, "TEST000002", dssat_spans=True).surface["SALB"] == 0.14
    assert _cache.stats()["hits"] == 1


def test_a_forked_child_gets_a_fresh_lock() -> None:
    if not hasattr(os, "fork"):
        pytest.skip("no fork on this platform")
    before = _cache._lock
    _cache._after_fork_in_child()
    assert _cache._lock is not before


def test_profile_ends_and_soil_lines_follow_the_engine(tmp_path: Path) -> None:
    """IPSOIL_Inp: a profile ends at the next '*' line of any kind (a table after a ``*SOILS`` line
    is not the profile's), and a '*' line with ``SOIL`` in columns 2-5 is no title."""
    text = _SOL.replace(
        "    30    A2 0.060 0.160 0.410  0.50  2.50  1.30  0.80\n*SOILS: a second title line inside the file\n",
        "    30    A2 0.060 0.160 0.410  0.50  2.50  1.30  0.80\n*SOILS: a second title line inside the file\n"
        "@  SLB  SLPX  SLKE\n    10   -99   0.9\n",
    ).replace("*TEST000002 ", "*SOIL000002 ")
    f = _write(tmp_path / "TE.SOL", text)
    for spans in (False, True):
        whole = read_sol(f, dssat_spans=spans)
        assert "SLKE" not in whole["TEST000001"].layers.columns
        one = read_sol_profile(f, "TEST000001", dssat_spans=spans)
        assert one is not None and "SLKE" not in one.layers.columns
        assert "SOIL000002" not in whole and read_sol_profile(f, "SOIL000002", dssat_spans=spans) is None
    shipped = _write(tmp_path / "SH.SOL", _SOL.replace("*SOILS: cache test", "*Soils: Brazil"))
    assert list(read_sol(shipped)) == ["TEST000001", "TEST000002"]
