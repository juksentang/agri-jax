"""``run_dscsm`` stages the engine's pest coefficient files (``Pest/*.PST``) into the run directory.

DSSAT-CSM looks the pest file ``<CROP><MODEL(3:8)>.PST`` up in the working directory first
(``InputModule/ipexp.for:547-553``) and opens it when ``DISES = Y``; without it the maize examples with
``ISWDIS = Y`` (IUAF9902, IUAF9903) stop in ``IPPARM``. The engine here is a fake: a shell
script standing in for ``dscsm048`` that fails like the real one when the pest file is missing and
otherwise writes a ``Summary.OUT`` with one row per treatment. No data or reference binary needed.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agrijax.port.run_fortran import FortranRunError, dscsm_paths, run_dscsm

FILEX = """*EXP.DETAILS: IUAF9902MZ FAKE
*TREATMENTS                        -------------FACTOR LEVELS------------
@N R O C TNAME.................... CU FL SA IC MP MI MF MR MC MT ME MH SM
 1 0 0 0 FAKE ONE                   1  1  0  0  1  0  0  0  0  0  0  0  1
 2 0 0 0 FAKE TWO                   1  1  0  0  1  0  0  0  0  0  0  0  1
"""

# the fake dscsm048: argv = MODEL RUNMODE FILEX; needs ./MZCER048.PST, records the staged pest files
FAKE_ENGINE = """#!/bin/sh
[ -f MZCER048.PST ] || { echo "ERROR IPPARM 29 MZCER048.PST" > ERROR.OUT; exit 99; }
ls *.PST > pest_files.txt
{ echo "*SUMMARY : FAKE"; echo "@   RUNNO   TRNO"; echo "        1      1"; echo "        2      2"; } > Summary.OUT
exit 0
"""


def _engine(root: Path, *, with_pest: bool) -> Path:
    """An engine root in the ``build486`` layout: ``source/build486/bin/dscsm048`` and ``source/Data``."""
    data = root / "source" / "Data"
    for sub in ("Genotype", "StandardData", "Pest"):
        (data / sub).mkdir(parents=True)
    (data / "Genotype" / "MZCER048.CUL").write_text("*MAIZE CULTIVAR COEFFICIENTS\n")
    (data / "StandardData" / "SOIL.SOL").write_text("*SOILS\n")
    (data / "DSCSM048.CTR").write_text("$CONTROL\n")
    if with_pest:
        (data / "Pest" / "MZCER048.PST").write_text("*MAIZE PEST COEFFICIENTS\n")
        (data / "Pest" / "XXCER048.PST").write_text("*ANOTHER CROP'S PEST COEFFICIENTS\n")
    exe = root / "source" / "build486" / "bin" / "dscsm048"
    exe.parent.mkdir(parents=True)
    exe.write_text(FAKE_ENGINE)
    exe.chmod(0o755)
    assert dscsm_paths(root) == (exe, data)
    return root


def _experiment(root: Path) -> Path:
    exp = root / "exp"
    exp.mkdir()
    (exp / "IUAF9902.MZX").write_text(FILEX)
    return exp


@pytest.mark.skipif(os.name != "posix", reason="the fake engine is a POSIX shell script")
def test_pest_files_are_staged(tmp_path: Path) -> None:
    eng = _engine(tmp_path / "eng", with_pest=True)
    res = run_dscsm(
        _experiment(tmp_path),
        tmp_path / "out",
        model="MZCER048",
        engine=eng,
        run_root=tmp_path / "run",
        keep_files=("*.OUT", "pest_files.txt"),
    )
    staged = (res.out_dir / "pest_files.txt").read_text().split()
    assert staged == ["MZCER048.PST", "XXCER048.PST"]  # every engine pest file, flat in the run dir
    assert res.summary_path is not None and res.summary_path.is_file()


@pytest.mark.skipif(os.name != "posix", reason="the fake engine is a POSIX shell script")
def test_missing_pest_file_still_fails(tmp_path: Path) -> None:
    """The fake fails like dscsm048 without the pest file: the staging, not the fake, makes it pass."""
    eng = _engine(tmp_path / "eng", with_pest=False)
    with pytest.raises(FortranRunError, match="exited 99"):
        run_dscsm(
            _experiment(tmp_path),
            tmp_path / "out",
            model="MZCER048",
            engine=eng,
            run_root=tmp_path / "run",
        )


@pytest.mark.skipif(os.name != "posix", reason="the fake engine is a POSIX shell script")
def test_experiment_pest_file_takes_precedence(tmp_path: Path) -> None:
    """A pest file next to the experiment overrides the engine's (experiment files are staged last)."""
    eng = _engine(tmp_path / "eng", with_pest=True)
    exp = _experiment(tmp_path)
    (exp / "MZCER048.PST").write_text("*OWN PEST FILE\n")
    res = run_dscsm(
        exp,
        tmp_path / "out",
        model="MZCER048",
        engine=eng,
        run_root=tmp_path / "run",
        keep_run_dir=True,
    )
    assert res.run_dir is not None
    assert (res.run_dir / "MZCER048.PST").read_text() == "*OWN PEST FILE\n"
