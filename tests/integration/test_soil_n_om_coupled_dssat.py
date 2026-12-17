"""The soil nitrogen with its organic matter computed: ``soil_om`` and ``solutes`` coupled over whole
seasons of the nitrogen-on set against DSSAT-CSM v4.8.6.0.

On all 43 treatments of the nitrogen-on set both slots run the season together
(:func:`soil_om_harness.run_coupled`, the reference's order of S/SOIL.for: ``SoilOrg`` RATE on
yesterday's concentrations of ``solutes``, ``SoilNi`` RATE on today's ``MNR``/``IMM`` and yesterday's
``SSOMC``/``LITC`` of ``soil_om``, the two INTEGR calls), the other drivers from the replay tables
(the inorganic-nitrogen harness ``solutes_season_harness`` for ``solutes``, imported read-only, and
:func:`soil_om_harness.om_season` for ``soil_om``). The criteria are those of the isolated runs:

* ``SoilNi.OUT`` as in ``test_solutes_season_dssat.py`` (daily ``NIAD``, ``NITD``, ``NHTD`` and the
  layer concentrations within 1 % or one print unit, the season totals at the last compared day
  within one print unit);
* ``SoilOrg.OUT`` as in ``test_soil_om_season_dssat.py`` (every printed column within 1 % or one
  print unit).

Whole seasons on every treatment, the ``UNINCO`` days of a surface application (BRPI0202, UFGA8201)
included: the oxidation layer of ``solutes`` (``OXLAYER``) is computed on them.

Skips (``allow_skip``) without the reference data or the engine mirror ``AGRI_JAX_DSSAT`` (cluster).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from soil_om_harness import om_season, run_coupled
from solutes_season_harness import N_ON_SET, N_SETS, REF_TRT
from test_soil_om_season_dssat import _at, _columns, _read_out
from test_soil_om_season_dssat import _within as _within_om
from test_solutes_season_dssat import TOTALS, _season, _total, _within

from agrijax.port.data_layout import public_keys

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT nitrogen reference data (cluster)")


@pytest.fixture(scope="module")
def eng() -> Path:
    e = os.environ.get("AGRI_JAX_DSSAT")
    if not e or not (Path(e) / "example_data" / "Maize").is_dir():
        pytest.skip("AGRI_JAX_DSSAT (the DSSAT-CSM v4.8.6.0 mirror) not set")
    return Path(e)


def test_coupled_seasons(data_dir: Path, eng: Path) -> None:
    p = data_dir / N_SETS / "sets.json"
    if not p.is_file():
        pytest.skip(f"no {p}")
    keys = list(public_keys(data_dir, json.loads(p.read_text()))[N_ON_SET])
    assert len(keys) == 43
    bad: list[str] = []
    n_ni = n_om = n_uninco = 0
    for key in keys:
        pr, ni = _season(data_dir, key)
        om = om_season(data_dir, eng, key)
        assert om is not None, key
        assert np.array_equal(om.dates, ni.dates), key
        om0, so, sn = run_coupled(om, ni)
        stop = om.dates.size
        n_uninco += int(np.sum(np.asarray(ni.forcing.additions.uninco)))
        # SoilNi.OUT
        row = {int(d): i for i, d in enumerate(pr.dates)}
        nl_print = sum(1 for c in pr.values if c.startswith("NI") and c[2:].rstrip("D").isdigit())
        last = None
        for i in range(stop):
            d = int(ni.dates[i])
            if d not in row:
                continue
            r = row[d]
            last = (i, r)
            n_ni += 1
            sno3, snh4 = np.asarray(sn.sno3[i], np.float64), np.asarray(sn.snh4[i], np.float64)
            got = {"NIAD": sno3.sum() + snh4.sum(), "NITD": sno3.sum(), "NHTD": snh4.sum()}
            no3 = np.asarray(sn.soil_n_conc.no3_ppm[i], np.float64)
            nh4 = np.asarray(sn.soil_n_conc.nh4_ppm[i], np.float64)
            for L in range(nl_print):
                tag = f"{L + 1}D" if L < 9 else f"{L + 1}"
                got[f"NI{tag}"] = no3[L]
                got[f"NH{tag}"] = nh4[L]
            for col, g in got.items():
                if col in pr.values and not _within(np.array(g), pr.values[col][r], pr.decimals[col][r]):
                    bad.append(f"{key} {d} SoilNi {col}: {g:.4f} vs {pr.values[col][r]}")
        if last is not None:
            i, r = last
            for col, (field, fac) in TOTALS.items():
                g = _total(sn, field, i) * fac
                unit = 10.0 ** (-pr.decimals[col][r])
                if abs(g - pr.values[col][r]) > unit + 1e-9:
                    bad.append(f"{key} season {col}: {g:.3f} vs {pr.values[col][r]}")
        # SoilOrg.OUT
        dates, vals, unit = _read_out(data_dir / REF_TRT / key / "SoilOrg.OUT")
        pos = {int(d): i for i, d in enumerate(om.dates)}
        cw = np.asarray(om.forcing.additions.cum_res_wt)
        cn = np.asarray(om.forcing.additions.cum_res_n)
        for r, d in enumerate(dates):
            if vals["DAS"][r] == 0:
                s, cwt, cnt, dsd = om0, 0.0, 0.0, np.asarray(om.ds0)
            else:
                i = pos.get(int(d))
                if i is None or i >= stop:
                    continue
                s, cwt, cnt, dsd = _at(so, i), float(cw[i]), float(cn[i]), om.ref["DS"][i]
            n_om += 1
            for col, v in _columns(s, cwt, cnt, dsd, om.nlayr).items():
                if col in vals and not _within_om(v, float(vals[col][r]), float(unit[col][r])):
                    bad.append(f"{key} {int(d)} SoilOrg {col}: {v:.4f} vs {float(vals[col][r])}")
    print(
        f"coupled seasons: {len(keys)} treatments, SoilNi.OUT {n_ni} days, SoilOrg.OUT {n_om} rows, "
        f"{n_uninco} UNINCO days"
    )
    assert n_uninco > 0, "no UNINCO day in the set: the oxidation layer is not exercised"
    assert not bad, f"{len(bad)} differences:\n" + "\n".join(bad[:60])
