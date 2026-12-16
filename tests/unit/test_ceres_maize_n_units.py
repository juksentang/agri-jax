"""The ``units`` check of the plant nitrogen conformance cases, run with its exemption narrowed.

The cases of :mod:`agrijax.testing.conformance._builtin.ceres_maize_n` and ``solutes_replay`` exempt
the ``units`` check (:data:`~agrijax.testing.conformance._builtin.ceres_maize_n.UNITS_EXEMPT`): the
nitrogen records PN4, PN6 and PN7 are ports of the nitrogen day's contract table, not of the
coupling contract's ``PORTS``, so the check reports them as unknown ports. That exemption would also
hide a units regression on the ports that **are** in ``PORTS`` (P1, P2, P9, P10, P18-P21) and on the
state's own fields. Here the check runs on every case and every reported problem must be one of
those three "not a port of the coupling contract" messages; each case must also report every PN4 /
PN6 / PN7 port it binds (so the exemption is still needed, and is dropped when it is not).
"""

from __future__ import annotations

import re

import pytest

from agrijax.testing.conformance import ConformanceError
from agrijax.testing.conformance._builtin import ceres_maize_n, solutes_replay
from agrijax.testing.conformance.checks import check_units

#: the global paths of the nitrogen day's own records (PN4, PN6, PN7)
N_DAY_RECORDS = ("iface.crop_tissue_n", "iface.crop_nfac", "iface.soil_n_conc")
_UNKNOWN = re.compile(r"^port (\w+) -> (\S+): not a port of the coupling contract$")
_CASES = [*ceres_maize_n.cases(), *solutes_replay.cases()]


def _own_record(target: str) -> bool:
    return any(target == r or target.startswith(r + ".") for r in N_DAY_RECORDS)


@pytest.mark.parametrize("case", _CASES, ids=[c.key for c in _CASES])
def test_units_problems_are_only_the_n_day_records(case) -> None:
    assert "units" in case.exempt_checks, case.key
    try:
        check_units(case)
    except ConformanceError as e:
        msg = str(e)
        head = f"[{case.key}] units: "
        assert msg.startswith(head), msg
        problems = msg[len(head) :].split("; ")
    else:
        problems = []
    reported: set[str] = set()
    for pr in problems:
        m = _UNKNOWN.match(pr)
        assert m is not None and _own_record(m.group(2)), f"{case.key}: units problem {pr!r}"
        reported.add(m.group(1))
    expected = {f for f, target in case.port_map.items() if _own_record(target)}
    assert expected, f"{case.key}: binds no nitrogen-day record; drop the units exemption"
    assert reported == expected, (case.key, sorted(reported), sorted(expected))
