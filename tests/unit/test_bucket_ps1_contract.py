"""The tipping bucket's two conformance cases under the slot contract of ``soil_water`` with the
soil-property port PS1 added, and the forcing-leak check of its INTEGR process, no data.

The bucket's cases declare no slot contract: the kit's contracts (``SLOT_CONTRACTS``) are those of
the RZWQM2-order day and know no port PS1, which the bucket now reads (``iface.soil_prop``, a port of
the DSSAT day's contract, ``agrijax.iface.contract.DSSAT_PORTS``). Until the kit knows the DSSAT
day's ports, this file runs the kit's own slot-contract check on both cases with the contract of
``soil_water`` plus PS1 as an ``in`` port, so that the bucket's other ports (P5 at INTEGR) stay
checked: the reads and writes stay in the own subtree and the contract's ports, PS1 and P5 are
never written, and each bound port has the contract's path and record class.

The INTEGR process reads no forcing; the kit's ``forcing_fields`` cannot say "none" (an empty
tuple switches its leak check off), so the leak check is run here with no forcing field declared:
every forcing field is perturbed and the written outputs stay the same bit for bit.
"""

from __future__ import annotations

import dataclasses

import pytest

from agrijax.iface.contract import DSSAT_PORTS, PortSpec
from agrijax.testing.conformance import builtin_cases
from agrijax.testing.conformance import contracts as kit_contracts
from agrijax.testing.conformance.checks import runs as kit_runs
from agrijax.testing.conformance.checks import structure as kit_structure

RATE = "soil_water/tipping_bucket.rate@dssat-4.8.6.0:faithful"
INTEGR = "soil_water/tipping_bucket.integrate@dssat-4.8.6.0:faithful"


class _DssatPort(kit_contracts.SlotPort):
    """A slot port whose spec is a port of the DSSAT day's contract (``DSSAT_PORTS``)."""

    def __post_init__(self) -> None:
        if self.port not in DSSAT_PORTS:
            raise KeyError(f"{self.port}: not a port of the DSSAT day's contract")

    @property
    def spec(self) -> PortSpec:
        return DSSAT_PORTS[self.port]


def _contract_with_ps1(slot: str) -> kit_contracts.SlotContract:
    base = kit_contracts.slot_contract(slot)
    if slot != "soil_water":
        return base
    return dataclasses.replace(base, ports=(*base.ports, _DssatPort("PS1", "in")))


def _case(key: str):
    return next(c for c in builtin_cases() if c.key == key)


@pytest.mark.parametrize("key", [RATE, INTEGR])
def test_the_bucket_keeps_the_slot_contract_with_ps1(key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    case = _case(key)
    assert case.slot_contract is None and "PS1" in case.no_slot_contract
    assert case.port_map["soil_prop"] == DSSAT_PORTS["PS1"].global_path()
    monkeypatch.setattr(kit_structure, "slot_contract", _contract_with_ps1)
    checked = dataclasses.replace(case, slot_contract="soil_water", no_slot_contract="")
    kit_structure.check_slot_contract(checked)


def test_the_slot_contract_check_is_not_vacuous(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without PS1 in the contract the same check refuses the cases (the port is checked)."""
    case = _case(INTEGR)
    checked = dataclasses.replace(case, slot_contract="soil_water", no_slot_contract="")
    with pytest.raises(Exception, match="soil_prop"):
        kit_structure.check_slot_contract(checked)
    # and P5 bound to another path is refused with PS1 in the contract
    monkeypatch.setattr(kit_structure, "slot_contract", _contract_with_ps1)
    moved = dataclasses.replace(checked, ports={**case.ports, "pet": "iface.not_pet"})
    with pytest.raises(Exception, match="pet"):
        kit_structure.check_slot_contract(moved)


def test_the_integr_process_reads_no_forcing() -> None:
    case = _case(INTEGR)
    assert case.forcing_fields == ()
    # a field name that is no forcing field: every field of the bucket forcing is perturbed
    kit_runs.check_reads(dataclasses.replace(case, forcing_fields=("<no forcing field>",)))
