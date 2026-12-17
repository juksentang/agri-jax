"""The soil-dynamics slot of a DSSAT day: DSSAT-CSM v4.8.6.0 ``SOILDYN``, the daily soil properties
``SOILPROP`` changed by the soil organic matter.

* :mod:`.state` - the records :class:`SoilProperties` (PS1, ``iface.soil_prop``) and :class:`SomMass`
  (PS2, ``iface.som_mass``), the baseline :class:`SoilDynParams`, the state :class:`SoilDynState`
  (own state at ``soil_dyn``) and its season start :func:`initial`.
* :mod:`.kernels` - the kernels: the organic-matter block of RATE (:func:`som_block`), the first-call
  values (:func:`first_call`) and INTEGR (:func:`soil_update`).
* :mod:`.process` - the two registered processes ``soil_dyn/som_rate`` and ``soil_dyn/integr``
  ``@dssat-4.8.6.0:faithful``.
* :mod:`.replay` - the replay of PS1 in a replayed or constant day: the slot's daily series
  :class:`SoilPropSeries`, the entry :func:`soil_dyn_replay_entry` (a plain function, not a registered
  process), the record :func:`soil_record` and the slot's morning state :func:`replay_state`.
* :mod:`.coefficients` - the labelled coefficients.

The contract of the two ports (port table, fields, units, dims) is the data of
:mod:`agrijax.iface.soil_prop`. The slot imports only :mod:`agrijax.core` and the port records
:mod:`agrijax.iface` (lint AJ008).
"""

from .coefficients import SOILDYN_COEFFICIENTS, SoilDynCoefficients
from .kernels import (
    FirstCall,
    SoilUpdate,
    SomPending,
    bd_mixture,
    first_call,
    kg2ppm_of,
    layer_depths,
    organic_carbon,
    porosity,
    soil_update,
    som_block,
    som_percent,
    som_rate_pending,
)
from .process import soildyn_integr, soildyn_som_rate
from .replay import (
    REPLAY_FORCING,
    REPLAY_WRITES,
    SoilPropSeries,
    record_at,
    replay_state,
    soil_dyn_replay,
    soil_dyn_replay_entry,
    soil_record,
)
from .state import (
    SOM_METHODS,
    SoilDynParams,
    SoilDynState,
    SoilProperties,
    SomMass,
    initial,
)

__all__ = [
    "REPLAY_FORCING",
    "REPLAY_WRITES",
    "SOILDYN_COEFFICIENTS",
    "SOM_METHODS",
    "FirstCall",
    "SoilDynCoefficients",
    "SoilDynParams",
    "SoilDynState",
    "SoilPropSeries",
    "SoilProperties",
    "SoilUpdate",
    "SomMass",
    "SomPending",
    "bd_mixture",
    "first_call",
    "initial",
    "kg2ppm_of",
    "layer_depths",
    "organic_carbon",
    "porosity",
    "record_at",
    "replay_state",
    "soil_dyn_replay",
    "soil_dyn_replay_entry",
    "soil_record",
    "soil_update",
    "soildyn_integr",
    "soildyn_som_rate",
    "som_block",
    "som_percent",
    "som_rate_pending",
]
