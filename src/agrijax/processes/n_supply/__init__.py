"""Crop-neutral producers of the crop nitrogen port (P10, ``iface.crop_n.<slot>``).

:func:`crop_n_replay` writes the port from a forcing series (the reference run's daily nitrogen
factors: ``NSTRES``, ``AGEFAC``, ``NDEF3``, ``NPOOL``). A crop's computed producer lives in its crop's
package and fills the same state slot ``n_supply.<slot>`` (CERES-Maize's ``MZ_NFACTO``:
:mod:`agrijax.processes.crop.ceres_maize.nfacto`); the consumer (the ``nstress_replay`` crop growth)
does not change.
"""

from .replay import CropNReplayForcing, CropNReplayState, crop_n_replay

__all__ = ["CropNReplayForcing", "CropNReplayState", "crop_n_replay"]
