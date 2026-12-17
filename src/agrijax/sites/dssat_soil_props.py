"""Host-side, crop-neutral: the bulk density ``BD`` and organic carbon ``OC`` of a soil profile's layers
as DSSAT-CSM's ``SOILDYN`` holds them in the season's first ``SOILPROP``, read from the soil file.

Every builder of a DSSAT day (the maize builder :mod:`agrijax.sites.dssat_free_run` and the nitrogen
builders) takes both from here, so that no crop's builder imports another crop's builder for a soil
value. The values are those the maize builder computed before this module held them (the functions
moved, unchanged).

Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:287-300 (the read), 503-520 (``BD``), 674-711
(``OC``), InputModule/optempy2k.for:545-556 (the ``DSSAT48.INP`` layer line) (BSD-3).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agrijax.io.dssat._f77 import decimal_of

__all__ = ["BD_DEFAULT", "BD_MIN", "soil_bd_oc", "stemp_bulk_density"]

#: the bulk density ``SOILDYN`` gives a layer without one [g cm-3]
#: (``Soil/SoilUtilities/SOILDYN.for:510-511``, ``IF (BD(L) .LT. 0.001) BD(L) = 1.2``)
BD_DEFAULT = 1.2
#: the bulk density below which ``SOILDYN`` takes :data:`BD_DEFAULT` [g cm-3] (``SOILDYN.for:510``)
BD_MIN = 0.001
#: ``DSSAT48.INP`` edit descriptor ``(w, d)`` of a layer's ``BD`` (``InputModule/optempy2k.for:545-556``,
#: ``1X,F5.2`` after ``SWCN``)
_BD_F = (5, 2)


def stemp_bulk_density(profile: Any, soil: Any) -> np.ndarray:
    """Host-side: the layers' bulk density ``STEMP`` reads [g cm-3]: the soil file's ``SBDM`` matched
    onto the layers of ``soil`` (:func:`~agrijax.io.dssat.native_soil.native_soil`) by ``LMATCH``,
    printed ``F5.2`` in ``DSSAT48.INP`` and read back by ``SOILDYN``, which sets
    :data:`BD_DEFAULT` where it is below :data:`BD_MIN` (a missing value, ``-99``, included)."""
    from agrijax.io.dssat.native_soil import _inp, lmatch, lyrset2, lyrset3

    n = profile.n_layers
    z = np.asarray(soil.zlayr, dtype=np.float32)
    if "SBDM" in profile.layers:
        raw = np.asarray(profile.layers["SBDM"], dtype=np.float64)[:n]
        raw = np.where(np.isfinite(raw), raw, -99.0)
    else:
        raw = np.full(n, -99.0)
    ds = lyrset3(z) if soil.mesol == "3" else lyrset2(z)
    matched = lmatch(z, raw.astype(np.float32), ds)
    # a missing value (-99) does not fit F5.2; SOILDYN replaces it as any value below BD_MIN
    bd = np.asarray([_inp(v, *_BD_F) if v >= BD_MIN else 0.0 for v in matched], dtype=np.float64)
    # the decimals of the printed values, as native_soil holds the other layer values
    return np.where(bd < BD_MIN, BD_DEFAULT, decimal_of(bd.astype(np.float32)))


def soil_bd_oc(profile: Any, soil: Any) -> tuple[np.ndarray, np.ndarray]:
    """Host-side: the bulk density ``BD`` [g cm-3] and organic carbon ``OC`` [%] of the layers of
    ``soil`` (:func:`~agrijax.io.dssat.native_soil.native_soil` of the soil file's ``profile``) as the
    season's first ``SOILPROP`` holds them, the decimals of the ``REAL*4`` values: ``BD`` as ``SOILDYN``
    reads it back from ``DSSAT48.INP`` (:func:`stemp_bulk_density`), ``OC`` matched, printed and, where it
    is missing, estimated from the texture as ``SOILDYN`` does with the soil water on
    (:func:`~agrijax.io.dssat.native_n.soil_n_properties`; the statements do not depend on the
    nitrogen switch for ``OC``). The record PS1 of a builder-made run carries both from its first day
    (the baseline of the fields without a daily series).

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:287-300 (the read), 510-520 (``BD``),
    674-711 (``OC``) (BSD-3)."""
    from agrijax.io.dssat.native_n import soil_n_properties, sol_n_columns

    bd = np.asarray(stemp_bulk_density(profile, soil), dtype=np.float64)
    oc = decimal_of(np.asarray(soil_n_properties(sol_n_columns(profile), soil).oc, dtype=np.float32))
    return bd, np.asarray(oc, dtype=np.float64)
