"""Warnings reported at the user's line.

Lives below the facade and :mod:`agrijax.calib` so both can use it without the calibration layer
importing the facade layer; it imports nothing of the package (``import agrijax`` stays without JAX)."""

from __future__ import annotations

import os
import sys
import warnings

__all__ = ["warn_caller"]

#: the installed ``agrijax`` package directory: frames under it are the library's
_PACKAGE = os.path.dirname(os.path.abspath(__file__)) + os.sep


def warn_caller(message: str, category: type[Warning] = UserWarning) -> None:
    """``warnings.warn(message, category)`` reported at the first frame outside the ``agrijax``
    package: the user's line, however many facade wrappers (:func:`facade_call`) and internal calls lie
    between (a fixed ``stacklevel`` would point into the library; ``skip_file_prefixes`` needs Python
    3.12). The outermost frame when every frame is the package's."""
    frame = sys._getframe(1)
    level = 2  # warnings.warn's stacklevel of the frame that called warn_caller
    while frame.f_back is not None and os.path.abspath(frame.f_code.co_filename).startswith(_PACKAGE):
        frame = frame.f_back
        level += 1
    warnings.warn(message, category, stacklevel=level)
