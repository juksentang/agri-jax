"""The input builders run on the host.

The builders of the DSSAT-free inputs (:func:`agrijax.sites.dssat_free_run.dssat_free_inputs` and the
others) make many small arrays and read them back leaf by leaf (``np.asarray``); the season-finding
run of one treatment is one site. On a machine whose default JAX device is a GPU each of those
operations was a device round trip (a device-to-host copy per leaf, 30 ms each under WSL), so
building the inputs of one scenario took seconds there. :func:`on_host` runs a builder with JAX's
default device set to the CPU: every array it makes is computed where it is read, the inputs are the
ones a CPU-only machine builds (bit for bit), and the runs that use them place them where they run
(``jax.device_put`` / uncommitted arrays move to the run's device).
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

__all__ = ["on_host"]


@contextlib.contextmanager
def on_host() -> Iterator[None]:
    """JAX's default device set to the first CPU device inside the block (a no-op when JAX has no
    CPU backend); usable as a decorator."""
    import jax

    try:
        cpu = jax.devices("cpu")[0]
    except RuntimeError:  # no CPU backend (JAX_PLATFORMS without cpu)
        yield
        return
    with jax.default_device(cpu):
        yield
