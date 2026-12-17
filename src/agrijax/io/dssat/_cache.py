"""Per-process cache of parsed DSSAT text files, keyed by content.

The scenarios of one experiment read the same soil, weather, genotype and standard-data files over
and over (every scenario of ``Experiment.scenarios`` parsed them again). :func:`file_cached` wraps a
reader ``read(path, *options)`` so that each file is parsed once per process:

* the key is the reader, the path as given (``str``: it may appear in messages), a digest of the
  pickled options (their content: two options that print alike but differ, such as NumPy or JAX
  scalars, are two keys; a call whose options cannot be pickled is not cached) and a BLAKE2b digest
  of the file's bytes; an edited file (whatever its size or modification time) is parsed again, and
  two files of the same name in different directories are two entries;
* the digest is computed from the bytes, read again on every call, unless the file's ``stat``
  (device, inode, size, modification and change times) is the one it had when its digest was
  computed and the file was then already :data:`SETTLED_NS` old (the "racily clean" rule of git,
  with a margin well above the coarsest time-stamp tick, 2 s on FAT): an edit within the time-stamp
  granularity cannot hide behind an unchanged ``stat``. This assumes POSIX change times (set by the
  kernel on every write, never set back by a user), so the shortcut is off on Windows, where
  ``st_ctime`` is the creation time. On a network file system it also assumes that the server's time
  stamps and this machine's clock agree within the margin and that ``stat`` is not served from a
  stale attribute cache after another client wrote the file (NFS ``actimeo``); where that does not
  hold, switch the cache off. Every call still runs one ``stat``;
* the reader parses exactly the bytes that were hashed (:func:`read_bytes` hands them to
  :func:`agrijax.io.dssat._fixed.read_lines` while the reader runs), so a file changed during the
  call cannot leave a stale entry;
* every call returns its own copy (callers may mutate what they get): the value is kept pickled
  and unpickled on each call (several times faster than ``copy.deepcopy`` on the nested soil,
  species and FileX records); a value that cannot be pickled is returned uncached; a reader's own
  internal use can take the shared value with :func:`shared` (read only);
* warnings: a caching reader warns through :func:`cache_warn`, which records the warning on the
  calling thread only (no change to the process-wide ``warnings`` state, so threads that build
  inputs in parallel neither lose nor exchange warnings); the warning is stored with the entry and
  raised again on every call, at the same location as without the cache (a location inside the
  reader keeps its module and registry, one above it is the same caller frame), so filters and the
  once-per-location rule work as before. Other warnings of a reader are raised on a miss only. An
  exception is never cached.

``AGRI_JAX_IO_CACHE=0`` switches the cache off (every call parses, as before). :func:`clear` empties
it. At most :data:`MAX_ENTRIES` parsed files and :data:`MAX_BYTES` pickled bytes are kept (least
recently used first out; the kept values take 2 to 7 times their pickled size in memory). A forked child
starts with a fresh lock.
"""

from __future__ import annotations

import functools
import hashlib
import os
import pickle
import sys
import threading
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any, TypeVar

__all__ = [
    "MAX_BYTES",
    "MAX_ENTRIES",
    "SETTLED_NS",
    "cache_warn",
    "clear",
    "enabled",
    "file_cached",
    "read_bytes",
    "shared",
    "stats",
]

#: parsed files kept per process (a soil file, a weather year, a genotype file is one entry each)
MAX_ENTRIES = 512
#: pickled bytes kept per process; the parsed values in memory take about 2 to 7 times their pickled
#: size (pandas frames, dicts of Python objects), so this bounds resident memory to a few hundred MB
MAX_BYTES = 64 * 1024 * 1024
#: a file whose modification and change times are at least this old when its digest is computed
#: keeps that digest while its ``stat`` is unchanged (ns; above the coarsest time-stamp tick, 2 s)
SETTLED_NS = 5_000_000_000
_DIGEST_BYTES = 16
#: whether ``st_ctime`` is the change time (POSIX); on Windows it is the creation time
_CTIME_IS_CHANGE = os.name != "nt"

# a recorded warning: (message, category, where); where = ("up", k) for the k-th frame above the
# wrapper, or ("at", filename, lineno, module globals) for a location inside the reader
_Warning = tuple[Any, type[Warning], tuple[Any, ...]]

_lock = threading.RLock()
_store: OrderedDict[tuple[Any, ...], tuple[Any, bytes, list[_Warning]]] = OrderedDict()
_bytes = [0]
_digests: dict[str, tuple[tuple[int, ...], bytes]] = {}
_stats = {"hits": 0, "misses": 0, "reads": 0}
_local = threading.local()

F = TypeVar("F", bound=Callable[..., Any])
T = TypeVar("T")


def _after_fork_in_child() -> None:
    """A fork taken while another thread held the lock would leave it held forever in the child."""
    global _lock
    _lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def enabled() -> bool:
    """Whether the cache is on (``AGRI_JAX_IO_CACHE`` unset or not ``0``)."""
    return os.environ.get("AGRI_JAX_IO_CACHE", "1").strip() != "0"


def clear() -> None:
    """Forget every parsed file and digest."""
    with _lock:
        _store.clear()
        _bytes[0] = 0
        _digests.clear()
        _stats.update(hits=0, misses=0, reads=0)


def stats() -> dict[str, int]:
    """``{"entries", "bytes", "hits", "misses", "reads"}`` of this process (``reads``: files read to
    hash)."""
    with _lock:
        return {"entries": len(_store), "bytes": _bytes[0], **_stats}


def read_bytes(path: str | os.PathLike[str]) -> bytes:
    """The bytes of ``path``: those a :func:`file_cached` reader is parsing (the hashed ones) when
    called from inside it, else the file's."""
    pre = getattr(_local, "pre", None)
    if pre:
        data = pre.get(os.fspath(path))
        if data is not None:
            return data
    return Path(path).read_bytes()


def cache_warn(message: Any, category: type[Warning] = UserWarning, stacklevel: int = 1) -> None:
    """``warnings.warn(message, category, stacklevel)`` for code a :func:`file_cached` reader runs:
    inside such a reader (on this thread) the warning is recorded with the entry and raised by the
    wrapper on this and every later call; elsewhere it is raised at once."""
    rec = getattr(_local, "rec", None)
    if not rec:
        warnings.warn(message, category, stacklevel=stacklevel + 1)
        return
    wrapper_frame, sink = rec[-1]
    target: FrameType | None = sys._getframe(stacklevel)
    f: FrameType | None = sys._getframe(1)
    while f is not None and f is not wrapper_frame:
        if f is target:  # inside the reader: a fixed location
            sink.append((message, category, ("at", f.f_code.co_filename, f.f_lineno, f.f_globals)))
            return
        f = f.f_back
    k = 0
    while f is not None and f is not target:
        f = f.f_back
        k += 1
    sink.append((message, category, ("up", k if f is not None else 1)))


def _replay(caught: list[_Warning]) -> None:
    """Raise the recorded warnings again from the wrapper (its frame is ``stacklevel=2`` here)."""
    for message, category, where in caught:
        if where[0] == "up":
            warnings.warn(message, category, stacklevel=where[1] + 2)
        else:
            _, filename, lineno, g = where
            warnings.warn_explicit(
                message,
                category,
                filename,
                lineno,
                module=g.get("__name__"),
                registry=g.setdefault("__warningregistry__", {}),
                module_globals=g,
            )


def _digest(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=_DIGEST_BYTES).digest()


def _read(p: str) -> tuple[bytes, bytes]:
    """The bytes of ``p`` and their digest; the digest is kept for the ``stat`` taken before the read
    when the file had settled (module docstring)."""
    st = os.stat(p)
    data = Path(p).read_bytes()
    dg = _digest(data)
    with _lock:
        _stats["reads"] += 1
        if _CTIME_IS_CHANGE and time.time_ns() - max(st.st_mtime_ns, st.st_ctime_ns) >= SETTLED_NS:
            _digests[p] = (_stat_key(st), dg)
        else:
            _digests.pop(p, None)
    return data, dg


def _stat_key(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _known_digest(p: str) -> bytes | None:
    """The kept digest of ``p`` when its ``stat`` is unchanged."""
    with _lock:
        known = _digests.get(p)
    if known is None:
        return None
    try:
        st = os.stat(p)
    except OSError:
        return None
    return known[1] if _stat_key(st) == known[0] else None


def _options_key(args: tuple[Any, ...], kw: dict[str, Any]) -> bytes | None:
    """A digest of the options' content, or ``None`` when they cannot be pickled (not cached)."""
    try:
        blob = pickle.dumps((args, sorted(kw.items())), protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        return None
    return _digest(blob)


def file_cached(read: F) -> F:
    """``read(path, *options)`` parsed once per file content and process (module docstring);
    the wrapper takes ``copy=False`` to return the shared value (read only, :func:`shared`)."""
    name = f"{read.__module__}.{read.__qualname__}"

    @functools.wraps(read)
    def wrapper(path: Any, *args: Any, copy: bool = True, **kw: Any) -> Any:
        if not enabled():
            return read(path, *args, **kw)
        opts = _options_key(args, kw)
        if opts is None:
            return read(path, *args, **kw)
        p = os.fspath(path)
        data: bytes | None = None
        dg = _known_digest(p)
        if dg is None:
            data, dg = _read(p)
        key = (name, p, opts, dg)
        with _lock:
            hit = _store.get(key)
            if hit is not None:
                _store.move_to_end(key)
                _stats["hits"] += 1
        if hit is None:
            if data is None:  # an entry dropped from the store: read (and hash) the bytes parsed
                data, dg = _read(p)
                key = (name, p, opts, dg)
            pre = getattr(_local, "pre", None)
            rec = getattr(_local, "rec", None)
            caught: list[_Warning] = []
            _local.pre = {**(pre or {}), p: data}
            _local.rec = [*(rec or []), (sys._getframe(0), caught)]
            try:
                value = read(path, *args, **kw)
            finally:
                _local.pre = pre
                _local.rec = rec
            try:
                blob = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:  # not picklable: returned uncached
                _replay(caught)
                return value
            hit = (value, blob, caught)
            with _lock:
                _stats["misses"] += 1
                old = _store.pop(key, None)
                if old is not None:
                    _bytes[0] -= len(old[1])
                _store[key] = hit
                _bytes[0] += len(blob)
                while len(_store) > 1 and (len(_store) > MAX_ENTRIES or _bytes[0] > MAX_BYTES):
                    _, (_v, b, _w) = _store.popitem(last=False)
                    _bytes[0] -= len(b)
        value, blob, caught = hit
        _replay(caught)
        return value if not copy else pickle.loads(blob)

    return wrapper  # type: ignore[return-value]


def shared(read: Callable[..., T], path: Any, *args: Any, **kw: Any) -> T:
    """``read(path, *args, **kw)`` of a :func:`file_cached` reader without the copy: the cached value
    itself, for read-only use inside the readers (never mutate it, never hand it to a caller)."""
    return read(path, *args, copy=False, **kw)
