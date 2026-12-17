"""Snapshot of the whole-season inorganic soil nitrogen days (the soil-nitrogen season test runs of
``test_solutes_season_dssat.py``) on every treatment of the N-on treatment set, and a bit-for-bit
comparison of two snapshots.

A change that moves the inputs of ``solutes`` from one source to another (a forcing field to a port
record, a replayed value to the module's own carried state) must leave every daily output unchanged:
the snapshot is written once on the tree before the change and once after it, and the two are
compared leaf by leaf. Only the public functions of ``solutes_season_harness`` are used
(``load_tables``, ``inp_initial``, ``season_inputs``, ``run_season``), so the same script runs on
both trees::

    python tests/integration/solutes_season_snapshot.py write --out before.npz [--data-dir DIR]
    python tests/integration/solutes_season_snapshot.py compare before.npz after.npz

``write`` stores every leaf of the daily states (time axis first) as ``<key>/<path>`` and the RATE
days as ``<key>/dates``. ``compare`` requires every leaf of the first snapshot in the second, with
the same dtype, shape and bytes (NaN included); leaves only in the second (state added by the
change) are listed and not compared. The exit code is 0 when the snapshots agree, 1 otherwise.

Needs the DSSAT nitrogen reference data (cluster).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from agrijax.port.data_layout import data_path, public_keys


def _data_dir(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    return Path(os.environ.get("AGRI_JAX_DATA", str(Path.home() / "agri_jax_data")))


def _leaves(tree: Any) -> dict[str, np.ndarray]:
    import jax

    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    return {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in flat}


def write(data_dir: Path, out: Path) -> int:
    """Run every treatment of the N-on set and store its daily states in ``out``."""
    from solutes_season_harness import (
        INP_RUNS,
        N_ON_SET,
        N_SETS,
        inp_initial,
        load_tables,
        run_season,
        season_inputs,
    )

    keys = list(public_keys(data_dir, json.loads((data_dir / N_SETS / "sets.json").read_text()))[N_ON_SET])
    arrays: dict[str, np.ndarray] = {}
    for key in keys:
        t = load_tables(data_dir, key)
        if t is None:
            print(f"{key}: tables missing", file=sys.stderr)
            return 1
        initial = inp_initial(
            data_path(data_dir, INP_RUNS) / key / "DSSAT48.INP", t["soil_drivers"]["SW"].shape[-1]
        )
        season = season_inputs(t, initial)
        days = run_season(season)
        arrays[f"{key}/dates"] = np.asarray(season.dates)
        for path, v in _leaves(days).items():
            arrays[f"{key}/{path}"] = v
        print(f"{key}: {len(season.dates)} days")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    print(f"{len(keys)} treatments, {len(arrays)} arrays -> {out}")
    return 0


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def compare(a_path: Path, b_path: Path) -> int:
    """Compare snapshot ``a`` (before) with ``b`` (after) bit for bit."""
    a, b = np.load(a_path, allow_pickle=False), np.load(b_path, allow_pickle=False)
    missing = sorted(set(a.files) - set(b.files))
    added = sorted(set(b.files) - set(a.files))
    differ = [k for k in sorted(set(a.files) & set(b.files)) if not _same(a[k], b[k])]
    keys = sorted({k.split("/", 1)[0] for k in a.files})
    n_days = sum(int(a[f"{k}/dates"].size) for k in keys)
    print(f"{len(keys)} treatments, {n_days} days, {len(a.files)} arrays compared")
    added_paths = sorted({k.split("/", 1)[1] for k in added})
    print(f"only in {b_path.name} (not compared): {added_paths}")
    for k in missing[:40]:
        print(f"missing in {b_path.name}: {k}")
    for k in differ[:40]:
        x, y = a[k], b[k]
        if x.shape == y.shape and x.dtype == y.dtype and np.issubdtype(x.dtype, np.number):
            n = int(np.sum(x != y))
            print(f"differs: {k} ({n} of {x.size} values)")
        else:
            print(f"differs: {k} ({x.dtype}{x.shape} vs {y.dtype}{y.shape})")
    ok = not missing and not differ
    print("bit for bit: " + ("yes" if ok else f"no ({len(missing)} missing, {len(differ)} differ)"))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="run the N-on set and write the daily states")
    w.add_argument("--out", required=True, type=Path)
    w.add_argument("--data-dir", default=None)
    c = sub.add_parser("compare", help="compare two snapshots bit for bit")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    args = p.parse_args(argv)
    if args.cmd == "write":
        return write(_data_dir(args.data_dir), args.out)
    return compare(args.a, args.b)


if __name__ == "__main__":
    sys.exit(main())
