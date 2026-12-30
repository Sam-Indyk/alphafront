"""Saves that survive a crash halfway through. From polytopia-zero."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import torch


def save_atomic(blob: dict, path: str | Path) -> None:
    """Write beside the file, then swap, keeping the one before as `.bak`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(blob, f)
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    os.replace(tmp, path)


def load_resumable(path: str | Path, device="cpu") -> dict | None:
    """The checkpoint, or the one before it if damaged. None if there is none.

    Raises if files exist and none can be read, so that a run never starts
    over on top of a checkpoint someone may still want to recover.
    """
    path = Path(path)
    found = [p for p in (path, path.with_name(path.name + ".bak")) if p.exists()]
    errors = []
    for p in found:
        try:
            return torch.load(p, map_location=device, weights_only=False)
        except Exception as e:
            print(f"cannot read {p.name}: {e}", flush=True)
            errors.append(p.name)
    if errors:
        raise RuntimeError(f"no readable checkpoint among {', '.join(errors)} in {path.parent}")
    return None
