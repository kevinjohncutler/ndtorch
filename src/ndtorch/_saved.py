"""Measured choices on disk: a user cache, plus the tables that ship with the package for GPUs already measured.

A file maps a device to {problem: entry}. The device name starts with the GPU model and ends with the software
versions: the user cache is read for exactly this device, a shipped table for this GPU model with any versions.

    NDTORCH_TUNE=0      never measure; a problem without a saved choice runs the default
    NDTORCH_CACHE_DIR   where the user cache lives
"""
from __future__ import annotations

import json
import os
import sys
import tempfile


def tuning_allowed() -> bool:
    return os.environ.get("NDTORCH_TUNE", "1") != "0"


def cache_dir() -> str:
    if os.environ.get("NDTORCH_CACHE_DIR"):
        return os.environ["NDTORCH_CACHE_DIR"]
    if sys.platform == "win32":
        root = os.environ.get("LOCALAPPDATA", os.path.expanduser("~"))
    elif sys.platform == "darwin":
        root = os.path.expanduser("~/Library/Caches")
    else:
        root = os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
    return os.path.join(root, "ndtorch")


def read(path) -> dict:
    try:
        with open(path) as f:
            data = json.load(f)
        return data.get("devices", {}) if data.get("version") == 1 else {}
    except (OSError, ValueError):
        return {}


def write(path, device: str, entries: dict):
    """Merge entries into the file at path (re-read first, so concurrent processes keep each other's)."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    devices = read(path)
    devices.setdefault(device, {}).update(entries)
    handle, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    with os.fdopen(handle, "w") as f:
        json.dump({"version": 1, "devices": devices}, f, indent=0, sort_keys=True)
    os.replace(tmp, path)


class Table:
    """The saved choices of one kind. `gpu(index)` names the GPU model, `versions(index)` the software."""

    def __init__(self, filename, gpu, versions):
        self.filename, self.gpu, self.versions = filename, gpu, versions
        self.shipped_path = os.path.join(os.path.dirname(__file__), "data", filename)
        self.clear()

    def path(self) -> str:
        return os.path.join(cache_dir(), self.filename)

    def device(self, index) -> str:
        return f"{self.gpu(index)} {self.versions(index)}"

    def user(self, index) -> dict:
        if index not in self._user:
            self._user[index] = dict(read(self.path()).get(self.device(index), {}))
        return self._user[index]

    def shipped(self, index) -> dict:
        """Shipped entries for this GPU model; the ones measured with these versions win."""
        if index not in self._shipped:
            merged, devices, here = {}, read(self.shipped_path), self.device(index)
            for name in sorted((n for n in devices if n.startswith(self.gpu(index) + " ")), key=lambda n: n == here):
                merged.update(devices[name])
            self._shipped[index] = merged
        return self._shipped[index]

    def find(self, index, key) -> list:
        """The entries saved for this problem, the user's first."""
        return [e for e in (self.user(index).get(key), self.shipped(index).get(key)) if e is not None]

    def save(self, index, key, entry):
        self.user(index)[key] = entry
        try:
            write(self.path(), self.device(index), {key: entry})
        except OSError:
            pass   # a read-only home: keep the choice for this process

    def export(self, path, index, keys=None) -> int:
        """Copy this GPU's saved choices (all, or only `keys`) into another file."""
        entries = {k: v for k, v in self.user(index).items() if keys is None or k in keys}
        write(path, self.device(index), entries)
        return len(entries)

    def clear(self):
        """Forget what was loaded in this process (the files stay)."""
        self._user, self._shipped = {}, {}
