"""Persistent settings for the ELF Analyzer plugin."""

from __future__ import annotations

import json
import logging
import math
import os

_LOG = logging.getLogger(__name__)
SETTINGS_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "settings.json"
)

ISOSURFACE_COLORS = {
    "#3b82f6": "Blue",
    "#14b8a6": "Teal",
    "#f59e0b": "Amber",
    "#ef4444": "Red",
    "#a855f7": "Purple",
    "#22c55e": "Green",
    "#e2e8f0": "Silver",
}

SLICE_COLORMAPS = {
    "jet": "Rainbow (jet)",
    "turbo": "Turbo",
    "viridis": "Viridis",
    "plasma": "Plasma",
    "inferno": "Inferno",
    "coolwarm": "Cool-Warm",
    "Blues": "Blues",
}

PLANE_MODES = {
    "atoms": "Through 3 Atoms",
    "XY": "XY Plane (Center)",
    "XZ": "XZ Plane (Center)",
    "YZ": "YZ Plane (Center)",
}

DEFAULTS = {
    "grid_spacing": 0.20,
    "grid_margin": 4.5,
    "show_surface": True,
    "isovalue": 0.80,
    "surface_color": "#3b82f6",
    "opacity": 0.75,
    "smooth": True,
    "slice_plane_mode": "atoms",
    "slice_offset": 0.0,
    "slice_margin": 3.0,
    "slice_grid_size": 120,
    "slice_colormap": "jet",
    "slice_contours": True,
    "slice_show_atoms": True,
    "slice_dpi": 300,
}

#: Stored in a project: everything that changes what is shown.
PROJECT_KEYS = tuple(key for key in DEFAULTS if key != "slice_dpi")

#: These belong to one molecule and are no default for the next.
_NOT_SAVED = frozenset({"slice_offset"})

_BOUNDS = {
    "grid_spacing": (0.05, 0.50),
    "grid_margin": (0.5, 10.0),
    "isovalue": (0.05, 0.99),
    "opacity": (0.05, 1.0),
    "slice_offset": (-20.0, 20.0),
    "slice_margin": (0.5, 10.0),
    "slice_grid_size": (20, 400),
    "slice_dpi": (72, 600),
}

_CHOICES = {
    "surface_color": ISOSURFACE_COLORS,
    "slice_plane_mode": PLANE_MODES,
    "slice_colormap": SLICE_COLORMAPS,
}


def sanitize(raw):
    """Return a clean settings dict merged over DEFAULTS."""
    clean = dict(DEFAULTS)
    if not isinstance(raw, dict):
        return clean
    for key, default in DEFAULTS.items():
        if key not in raw:
            continue
        val = raw[key]
        if isinstance(default, bool):
            if isinstance(val, bool):
                clean[key] = val
        elif key in _CHOICES:
            if isinstance(val, str) and val in _CHOICES[key]:
                clean[key] = val
        elif key in _BOUNDS:
            lo, hi = _BOUNDS[key]
            if (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(val)
            ):
                v = int(val) if isinstance(default, int) else float(val)
                if lo <= v <= hi:
                    clean[key] = v
    return clean


def load_settings(path=None):
    target = SETTINGS_FILE if path is None else path
    try:
        with open(target, encoding="utf-8") as handle:
            return sanitize(json.load(handle))
    except (OSError, ValueError):
        return dict(DEFAULTS)


def save_changes(patch, path=None):
    """Store only *patch*: the rest may come from a project, not from the user."""
    patch = {key: value for key, value in patch.items() if key not in _NOT_SAVED}
    if patch:
        save_settings({**load_settings(path), **patch}, path)


def save_settings(values, path=None):
    target = SETTINGS_FILE if path is None else path
    try:
        with open(target, "w", encoding="utf-8") as handle:
            json.dump(sanitize(values), handle, indent=2)
    except OSError as exc:
        _LOG.warning("ELF Analyzer: saving settings failed: %s", exc)
