"""Read telescope definitions and OSKAR layouts without importing Karabo."""

import ast
import re
from math import isfinite
from pathlib import Path
from typing import Any


def parse_karabo_telescopes(karabo_sim_dir: Path) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Extract `OSKAR_TELESCOPE_TO_FILENAMES` and `OSKAR_TELESCOPE_TO_VERSIONS` from Karabo."""
    tel_py = karabo_sim_dir / "telescope.py"
    ver_py = karabo_sim_dir / "telescope_versions.py"

    ver_tree = ast.parse(ver_py.read_text(encoding="utf-8"), filename=str(ver_py))
    enum_classes: dict[str, list[str]] = {}
    for node in ver_tree.body:
        if isinstance(node, ast.ClassDef):
            vals: list[str] = []
            for item in node.body:
                if (
                    isinstance(item, ast.Assign)
                    and isinstance(item.value, ast.Constant)
                    and isinstance(item.value.value, str)
                ):
                    vals.append(item.value.value)
            if vals:
                enum_classes[node.name] = vals

    tel_tree = ast.parse(tel_py.read_text(encoding="utf-8"), filename=str(tel_py))
    filenames: dict[str, str] = {}
    versions: dict[str, list[str]] = {}
    for node in tel_tree.body:
        target_name: str | None = None
        val_node: ast.AST | None = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            val_node = node.value
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            target_name = node.targets[0].id
            val_node = node.value
        if target_name == "OSKAR_TELESCOPE_TO_FILENAMES" and isinstance(val_node, ast.Dict):
            for k, v in zip(val_node.keys, val_node.values, strict=True):
                if isinstance(k, ast.Constant) and isinstance(v, ast.Constant):
                    filenames[str(k.value)] = str(v.value)
        elif target_name == "OSKAR_TELESCOPE_TO_VERSIONS" and isinstance(val_node, ast.Dict):
            for k, v in zip(val_node.keys, val_node.values, strict=True):
                if isinstance(k, ast.Constant) and isinstance(v, ast.Name) and v.id in enum_classes:
                    versions[str(k.value)] = enum_classes[v.id]
    return filenames, versions


def _rows(path: Path):
    with path.open(encoding="utf-8") as file:
        for index, line in enumerate(file, 1):
            line = line.partition("#")[0].strip()
            if line:
                values = [float(v) for v in re.split(r"[\s,]+", line)[:3]]
                if len(values) < 2 or not all(isfinite(v) for v in values):
                    raise ValueError(f"Invalid coordinate in {path} on line {index}")
                yield values


def read_oskar_tm(tm_dir: Path) -> dict[str, Any]:
    """Read the site position and ENU station offsets of an OSKAR layout."""
    position = next(_rows(tm_dir / "position.txt"), None)
    if position is None:
        raise ValueError(f"Missing site coordinates in {tm_dir}")
    layout = list(_rows(tm_dir / "layout.txt"))
    if len(layout) < 2:
        raise ValueError(f"Fewer than two stations in {tm_dir}")
    return {
        "lon": position[0],
        "lat": position[1],
        "n": len(layout),
        "e": [row[0] for row in layout],
        "nn": [row[1] for row in layout],
        "u": [row[2] if len(row) == 3 else 0.0 for row in layout],
    }
