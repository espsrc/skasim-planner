#!/usr/bin/env python3
"""Sync telescope layouts, diameters, and SEFD tables from SKASim and Karabo.

Uses ONLY metadata defined in SKASim (`src/skasim/utils.py`, `data/sefd/*.json`)
and Karabo (`karabo/simulation/telescope.py`, `karabo/simulation/telescope_versions.py`,
`karabo/data/*.tm`), with zero external or fabricated telescope parameters.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/skasim_planner"))
from oskar_layout import parse_karabo_telescopes, read_oskar_tm  # noqa: E402


def parse_skasim_diameters(utils_py: Path) -> dict[str, float]:
    """Extract the `DIAMETERS` mapping (in metres) from SKASim's `src/skasim/utils.py`."""
    tree = ast.parse(utils_py.read_text(encoding="utf-8"), filename=str(utils_py))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "DIAMETERS" for t in node.targets
        ):
            if not isinstance(node.value, ast.Dict):
                break
            out: dict[str, float] = {}
            for k_node, v_node in zip(node.value.keys, node.value.values, strict=True):
                if not isinstance(k_node, ast.Constant) or not isinstance(k_node.value, str):
                    continue
                # Match `<number> * u.m` or bare `<number>`
                num_node = (
                    v_node.left
                    if isinstance(v_node, ast.BinOp) and isinstance(v_node.op, ast.Mult)
                    else v_node
                )
                if isinstance(num_node, ast.Constant) and isinstance(num_node.value, (int, float)):
                    out[k_node.value] = float(num_node.value)
            return out
    raise RuntimeError(f"Could not find DIAMETERS dict in {utils_py}")


def lookup_skasim_diameter(name: str, diameters: dict[str, float]) -> float | None:
    """Apply SKASim's exact `get_diameter` rules (`src/skasim/utils.py:96-114`)."""
    upper = name.upper()
    by_upper = {k.upper(): v for k, v in diameters.items()}
    if upper in by_upper:
        return by_upper[upper]
    if "SKA" in upper or "SKA1" in upper:
        if "LOW" in upper:
            return by_upper.get("SKA1LOW")
        if "MID" in upper:
            return by_upper.get("SKA1MID")
    return None


def parse_skasim_sefds(sefd_dir: Path) -> dict[str, Any]:
    """Read bundled per-antenna SEFD JSON tables from SKASim's `data/sefd/`."""
    tables: dict[str, Any] = {}
    for p in sorted(sefd_dir.glob("*.json")):
        raw = json.loads(p.read_text(encoding="utf-8"))
        ants = raw.get("antennas", [])
        if not ants:
            continue
        rel_path = f"data/sefd/{p.name}"
        names = [str(a["name"]) for a in ants]
        vals = [float(a["sefd_jy"]) for a in ants]
        # Compress uniform SEFD tables while preserving exact values & names when heterogeneous
        is_uniform = len(set(vals)) == 1
        default_names = names == [f"station{i:03d}" for i in range(1, len(ants) + 1)]
        tables[rel_path] = {
            "n_stations": len(ants),
            "uniform_sefd_jy": vals[0] if is_uniform else None,
            "sefd_jy": None if is_uniform else vals,
            "antenna_names": None if default_names else names,
        }
    return tables


# Package representative ALMA and ATCA layouts. Runtime discovery can load the rest.
_CURATED_VERSIONS: dict[str, tuple[str, ...]] = {
    "ALMA": (
        "cycle11.1",
        "cycle11.2",
        "cycle11.3",
        "cycle11.4",
        "cycle11.5",
        "cycle11.6",
        "cycle11.7",
        "cycle11.8",
        "cycle11.9",
        "cycle11.10",
    ),
    "ATCA": (
        "6a",
        "6b",
        "6c",
        "6d",
        "1.5a",
        "1.5b",
        "1.5c",
        "1.5d",
        "750a",
        "750b",
        "750c",
        "750d",
        "ew367",
        "h214",
        "h168",
        "h75",
    ),
}


def build_registry_snapshot(
    skasim_dir: Path,
    karabo_root: Path,
    existing_arrays_json: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    diameters = parse_skasim_diameters(skasim_dir / "src" / "skasim" / "utils.py")
    sefd_tables = parse_skasim_sefds(skasim_dir / "data" / "sefd")
    filenames, versions_map = parse_karabo_telescopes(karabo_root / "simulation")
    karabo_data = karabo_root / "data"

    # Preserve SKA-MID dish-type strings ('S'/'M') already verified from SKA-OST layouts
    existing = (
        json.loads(existing_arrays_json.read_text(encoding="utf-8"))
        if existing_arrays_json and existing_arrays_json.is_file()
        else {}
    )

    arrays: dict[str, Any] = {}
    for tel_name, pattern in sorted(filenames.items()):
        if tel_name == "EXAMPLE":
            continue
        diam = lookup_skasim_diameter(tel_name, diameters)
        if diam is None:
            # Not in SKASim's DIAMETERS (`src/skasim/utils.py`)
            continue
        ver_list: list[str | None] = (
            list(versions_map[tel_name]) if tel_name in versions_map else [None]
        )
        if tel_name in _CURATED_VERSIONS:
            allowed = set(_CURATED_VERSIONS[tel_name])
            ver_list = [v for v in ver_list if v in allowed]

        if tel_name == "LOFAR" and ver_list == [None] and "LOFAR:dutch" in existing:
            # Preserve curated ASTRON 3D HBA Dual Inner Dutch + ILT layouts over
            # Karabo's unversioned LOFAR.tm (which mixes LBA + HBA + HBA0/HBA1 with u=0).
            for lofar_key in ("LOFAR:dutch", "LOFAR:ilt"):
                if lofar_key in existing:
                    arrays[lofar_key] = {**existing[lofar_key], "diameter_m": diam}
            continue

        multi_version = len(ver_list) > 1 or (
            len(ver_list) == 1
            and ver_list[0] is not None
            and not tel_name.startswith(("SKA-MID-", "SKA-LOW-"))
        )
        for ver in ver_list:
            tm_name = pattern.format(ver) if ver is not None else pattern
            tm_dir = karabo_data / tm_name
            if not tm_dir.is_dir():
                continue
            key = f"{tel_name}:{ver}" if multi_version and ver is not None else tel_name
            tm_info = read_oskar_tm(tm_dir)
            # Retain the snapshot precision and verify station order before carrying
            # over MID's previously identified MeerKAT and SKA dish types.
            previous = existing.get(key, {})
            precision = 1 if tel_name.startswith("SKA") else 3
            for axis in ("e", "nn", "u"):
                tm_info[axis] = [round(x, precision) for x in tm_info[axis]]
            for angle in ("lon", "lat"):
                tm_info[angle] = round(tm_info[angle], 6)
            types = previous.get("types")
            if types and any(previous[axis] != tm_info[axis] for axis in ("e", "nn", "u")):
                raise ValueError(f"{key} station coordinates changed; verify station types.")
            arrays[key] = {
                "telescope": tel_name,
                "version": ver,
                "diameter_m": diam,
                "has_layout": True,
                "types": types,
                **tm_info,
            }

    # Record e-MERLIN even when Karabo does not yet ship its .tm layout.
    # Preserve a temporarily bundled layout until SKASim/Karabo includes e-MERLIN.tm.
    present_tels = {a.get("telescope", k).upper() for k, a in arrays.items()}
    if "E-MERLIN" not in present_tels and "e-MERLIN" in diameters:
        prev_emerlin = existing.get("e-MERLIN")
        if prev_emerlin and prev_emerlin.get("has_layout"):
            arrays["e-MERLIN"] = {**prev_emerlin, "diameter_m": diameters["e-MERLIN"]}
        else:
            emerlin_sefd = sefd_tables.get("data/sefd/emerlin-sefd.json")
            arrays["e-MERLIN"] = {
                "telescope": "e-MERLIN",
                "version": None,
                "diameter_m": diameters["e-MERLIN"],
                "has_layout": False,
                "missing_layout_reason": (
                    "SKASim defines e-MERLIN's 25 m diameter and 7-station SEFD table "
                    "(data/sefd/emerlin-sefd.json), but Karabo 0.34.0 does not yet include an "
                    "e-MERLIN OSKAR .tm station layout (see SKASim commit 7770612). "
                    "Supply a .tm directory via SKASIM_TM_DIR or --tm-dir to enable it."
                ),
                "lon": None,
                "lat": None,
                "n": emerlin_sefd["n_stations"] if emerlin_sefd else 0,
                "e": [],
                "nn": [],
                "u": [],
                "types": None,
            }

    return arrays, {"diameters_m": diameters, "sefd_tables": sefd_tables}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skasim-dir", type=Path, required=True)
    parser.add_argument("--karabo-root", type=Path, required=True)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "src/skasim_planner" / "data",
    )
    args = parser.parse_args()
    arrays_path = args.out_dir / "arrays.json"
    sefd_path = args.out_dir / "skasim_sefd.json"
    packaged = Path(__file__).resolve().parents[1] / "src/skasim_planner/data/arrays.json"
    seed = arrays_path if arrays_path.is_file() else packaged
    arrays, meta = build_registry_snapshot(args.skasim_dir, args.karabo_root, seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    arrays_path.write_text(json.dumps(arrays, separators=(",", ":")) + "\n", encoding="utf-8")
    sefd_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Synced {len(arrays)} array configurations to {arrays_path}")
    print(f"Synced {len(meta['sefd_tables'])} SEFD tables to {sefd_path}")


if __name__ == "__main__":
    main()
