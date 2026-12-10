#!/usr/bin/env python3
"""Extract final-step forces into OUTPUT_DIR/<structure ID>/force_scf-NNN.

The path list contains one input directory or vasprun.xml file per line.
Example input directory: /database/1616/5_phonons_fitting/sp_4_4_1
Example output: OUTPUT_DIR/1616/force_scf-001

Directories may contain vasprun.xml-001, vasprun.xml-002, ... or a single
vasprun.xml. Numbered input suffixes are retained in the output filenames.
Columns (no header): Fx Fy Fz |F|, in eV/angstrom.
Existing output files with the same names are overwritten.
"""
from __future__ import annotations

from pathlib import Path
import re
import xml.etree.ElementTree as ET
import numpy as np

# USER INPUTS
PATH_LIST_FILE = "dir"
OUTPUT_DIR = "/work/aghoghoo/1_csce_project/DFT_2"


def read_paths(path_file: Path) -> list[Path]:
    """Accept plain paths or a one-column Markdown table of paths."""
    paths = []
    for number, line in enumerate(path_file.read_text().splitlines(), 1):
        entry = line.strip().strip("|").strip()
        if not entry or entry.startswith("#"):
            continue
        if set(entry) <= set("-: "):
            continue
        path = Path(entry).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Line {number}: input path not found: {path}")
        paths.append(path)
    if not paths:
        raise ValueError("No input paths found in the path list.")
    return paths


def structure_id(path: Path) -> str:
    """Use the ID immediately before the 5_phonons_fitting directory."""
    parts = path.parts
    if "5_phonons_fitting" not in parts:
        raise ValueError(f"Cannot identify structure ID in {path}: "
                         "expected <ID>/5_phonons_fitting/...")
    index = parts.index("5_phonons_fitting")
    if index == 0 or not parts[index - 1].isdigit():
        raise ValueError(f"Expected a numerical structure ID in {path}")
    return parts[index - 1]


def input_files(path: Path) -> list[tuple[int, Path]]:
    """Return numbered XML files in ascending numerical order."""
    if path.is_file():
        match = re.fullmatch(r"vasprun\.xml-(\d+)", path.name)
        return [(int(match.group(1)) if match else 1, path)]
    numbered = []
    for candidate in path.glob("vasprun.xml-*"):
        match = re.fullmatch(r"vasprun\.xml-(\d+)", candidate.name)
        if match and candidate.is_file():
            numbered.append((int(match.group(1)), candidate))
    if numbered:
        return sorted(numbered)
    single = path / "vasprun.xml"
    if single.is_file():
        return [(1, single)]
    raise FileNotFoundError(f"No vasprun.xml or vasprun.xml-NNN files in {path}")


def extract_final_forces(vasprun_path: Path) -> np.ndarray:
    """Return forces from the final ionic step, in eV/angstrom."""
    # iterparse keeps memory use modest even for a large vasprun.xml. The last
    # <calculation> block contains the final ionic-step forces.
    forces = None
    try:
        for _, calculation in ET.iterparse(vasprun_path, events=("end",)):
            if calculation.tag != "calculation":
                continue
            force_array = calculation.find(".//varray[@name='forces']")
            if force_array is not None:
                rows = [
                    [float(value) for value in vector.text.split()]
                    for vector in force_array.findall("v")
                ]
                forces = np.asarray(rows, dtype=float)
            calculation.clear()
    except ET.ParseError as exc:
        if forces is None:
            raise ValueError(f"Could not read a completed force block: {exc}") from exc
        print(f"Warning: {vasprun_path} ends mid-XML; using its last complete force block.")

    if forces is None:
        raise ValueError("No ionic-step force block was found.")
    if forces.ndim != 2 or forces.shape[1] != 3:
        raise ValueError(f"Unexpected force array shape: {forces.shape}")
    return forces


def main() -> None:
    paths = read_paths(Path(PATH_LIST_FILE).expanduser())
    output_dir = Path(OUTPUT_DIR).expanduser()

    # Check all destinations before writing to prevent accidental collisions
    # when the list repeats an ID/configuration.
    jobs = []
    destinations = set()
    for path in paths:
        identifier = structure_id(path)
        for number, xml_path in input_files(path):
            output_file = output_dir / identifier / f"force_scf-{number:03d}"
            if output_file in destinations:
                raise ValueError(f"Duplicate output destination: {output_file}. "
                                 "Check the input path list for repeated IDs/configurations.")
            destinations.add(output_file)
            jobs.append((xml_path, output_file))

    for xml_path, output_file in jobs:
        forces = extract_final_forces(xml_path)
        magnitudes = np.linalg.norm(forces, axis=1)
        data = np.column_stack((forces, magnitudes))
        output_file.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(output_file, data, fmt="% .10f")
        print(f"{xml_path} -> {output_file} ({len(forces)} atoms)")

    print(f"Done. Wrote {len(jobs)} force files under {output_dir}")


if __name__ == "__main__":
    main()
