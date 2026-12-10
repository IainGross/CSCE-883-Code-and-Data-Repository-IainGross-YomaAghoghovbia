import os
import shutil

# Each line contains: source_directory destination_directory
list_file = "dir"

# Generate the filenames to copy.
files_to_copy = [
    f"{prefix}-{number:03d}"
    for number in range(1, 31)
    for prefix in ("POSCAR", "vasprun.xml")
]

with open(list_file, "r") as f:
    for line_number, line in enumerate(f, start=1):
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        paths = line.split()

        if len(paths) != 2:
            print(f"Skipping malformed line {line_number}: {line}")
            continue

        source_dir, destination_dir = paths

        os.makedirs(destination_dir, exist_ok=True)

        for filename in files_to_copy:
            source_file = os.path.join(source_dir, filename)
            destination_file = os.path.join(destination_dir, filename)

            if not os.path.isfile(source_file):
                print(f"Source file not found: {source_file}")
                continue

            shutil.copy2(source_file, destination_file)
            print(f"Copied {source_file} -> {destination_file}")

print("Finished copying files!")