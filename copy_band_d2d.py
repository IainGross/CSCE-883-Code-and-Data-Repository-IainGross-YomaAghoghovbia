import os
import shutil

# Define the file containing the paths
list_file = "file_paths.txt"  # Update with the correct filename

# Read the list file
with open(list_file, "r") as f:
    lines = f.readlines()

# Process each line
for line in lines:
    paths = line.strip().split()  # Split into source and destination
    if len(paths) != 2:
        print(f"Skipping malformed line: {line.strip()}")
        continue

    source_dir = paths[0]
    destination_dir = paths[1]
    source_file = os.path.join(source_dir, "POSCAR_opt")  # File to copy
    destination_file = os.path.join(destination_dir, "POSCAR")

    # Ensure source file exists
    if not os.path.exists(source_file):
        print(f"Source file not found: {source_file}")
        continue

    # Ensure the destination directory exists
    os.makedirs(destination_dir, exist_ok=True)

    # Copy the file
    shutil.copy2(source_file, destination_file)
    print(f"Copied {source_file} -> {destination_file}")

print("All files copied successfully!")
