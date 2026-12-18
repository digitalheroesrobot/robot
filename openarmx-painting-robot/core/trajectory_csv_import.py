"""Read multiple original/legacy route files without joining their spray groups."""
import csv

FIELDS = ["t","x","y","z","qx","qy","qz","qw","group_id"]
LEGACY = FIELDS[:-1] + ["on/off","group_id"]


def read_route_files(filenames, hole_files=(), recorded_mm=None):
    output = []
    next_id = 1
    filenames = list(filenames)
    for file_index, filename in enumerate(filenames):
        with open(filename, newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames not in (FIELDS, LEGACY):
                raise ValueError(f"{filename}: invalid CSV header")
            rows = list(reader)
        if not rows:
            raise ValueError(f"{filename}: empty route")
        groups = []
        for row in rows:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{filename}: malformed row")
            state = row.get("on/off", "1").strip()
            group = int(row["group_id"])
            if state not in ("0","1") or group < 1:
                raise ValueError(f"{filename}: invalid state or group")
            row["on/off"] = state
            row["group_id"] = group
            if state == "1" and (not groups or groups[-1] != group):
                if groups and group <= groups[-1]:
                    raise ValueError(f"{filename}: groups must increase in file order")
                groups.append(group)
        if not groups:
            raise ValueError(f"{filename}: no spray poses")
        mapping = {g: next_id+i for i,g in enumerate(groups)}
        next_id += len(groups)
        following = None
        for row in reversed(rows):
            g = row["group_id"]
            if row["on/off"] == "1":
                following = g
            elif (following is not None and following != g) or g not in mapping:
                raise ValueError(f"{filename}: invalid OFF group")
        # Between files the group change already represents the transfer.
        # Retain trailing OFF rows of the last/sole file for legacy playback.
        while file_index < len(filenames)-1 and rows and rows[-1]["on/off"] == "0":
            rows.pop()
        for row in rows:
            row["group_id"] = str(mapping[row["group_id"]])
            row["_hole_route"] = filename in hole_files
            if recorded_mm is not None and not row["_hole_route"]:
                row["_recorded_mm"] = recorded_mm[filename]
            output.append(row)
    return output
