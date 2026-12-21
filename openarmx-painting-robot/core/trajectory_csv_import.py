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
            if reader.fieldnames == FIELDS+["surface_point_source"]:
                raise ValueError(f"{filename}: internal-bore CSV cannot reconstruct insertion-checked CAD provenance. Regenerate the bore route from the CAD model.")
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


def append_route_records(existing, imported, *, gap_s):
    """Append compact imported groups with independent group/stroke ID offsets.

    Existing records are untouched, including split native strokes and hole
    metadata. Timing is derived by the caller; the new records' relative
    timestamps are offset so they follow the existing ones.
    """
    existing = list(existing)
    if not existing:
        return list(imported)
    group_offset = max(int(r.get("group_id", int(r["stroke_id"]) + 1))
                       for r in existing)
    on_offset = max((int(r["stroke_id"]) for r in existing), default=-1) + 1
    on_offset = max(0, on_offset)
    off_offset = min(0, min(int(r["stroke_id"]) for r in existing))
    timestamp_offset = max(float(r.get("timestamp", 0.0)) for r in existing) + gap_s
    product_time_offset = max(float(r.get("t_product_s", 0.0)) for r in existing) + gap_s
    result = list(existing)
    for source in imported:
        record = dict(source)
        record["group_id"] = int(source["group_id"]) + group_offset
        stroke = int(source["stroke_id"])
        record["stroke_id"] = stroke + (on_offset if stroke >= 0 else off_offset)
        record["timestamp"] = float(source["timestamp"]) + timestamp_offset
        record["t_product_s"] = float(source["t_product_s"]) + product_time_offset
        result.append(record)
    return result
