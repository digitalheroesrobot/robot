"""Materialize repeat passes as Cartesian source rows before stationary IK."""
import copy

import numpy as np

from core.conveyor_group_report import fixed_x_repeat_groups


def materialize_repeats(records):
    """Return independent source records, with each repeat join included in IK.

    Do not generate spray-on links across distinct strokes. Closed paths retain
    their direction; open paths alternate direction (turnarounds are subject to
    the same dynamic checks). Only a genuinely shared endpoint is deduplicated.
    """
    result = []
    expanded = {}
    for count, group in fixed_x_repeat_groups(records):
        gid = int(group[0].get("group_id", int(group[0].get("stroke_id", 0))+1))
        if count == 1:
            result.extend(copy.deepcopy(group))
            continue
        if len(group) < 2 or len({int(r.get("stroke_id", 0)) for r in group}) != 1:
            raise ValueError(f"Group {gid}: repeats require one continuous spray stroke.")
        if any(not bool(r.get("spray_on", True)) for r in group):
            raise ValueError(f"Group {gid}: repeats cannot contain spray-OFF rows.")
        xyz = np.asarray([r["nozzle_point_product"] for r in group], float)
        quat = np.asarray([r["quaternion_product_xyzw"] for r in group], float)
        if (xyz.shape != (len(group), 3) or quat.shape != (len(group), 4)
                or not np.isfinite(xyz).all() or not np.isfinite(quat).all()
                or np.any(np.linalg.norm(quat, axis=1) < 1e-12)):
            raise ValueError(f"Group {gid}: invalid repeated pose geometry.")
        ds = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        positive = ds[ds > 1e-12]
        if not len(positive):
            raise ValueError(f"Group {gid}: repeated path has zero length.")
        gap = np.linalg.norm(xyz[-1]-xyz[0])
        closed = (len(group) >= 4 and gap <= 1.5*np.median(positive)
                  and gap <= .10*ds.sum())
        shared = gap <= 1e-12
        if closed and shared:
            q = quat / np.linalg.norm(quat, axis=1)[:, None]
            if abs(q[0] @ q[-1]) < 1-1e-12:
                raise ValueError(f"Group {gid}: coincident repeat endpoints have different orientations.")
            # Do not discard different intended surface witnesses at the seam.
            a, b = group[0], group[-1]
            if ("surface_point_product" in a) != ("surface_point_product" in b) or (
                    "surface_point_product" in a and not np.allclose(
                        a["surface_point_product"], b["surface_point_product"], atol=1e-10, rtol=0)):
                raise ValueError(f"Group {gid}: repeat endpoints have different intended surface points.")
        start = len(result)
        for n in range(count):
            order = group[::-1] if not closed and n % 2 else group
            skip = n > 0 and (not closed or shared)
            for record in order[int(skip):]:
                item = copy.deepcopy(record)
                item["_repeat_count"] = 1
                item["_materialized_repeat_count"] = count
                item["_repeat_round"] = n + 1
                # A copied sparse guide/control handle must not replace the
                # expanded dense route on subsequent editor operations.
                for key in ("_standard_guide", "_control_group_id", "_control_point_index",
                            "_reachability_status", "_fixed_x_dynamic_status",
                            "_reachability_original_nozzle_point_world",
                            "_reachability_original_quaternion_product_xyzw"):
                    item.pop(key, None)
                item["_is_control_point"] = False
                result.append(item)
        expanded[gid] = (count, len(result)-start)
    return result, expanded


def repeat_sections_complete(records, plan):
    """Never accept a fallback that breaks an expanded group into sections."""
    sections = [s.get("source_rows", []) for s in (plan or {}).get("sections", [])]
    rows = {}
    for i, record in enumerate(records, 1):
        if record.get("_materialized_repeat_count", 1) > 1:
            rows.setdefault(int(record.get("group_id", 1)), []).append(i)
    return all(indices in sections for indices in rows.values())
