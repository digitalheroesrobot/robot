"""Read-only preview coordinates in the current CAD viewer; no route mutation."""
import numpy as np


def preview_strokes(result, product, actor, mm_per_unit):
    """Undo conveyor translation at each time before mapping to the visible CAD."""
    wp=np.asarray(product,float); display=np.asarray(actor,float)
    factor=float(mm_per_unit)
    if factor<=0 or wp.shape!=(4,4) or display.shape!=(4,4):
        raise ValueError("Invalid preview frame")
    wp=wp.copy()
    wp[0,3]=float(result["planning_origin_x_m"])
    speed=float(result["speed_mm_s"])/1000.
    output=[]
    for p in result["proposals"]:
        times=np.asarray(p["times_s"],float)
        world=np.asarray(p["world_tcp_m"],float).copy()
        if world.shape!=(len(times),3) or not len(times):
            raise ValueError("Invalid preview waypoint samples")
        world[:,0]-=speed*times
        local=(world-wp[:3,3])@wp[:3,:3]*1000./factor
        xyz=local@display[:3,:3].T+display[:3,3]
        indices=np.array(p.get("sparse_indices",[]),int)
        indices=indices[(indices>=0)&(indices<len(xyz))]
        color=("#36d58a" if p.get("dynamic_preview_status")=="SPLINE_BOUNDS_PASSED"
               else "#55afff" if p.get("ik_status")=="IK_KNOTS_PASSED" else "#e3a94d")
        output.append(dict(points=xyz, controls=xyz[indices],color=color))
    return output
