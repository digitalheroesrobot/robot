"""Workload-aware proposal scheduling, independent of acceptance/safety policy."""
from dataclasses import dataclass
import math
import time
import numpy as np
from scipy.spatial.transform import Rotation
from Waypoint_Alternatives import solve_replacement,pose_geometry,valid_replacement,axial_roll_deg

@dataclass(frozen=True)
class Decision:
    order:tuple
    reason:str
    cpu_budget_s:float


def decide_surface(context,diagnostics=None,*,mode="auto",gpu_available=True):
    n=len(context["hits"]);anchors=len(context["anchors"]);unknown=n-anchors
    # Calibration from the two synthetic benchmarks, intentionally bounded
    # and independent of collision, velocity or geometric acceptance limits.
    budget=min(2.,max(.25,.18+.009*unknown))
    if mode=="cpu" or not gpu_available:
        return Decision(("CPU",),"GPU disabled or unavailable",budget)
    if mode=="gpu":
        return Decision(("GPU","CPU"),"explicit GPU preference; CPU fallback retained",budget)
    if anchors and unknown<=8:
        return Decision(("CPU","GPU"),f"small anchored gap ({unknown} unknown of {n})",budget)
    if diagnostics:
        report=next((d for d in diagnostics if d.get("roll")=="adaptive"),diagnostics[-1])
        coverage=float(report.get("ik_rows",0))/max(n,1)
        prefix=float(report.get("longest_prefix",0))/max(n,1)
        if coverage<.55 or (coverage<.75 and prefix<.25):
            return Decision(("GPU","CPU"),f"hard IK graph: coverage={coverage:.1%}, prefix={prefix:.1%}",budget)
    hits=np.asarray(context["hits"],float)
    r=np.asarray(context["orientations"],float)
    if n>1:
        step=np.linalg.norm(np.diff(hits,axis=0),axis=1)
        swing=Rotation.from_matrix(r[:-1].transpose(0,2,1)@r[1:]).magnitude()
        # These are workload heuristics, never geometric rejection criteria.
        if np.max(step)>.04 or np.max(swing)>math.radians(30):
            return Decision(("GPU","CPU"),"large adjacent surface/pose changes",budget)
    if unknown>160:
        return Decision(("GPU","CPU"),f"large surface search ({unknown} unanchored rows)",budget)
    return Decision(("CPU","GPU"),f"bounded local surface trace ({unknown} unanchored rows)",budget)


def dispatch_surface(decision,cpu,gpu,log=lambda _:None):
    """Callbacks must perform full original admission; only certified results win."""
    attempts=[]
    for name in decision.order:
        began=time.perf_counter()
        result=(cpu if name=="CPU" else gpu)()
        attempts.append(name)
        log(f"[COMPUTE DISPATCH] surface {name}: {time.perf_counter()-began:.3f}s; "
            f"{'PASSED FULL ADMISSION' if result is not None else 'no admitted proposal'}")
        if result is not None:return result,name,attempts
    return None,None,attempts


def local_surface_candidate(node,targets,context,start,budget_s):
    """Cheap continuation with original constrained IK, no new acceptance rule.

    A time-limited first hypothesis, not a replacement for the original
    recovery hierarchy. Fixed anchors are copied without modification.
    """
    deadline=time.monotonic()+budget_s
    fixed={int(i):a for i,a in context["anchors"].items()}
    count=len(targets)
    # When a suffix is anchored, trace backward from it.
    reverse=bool(fixed and min(fixed)>count-1-max(fixed))
    order=range(count-1,-1,-1) if reverse else range(count)
    selected=[None]*count;previous=None
    seed=np.asarray(start,float)
    try:
        for i in order:
            node.check_stop()
            if time.monotonic()>=deadline:return None
            anchor=fixed.get(i)
            if anchor is not None:
                q=np.asarray(anchor["joints"],float);d=float(anchor["distance"])
            else:
                t=targets[i];constraint=node.alternative_constraints[t.row_index]
                # A small known gap can often be filled by an interpolated
                # anchor seed. Check its actual original surface before use.
                left=max((j for j in fixed if j<i),default=None)
                right=min((j for j in fixed if j>i),default=None)
                interpolated=False
                if left is not None and right is not None:
                    a=(i-left)/(right-left)
                    q=(1-a)*np.asarray(fixed[left]["joints"])+a*np.asarray(fixed[right]["joints"])
                    d=(1-a)*fixed[left]["distance"]+a*fixed[right]["distance"]
                    hit,r=pose_geometry(t,constraint)
                    check=valid_replacement(node.axial_model,q,d,hit,r,constraint,context["tilt_deg"])
                    interpolated=(check is not None and
                                  abs(axial_roll_deg(r,check[1]))<=node.args.orientation_limit_deg+1e-6)
                if not interpolated:
                    result=solve_replacement(node.axial_model,t,constraint,
                        seed if previous is None else previous,previous=previous,
                        delta_limit=None if previous is None else node.MAX_CARTESIAN_JUMP_RAD,
                        tilt_deg=context["tilt_deg"],stop=node.check_stop,deadline=deadline)
                    if result is None:return None
                    _,q,d,_,_=result
            if previous is not None and np.max(np.abs(q-previous))>node.MAX_CARTESIAN_JUMP_RAD:return None
            selected[i]=(np.asarray(q,float).tolist(),float(d));previous=np.asarray(q,float)
    except TimeoutError:
        return None
    return dict(joints=[q for q,d in selected],distances=[d for q,d in selected],
                method="CPU_LOCAL_SURFACE")
