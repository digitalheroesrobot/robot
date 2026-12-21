"""Independent admission of untrusted GPU surface proposals using original AT2."""
from dataclasses import replace
import math
import numpy as np
from scipy.spatial.transform import Rotation
from Waypoint_Alternatives import (pose_geometry, valid_replacement, axial_roll_deg,
                                  validate_alternative_path, MAX_FIXED_X_TILT_DEG)


def surface_context(node,targets,anchors=None):
    constraints=getattr(node,"alternative_constraints",None)
    if not isinstance(constraints,dict) or not targets or not all(t.row_index in constraints for t in targets):
        return None
    # Internal bore / hole frozen-pose policy remains unchanged.
    blocked=set(getattr(node,"fixed_x_internal_rows",set()))|set(getattr(node,"fixed_x_hole_rows",set()))
    if any(t.row_index in blocked or constraints[t.row_index].source=="INTERNAL_BORE_SURFACE" for t in targets):
        return None
    limit=float(node.args.fixed_x_max_tilt_deg)
    if not math.isfinite(limit) or not 0<=limit<=MAX_FIXED_X_TILT_DEG:raise ValueError("Invalid approved tilt")
    hits=[];bounds=[];rotations=[];fixed={}
    for i,t in enumerate(targets):
        c=constraints[t.row_index]
        h,r=pose_geometry(t,c)
        hits.append(h.tolist());rotations.append(r.tolist());bounds.append([c.minimum_m,c.maximum_m])
        if anchors and t.row_index in anchors:
            pose,q,d,*_=anchors[t.row_index]
            q=np.asarray(q,float);d=float(d)
            check=valid_replacement(node.axial_model,q,d,h,r,c,limit)
            if check is None:raise ValueError("Invalid original neighbor anchor")
            roll=axial_roll_deg(r,check[1])
            if abs(roll)>node.args.orientation_limit_deg+1e-6:raise ValueError("Anchor roll exceeds bound")
            fixed[str(i)]=dict(joints=q.tolist(),distance=d,roll=roll)
    return dict(hits=hits,orientations=rotations,bounds=bounds,tilt_deg=limit,anchors=fixed)


def selected_surface(node,targets,proposal,context):
    """No GPU-generated pose or success flag is trusted."""
    constraints=node.alternative_constraints;model=node.axial_model
    q=np.asarray(proposal["joints"],float);d=np.asarray(proposal["distances"],float)
    if (q.shape!=(len(targets),7) or d.shape!=(len(targets),) or not np.isfinite(q).all()
            or not np.isfinite(d).all() or np.any(q<model.lower) or np.any(q>model.upper)
            or np.any(np.abs(np.diff(q,axis=0))>node.MAX_CARTESIAN_JUMP_RAD)):
        raise ValueError("GPU surface path count, joint bounds or continuity failed")
    result=[]
    for i,t in enumerate(targets):
        node.check_stop()
        c=constraints[t.row_index];hit,r=pose_geometry(t,c)
        fixed=context["anchors"].get(str(i))
        if fixed is not None and (np.max(np.abs(q[i]-fixed["joints"]))>1e-10 or abs(d[i]-fixed["distance"])>1e-10):
            raise ValueError(f"Row {t.row_index}: neighbor anchor changed")
        checked=valid_replacement(model,q[i],float(d[i]),hit,r,c,context["tilt_deg"])
        if checked is None:raise ValueError(f"Row {t.row_index}: original hit, distance or tilt failed")
        p,actual,error,tilt=checked
        if abs(axial_roll_deg(r,actual))>node.args.orientation_limit_deg+1e-6:
            raise ValueError(f"Row {t.row_index}: original tool-roll limit")
        quat=Rotation.from_matrix(actual).as_quat()
        pose=replace(t,x=float(p[0]),y=float(p[1]),z=float(p[2]),
                    qx=float(quat[0]),qy=float(quat[1]),qz=float(quat[2]),qw=float(quat[3]))
        result.append((pose,q[i],float(d[i]),error,tilt))
    if not validate_alternative_path(model,targets,constraints,result,node.check_stop,
                                     tilt_deg=context["tilt_deg"]):
        raise ValueError("Original dense selected TCP / surface-hit corridor rejected")
    return result


def try_surface_proposal(node,current,targets,proposal,context,*,allow_dynamic_recovery=False):
    old=getattr(node,"_fixed_x_timing_profile",None);accepted=False
    try:
        selected=selected_surface(node,targets,proposal,context)
        poses=[v[0] for v in selected]
        path=[(v[1],0.,v[3],0.) for v in selected]
        result=node.sampled_axial_stroke(current,poses,path,source_knots=True)
        if not result:raise ValueError("Original dense scene/approach rejected")
        # Use the original strict surface-retimed sample validator on the
        # spray-on path and retain the original source-to-selected mapping.
        method="ENDPOINT_REVERSE_COMPLETE" if context["anchors"] else "DYNAMIC_ALTERNATE_COMPLETE"
        result=(*result[:3],method,poses)
        geometry=result
        result,method,error=node.fixed_x_preflight(current,targets,result,method)
        if (not result or error) and allow_dynamic_recovery and not context["anchors"]:
            # Use the original coupled numerical/retiming recovery, seeded by
            # the GPU-generated geometry; never move fixed neighbor anchors.
            result,method,error=node.fixed_x_dynamics(current,targets,geometry,geometry[3])
        if not result or error:raise ValueError(f"Original dynamic preflight: {error}")
        from Painting_Plan import capture_section
        capture_section(node,targets,result,1,method)
        node.check_stop();accepted=True
        return result,method
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError,RuntimeError) as exc:
        node.get_logger().info(f"[CUROBO SURFACE] Proposal rejected: {exc}")
        return None
    finally:
        if not accepted:node._fixed_x_timing_profile=old
