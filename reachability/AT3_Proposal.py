"""Untrusted GPU candidate admission into the existing complete AT3 pipeline."""
import math
import numpy as np
from scipy.spatial.transform import Rotation


def exact_path(model,targets,hints,jump,rolls=None,diagnostic=None):
    def reject(message):
        if diagnostic is not None:diagnostic.append(message)
        return None
    path=[]
    rolls=[0.]*len(targets) if rolls is None else rolls
    if len(rolls)!=len(targets):return reject("roll count mismatch")
    for t,roll in zip(targets,rolls):
        q=np.asarray(hints[str(t.row_index)],float)
        if q.shape!=(7,) or not np.isfinite(q).all() or np.any(q<model.lower) or np.any(q>model.upper):
            return reject(f"row {t.row_index}: invalid joint values or position limits")
        if path and np.max(np.abs(q-path[-1][0]))>jump:return reject(f"row {t.row_index}: joint jump exceeds limit")
        p,r,_,_=model.fk(q)
        ep=float(np.linalg.norm(p-[t.x,t.y,t.z]))
        desired=Rotation.from_quat([t.qx,t.qy,t.qz,t.qw])*Rotation.from_euler("z",roll,degrees=True)
        ea=float((desired.inv()*Rotation.from_matrix(r)).magnitude())
        if ep>.0001 or ea>math.radians(.1):return reject(f"row {t.row_index}: FK error {ep*1000:.6f} mm / {math.degrees(ea):.6f} deg")
        path.append((q,float(roll),ep,ea))
    return path


def try_proposal(node,current,targets,hints,rolls=None,advance=0.):
    old=getattr(node,"_fixed_x_timing_profile",None)
    accepted=False
    try:
        node.check_stop()
        if rolls is not None and any(not math.isfinite(r) or abs(r)>node.args.orientation_limit_deg for r in rolls):
            node.get_logger().info("[AT3 CUROBO] Proposal rejected: tool-roll bound")
            return None
        selected=targets
        if advance:
            bounds=getattr(node,"standoff_bounds",{})
            blocked=set(getattr(node,"fixed_x_internal_rows",set()))
            if (not math.isfinite(advance) or advance<0 or
                    any(t.row_index in blocked or advance>bounds.get(t.row_index,0.) for t in targets)):
                raise ValueError("Unapproved common axial advance")
            from Standoff_Search import shifted_targets
            selected=shifted_targets(targets,advance)
        diagnostic=[]
        path=exact_path(node.axial_model,selected,hints,node.MAX_CARTESIAN_JUMP_RAD,rolls,diagnostic)
        if path is None:
            node.get_logger().info(f"[AT3 CUROBO] Proposal rejected: {diagnostic}")
            return None
        # Original dense FK, live collision checks, approach and bridge, and
        # final MoveIt checks; then original controller retiming/preflight.
        result=node.sampled_axial_stroke(current,selected,path,source_knots=True)
        if not result:
            node.get_logger().info("[AT3 CUROBO] Proposal rejected: original sampled Cartesian/collision/approach checks")
            return None
        if advance:result=(*result[:3],"STANDOFF_AXIAL_GRAPH_SAMPLED_COMPLETE",selected)
        result,method,error=node.fixed_x_preflight(current,targets,result,result[3])
        if not result or error:
            node.get_logger().info(f"[AT3 CUROBO] Proposal rejected: original dynamic preflight: {error}")
            return None
        from Painting_Plan import capture_section
        capture_section(node,targets,result,1,method)
        node.check_stop()
        accepted=True
        node.get_logger().info("[AT3 CUROBO] Proposal passed original full preflight")
        return result,method
    except (ValueError,TypeError,KeyError,IndexError,RuntimeError,ArithmeticError) as exc:
        node.get_logger().info(f"[AT3 CUROBO] Proposal rejected: {exc}")
        return None
    finally:
        if not accepted:node._fixed_x_timing_profile=old
