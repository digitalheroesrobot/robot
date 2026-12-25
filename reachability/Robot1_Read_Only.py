"""Shared read-only Robot 1 model requests and bounded axial IK predictor."""
import math
import numpy as np

JOINTS = [f"openarmx_left_joint{i}" for i in range(1, 8)]
BASE = "openarmx_body_link0"
TIP = "openarmx_left_hand_tcp"

def fast_axial_solve(model, position, orientation, seed, check):
    """Bounded warm-start predictor; never relax the existing IK tolerances.

    A bounded damped Newton step avoids launching a full least-squares solve
    for every small neighboring TCP displacement. Fall back to the original
    solver when the predictor cannot meet the original pose tolerances.
    """
    if not hasattr(model,"fk"):
        return None
    q=np.clip(np.asarray(seed,dtype=float),model.lower,model.upper)
    axis=orientation[:,2]
    for _ in range(8):
        check()
        p,r,jp,ja=model.fk(q)
        delta_p=position-p
        delta_a=axis-r[:,2]
        ep=float(np.linalg.norm(delta_p))
        ea=float(np.linalg.norm(delta_a))
        if ep<=1e-5 and ea<=1e-4:
            roll=math.degrees(math.atan2((orientation.T@r)[1,0],(orientation.T@r)[0,0]))
            return q.copy(),roll,ep,ea
        J=np.vstack((jp,.25*ja))
        residual=np.r_[delta_p,.25*delta_a]
        # Damp the inverse near singular configurations and clip to joint
        # bounds. The final FK check, not the predictor, establishes accuracy.
        try:
            dq=J.T @ np.linalg.solve(J@J.T + 1e-8*np.eye(6),residual)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(dq)):
            return None
        largest=float(np.max(np.abs(dq)))
        if largest>.15: dq*=.15/largest
        proposal=np.clip(q+dq,model.lower,model.upper)
        if np.max(np.abs(proposal-q))<1e-10:
            return None
        q=proposal
    return None


def read_ros_service(client, request, spin, *, name, stage,
                     timeouts=(10.,20.,30.), discovery_timeout=10.,
                     log=lambda message: print(message,flush=True)):
    """Bounded retry for read-only ROS requests. No stale or fallback values."""
    last_error="no response"
    for attempt,timeout in enumerate(timeouts,1):
        log(f"[WORKSPACE] {stage}: {name}, attempt {attempt}/{len(timeouts)}, timeout {timeout:g}s")
        if not client.wait_for_service(timeout_sec=discovery_timeout):
            last_error="service unavailable"
            log(f"[WORKSPACE] {stage}: {last_error}")
            continue
        future=None
        try:
            future=client.call_async(request)
            spin(future,timeout_sec=timeout)
            if not future.done():
                last_error=f"no response within {timeout:g}s"
            elif future.exception() is not None:
                last_error=f"service exception: {future.exception()}"
            else:
                response=future.result()
                if response is not None:
                    log(f"[WORKSPACE] {stage}: received")
                    return response
                last_error="empty service response"
        except (RuntimeError,TimeoutError) as exc:
            last_error=str(exc)
        finally:
            if future is not None and not future.done():
                # Do not accumulate pending requests when a slow server
                # later replies to a previous attempt.
                try:
                    client.remove_pending_request(future)
                except (AttributeError,KeyError):
                    pass
                future.cancel()
        log(f"[WORKSPACE] {stage}: {last_error}; retrying" if attempt<len(timeouts)
            else f"[WORKSPACE] {stage}: {last_error}")
    raise RuntimeError(f"{stage} failed: {name}: {last_error} after {len(timeouts)} attempts. "
                       "Check that MoveIt is running, idle and responding to ROS 2 service calls. "
                       "No analysis result was generated.")

