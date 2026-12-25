"""Local, bounded axial IK for painting analysis. No ROS or robot execution.

Uses the *running* robot_description chain, not hardcoded robot dimensions.
Candidates preserve TCP position and spray axis; the caller must still validate
collision and Cartesian connectivity with MoveIt before accepting a stroke.
"""
import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp


def _vec(value, default):
    return np.array([float(x) for x in (value or default).split()])


class AxialIK:
    def __init__(self, urdf, base, tip, names):
        joints = {j.find("child").get("link"): j for j in ET.fromstring(urdf).findall("joint")}
        self.names = list(names)
        self.chain = []
        lo, hi = {}, {}
        link = tip
        while link != base:
            joint = joints.get(link)
            if joint is None:
                raise ValueError(f"No URDF chain from {base} to {tip}")
            name, kind = joint.get("name"), joint.get("type")
            origin = joint.find("origin")
            xyz = _vec(origin.get("xyz") if origin is not None else None, "0 0 0")
            rpy = _vec(origin.get("rpy") if origin is not None else None, "0 0 0")
            rotation = Rotation.from_euler("xyz", rpy).as_matrix()
            if kind == "fixed":
                index, axis = None, None
            elif kind == "revolute" and name in names:
                index = self.names.index(name)
                axis = _vec(joint.find("axis").get("xyz") if joint.find("axis") is not None else None, "1 0 0")
                axis /= np.linalg.norm(axis)
                limits = joint.find("limit")
                lo[name], hi[name] = float(limits.get("lower")), float(limits.get("upper"))
            else:
                raise ValueError(f"Unsupported joint in TCP chain: {name} ({kind})")
            self.chain.append((xyz, rotation, index, axis))
            link = joint.find("parent").get("link")
        self.chain.reverse()
        self.lower = np.array([lo[n] for n in names])
        self.upper = np.array([hi[n] for n in names])
        self.center = (self.lower + self.upper) / 2
        self.span = self.upper - self.lower

    def fk(self, q):
        p, r = np.zeros(3), np.eye(3)
        origins, axes = np.zeros((len(q), 3)), np.zeros((len(q), 3))
        for xyz, rotation, index, axis in self.chain:
            p = p + r @ xyz
            r = r @ rotation
            if index is not None:
                origins[index], axes[index] = p, r @ axis
                r = r @ Rotation.from_rotvec(axis * q[index]).as_matrix()
        return p, r, np.cross(axes, p - origins).T, np.cross(axes, r[:, 2]).T

    def solve(self, position, orientation, seed, *, regularization=0.0001):
        """Position + spray axis (5 independent constraints, 7 joint DOF)."""
        seed = np.clip(seed, self.lower + 1e-9, self.upper - 1e-9)
        direction = orientation[:, 2]
        weight = regularization
        # SciPy evaluates residual and analytic Jacobian at the same iterate.
        # Cache only that exact vector within this solve (not between targets).
        # The final FK acceptance below remains an independent calculation.
        last_q=None
        last_fk=None
        def evaluate(q):
            nonlocal last_q,last_fk
            if last_q is None or not np.array_equal(q,last_q):
                last_fk=self.fk(q)
                last_q=np.array(q,copy=True)
            return last_fk
        def residual(q):
            p, r, _, _ = evaluate(q)
            return np.r_[p-position, .25*(r[:, 2]-direction),
                         weight*(q-seed)/self.span]
        def jac(q):
            _, _, jp, ja = evaluate(q)
            return np.vstack([jp, .25*ja, np.diag(weight/self.span)])
        result = least_squares(residual, seed, jac=jac, bounds=(self.lower, self.upper),
                               max_nfev=80, ftol=1e-8, xtol=1e-8, gtol=1e-9)
        p, r, _, _ = self.fk(result.x)
        ep = float(np.linalg.norm(p-position))
        ea = float(np.linalg.norm(r[:, 2]-direction))
        roll = math.degrees(math.atan2((orientation.T@r)[1,0], (orientation.T@r)[0,0]))
        if ep > 1e-5 or ea > 1e-4:
            return None
        return result.x, roll, ep, ea

    def seeds(self, current, count):
        rng = np.random.default_rng(42)
        yield np.clip(current, self.lower, self.upper)
        yield self.center.copy()
        for seed in rng.uniform(self.lower, self.upper, size=(max(0, count-2), len(self.names))):
            yield seed

    def candidates(self, targets, current, *, count=24, roll_limit=180.,
                   jump_limit=math.radians(15), stop=lambda: None,
                   valid=lambda q: True, log=lambda msg: None):
        """Trace diverse continuous paths in either direction; preserve exact XYZ.
        Each accepted state is independently checked by the caller. Never bridge
        a dead end. Return complete paths only, ordered by max and total motion.
        """
        poses = [(np.array([t.x,t.y,t.z]),
                  Rotation.from_quat([t.qx,t.qy,t.qz,t.qw]).as_matrix()) for t in targets]
        paths = []
        # Preserve the original CPU search. CUDA may only propose additional
        # seeds if both CPU directions fail; the same CPU solve/valid checks
        # below must accept every proposal and every point on the path.
        from Compute_Backend import get_backend, axial_gpu_seeds
        backend = None
        for gpu_recovery in (False, True):
            if gpu_recovery:
                if paths:
                    break
                backend = get_backend()
                if backend.cp is None:
                    break
                log("Axial IK: attempting optional GPU seed recovery")
            for reverse in (False, True):
                ordered = poses[::-1] if reverse else poses
                initials = []
                seeds = self.seeds(current, count)
                if gpu_recovery:
                    seeds = axial_gpu_seeds(self, *ordered[0], list(seeds), backend, stop)
                for seed in seeds:
                    stop()
                    sol = self.solve(*ordered[0], seed)
                    if sol is None or abs(sol[1]) > roll_limit + 1e-6:
                        continue
                    if any(np.max(np.abs(sol[0]-s[0])) < .10 for s in initials):
                        continue
                    if valid(sol[0]):
                        initials.append(sol)
                log(f"Axial IK {'reverse' if reverse else 'forward'} seeds: {len(initials)}")
                farthest = 0
                for initial in initials:
                    path = [initial]
                    for p, r in ordered[1:]:
                        stop()
                        previous = path[-1][0]
                        sol = self.solve(p,r,previous)
                        if (sol is None or abs(sol[1]) > roll_limit + 1e-6
                                or np.max(np.abs(sol[0]-previous)) > jump_limit
                                or not valid(sol[0])):
                            break
                        path.append(sol)
                    farthest = max(farthest, len(path))
                    if len(path) == len(poses):
                        if reverse:
                            path.reverse()
                        paths.append(path)
                        if len(paths) >= 4:
                            break
                log(f"Axial IK {'reverse' if reverse else 'forward'}: longest={farthest}/{len(poses)}, complete={len(paths)}")
                if len(paths) >= 4:
                    break
        def score(path):
            jumps = np.diff(np.array([s[0] for s in path]), axis=0)
            return (float(np.max(np.abs(jumps))) if len(jumps) else 0.,
                    float(np.sum(jumps*jumps)))
        return sorted(paths, key=score)


    def checked_samples(self, targets, path, *, position_tol=0.0001,
                        orientation_tol=math.radians(0.1), stop=lambda: None,
                        sample_validator=None):
        """Sample each selected joint-space edge against the desired Cartesian
        line and slerped orientation. Return dense joint samples or None.
        This is sampled geometric validation, not continuous collision proof.
        """
        if len(targets) != len(path) or not targets:
            raise ValueError("Path/target count mismatch")
        positions = [np.array([t.x,t.y,t.z]) for t in targets]
        rotations = [Rotation.from_quat([t.qx,t.qy,t.qz,t.qw]) *
                     Rotation.from_rotvec([0,0,math.radians(s[1])])
                     for t,s in zip(targets,path)]
        p0,r0,_,_ = self.fk(path[0][0])
        if (np.linalg.norm(p0-positions[0]) > position_tol
                or (rotations[0].inv()*Rotation.from_matrix(r0)).magnitude() > orientation_tol
                or np.any(path[0][0]<self.lower) or np.any(path[0][0]>self.upper)):
            return None
        if sample_validator is not None and not sample_validator(0,0.,path[0][0],p0,r0):
            return None
        samples = [(0, 0., path[0][0])]
        for i in range(1,len(path)):
            a,b = path[i-1][0],path[i][0]
            steps = max(4, math.ceil(np.max(np.abs(b-a))/math.radians(.25)),
                        math.ceil(np.linalg.norm(positions[i]-positions[i-1])/.001))
            interpolate = Slerp([0.,1.], Rotation.concatenate(rotations[i-1:i+1]))
            for j in range(1,steps+1):
                stop()
                alpha = j/steps
                q = a + alpha*(b-a)
                p,r,_,_ = self.fk(q)
                desired = positions[i-1] + alpha*(positions[i]-positions[i-1])
                error = (interpolate(alpha).inv()*Rotation.from_matrix(r)).magnitude()
                if (np.linalg.norm(p-desired)>position_tol or error>orientation_tol
                        or np.any(q<self.lower) or np.any(q>self.upper)):
                    return None
                if sample_validator is not None and not sample_validator(i,alpha,q,p,r):
                    return None
                samples.append((i,alpha,q))
        return samples

    def checked_samples_with_pose(self, targets, path, *, sample_validator, stop=lambda:None):
        """Validate additional sample constraints using the same actual FK pose."""
        return self.checked_samples(targets,path,stop=stop,sample_validator=sample_validator)
