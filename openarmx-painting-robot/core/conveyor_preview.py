"""Read-only, time-synchronized conveyor waypoint visualization (no execution)."""
from dataclasses import dataclass
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

FIELDS = ("t", "x", "y", "z", "qx", "qy", "qz", "qw", "group_id")
POSE_FIELDS = FIELDS[1:8]


def rigid_transform(value):
    transform = np.asarray(value, dtype=float)
    if (transform.shape != (4, 4) or not np.all(np.isfinite(transform))
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(transform[:3,:3].T @ transform[:3,:3], np.eye(3), atol=1e-7, rtol=0)
            or not np.isclose(np.linalg.det(transform[:3,:3]), 1., atol=1e-7, rtol=0)):
        raise ValueError("Invalid rigid coordinate transform.")
    return transform.copy()


@dataclass(frozen=True)
class PreviewGroup:
    group_id: str
    times: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray
    row_indices: tuple


@dataclass(frozen=True)
class PreviewFrame:
    time_s: float
    product_x_m: float
    phase: str
    group_id: str | None = None
    position_robot_m: np.ndarray | None = None
    quaternion_robot: np.ndarray | None = None
    waypoint_index: int | None = None


@dataclass(frozen=True)
class ConveyorPreview:
    robot: str
    entry_x_m: float
    reference_x_m: float
    speed_m_s: float
    groups: tuple
    frame_context: dict | None

    @property
    def end_s(self):
        return float(self.groups[-1].times[-1])

    @property
    def waypoint_times(self):
        return np.concatenate([g.times for g in self.groups])

    def sample(self, time_s):
        """Use the original entry clock; never invent TCP poses during transfers."""
        t = float(time_s)
        if not np.isfinite(t) or t < 0 or t > self.end_s + 1e-8:
            raise ValueError("Preview time outside the scheduled range.")
        t = min(t, self.end_s)
        x = self.entry_x_m + self.speed_m_s*t
        for g in self.groups:
            if t < g.times[0]-1e-9:
                return PreviewFrame(t, x, "WAITING FOR START" if g is self.groups[0] else "SPRAY OFF / TRANSFER NOT VALIDATED")
            if t <= g.times[-1]+1e-9:
                i = int(np.searchsorted(g.times,t,side="left"))
                i = min(i,len(g.times)-1)
                if abs(t-g.times[i]) <= 1e-9:
                    return PreviewFrame(t,x,"PAINTING WAYPOINT",g.group_id,
                        g.positions[i].copy(),g.quaternions[i].copy(),g.row_indices[i])
                a = i-1
                if a < 0:
                    return PreviewFrame(t,x,"PAINTING WAYPOINT",g.group_id,
                        g.positions[0].copy(),g.quaternions[0].copy(),g.row_indices[0])
                u = (t-g.times[a])/(g.times[i]-g.times[a])
                p = (1-u)*g.positions[a]+u*g.positions[i]
                q = Slerp([0.,1.],Rotation.from_quat(g.quaternions[[a,i]]))([u]).as_quat()[0]
                return PreviewFrame(t,x,"PAINTING / DISPLAY INTERPOLATION",g.group_id,p,q)
        return PreviewFrame(t,x,"FINISHED")

    def resolve_frames(self, robot, world_robot, world_product, *, allow_legacy=False):
        """Check saved analysis frames. Current product X may differ; Y/Z/RPY may not."""
        if str(robot).lower() != self.robot:
            raise ValueError(f"Preview belongs to {self.robot.upper()}, not the selected robot.")
        wr, wp = rigid_transform(world_robot), rigid_transform(world_product)
        wp[0,3] = self.reference_x_m
        if self.frame_context is None:
            if not allow_legacy:
                raise ValueError("Older preview has no saved frame snapshot; confirm unchanged robot and product orientation/Y/Z.")
            return wr, wp
        saved_wr = rigid_transform(self.frame_context["world_robot"])
        saved_wp = rigid_transform(self.frame_context["world_product_reference"])
        if not np.allclose(wr,saved_wr,atol=1e-7,rtol=0):
            raise ValueError("Robot installation pose differs from the saved analysis.")
        if not np.allclose(wp,saved_wp,atol=1e-7,rtol=0):
            raise ValueError("Product Y/Z or orientation differs from the saved analysis.")
        return saved_wr, saved_wp

    def product_pose(self, reference, time_s):
        matrix = rigid_transform(reference)
        matrix[0,3] = self.sample(time_s).product_x_m
        return matrix


def points_to_world(points, world_robot):
    matrix = rigid_transform(world_robot)
    return np.asarray(points,dtype=float) @ matrix[:3,:3].T + matrix[:3,3]


def load_preview(path):
    """Require and cross-check the original CSV against its analysis sidecar."""
    path = Path(path)
    sidecar = Path(str(path)+".analysis.json")
    if not sidecar.is_file():
        raise FileNotFoundError("Matching .analysis.json not found. Export a timed conveyor preview, not the static route CSV.")
    with sidecar.open(encoding="utf-8") as stream:
        audit = json.load(stream)
    if (audit.get("status") != "TIMED_KINEMATIC_PREVIEW" or audit.get("analysis_only") is not True
            or audit.get("failures") or audit.get("collision_status") != "MOVING_SCENE_NOT_VALIDATED"):
        raise ValueError("Not a complete analysis-only conveyor preview.")
    robot = str(audit["robot"]).lower()
    if robot not in ("robot1","robot2","robot3"):
        raise ValueError("Unknown preview robot.")
    entry, reference, speed = (float(audit[k]) for k in
        ("entry_world_x_m","reference_world_x_m","conveyor_speed_mm_s"))
    if not np.all(np.isfinite([entry,reference,speed])) or speed != 30.:
        raise ValueError("Invalid 30 mm/s preview parameters.")
    with path.open(newline="",encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Expected original nine-column pose CSV.")
        rows = list(reader)
    groups, seen, cursor, prev_time = [], set(), 0, -1.
    for group in audit["groups"]:
        gid = str(group["group_id"])
        times = np.asarray(group["times_s"],dtype=float)
        xs = np.asarray(group["world_x_m"],dtype=float)
        indices = tuple(int(i) for i in group["row_indices"])
        targets = group["targets"]
        n = len(indices)
        if (not n or times.shape != (n,) or xs.shape != (n,) or len(targets)!=n
                or len(set(indices))!=n or seen.intersection(indices)
                or not np.all(np.isfinite(times)) or times[0]<0 or times[0]<=prev_time
                or np.any(np.diff(times)<=0) or not np.all(np.isfinite(xs))
                or not np.allclose(xs,entry+times*speed/1000.,atol=1e-8,rtol=0)):
            raise ValueError("Invalid group timing, coverage or conveyor position.")
        poses=np.asarray([[float(target[k]) for k in POSE_FIELDS] for target in targets])
        csv_rows=rows[cursor:cursor+n]
        if len(csv_rows)!=n or any(row["group_id"]!=gid for row in csv_rows):
            raise ValueError("CSV group IDs differ from the audit.")
        csv_times=np.asarray([float(row["t"]) for row in csv_rows])
        csv_poses=np.asarray([[float(row[k]) for k in POSE_FIELDS] for row in csv_rows])
        if (not np.all(np.isfinite(poses)) or not np.allclose(csv_times,times,atol=1e-9,rtol=0)
                or not np.allclose(csv_poses,poses,atol=1e-9,rtol=0)
                or not np.allclose(np.linalg.norm(poses[:,3:7],axis=1),1.,atol=1e-8,rtol=0)):
            raise ValueError("CSV poses or times differ from the audit.")
        groups.append(PreviewGroup(gid,times,poses[:,:3],poses[:,3:7],indices))
        cursor+=n; seen.update(indices); prev_time=float(times[-1])
    if not groups or cursor!=len(rows) or seen!=set(range(1,int(audit["input_count"])+1)):
        raise ValueError("Incomplete CSV or audit waypoint coverage.")
    context=audit.get("frame_context")
    if context is not None:
        rigid_transform(context["world_robot"])
        wp=rigid_transform(context["world_product_reference"])
        if not np.isclose(wp[0,3],reference,atol=1e-8,rtol=0):
            raise ValueError("Saved reference transform disagrees with reference World X.")
    return ConveyorPreview(robot,entry,reference,speed/1000.,tuple(groups),context)
