#!/usr/bin/env python3

import math
import time
import sqlite3
from pathlib import Path

import numpy as np
import rclpy

from rclpy.node import Node
from rcl_interfaces.srv import GetParameters

from sensor_msgs.msg import JointState

from moveit_msgs.srv import (
    GetPositionFK,
    GetPositionIK,
    GetStateValidity,
)

from moveit_msgs.msg import RobotState

from geometry_msgs.msg import Quaternion
from rclpy.duration import Duration

ROOT = Path.home() / "openarmx_ws" / "reachability_system"

DB_FILE = (
    ROOT / "database" / "reachability_2stage.db"
)

BASE_FRAME = "world"

ARMS = {
    "left": {
        "group": "left_arm",
        "link": "openarmx_left_hand_tcp",
        "joints": [
            f"openarmx_left_joint{i}"
            for i in range(1, 8)
        ],
    },

    "right": {
        "group": "right_arm",
        "link": "openarmx_right_hand_tcp",
        "joints": [
            f"openarmx_right_joint{i}"
            for i in range(1, 8)
        ],
    },
}


# Position-only numerical IK settings

POSITION_TOLERANCE = 0.002

JACOBIAN_EPSILON = 0.0001

DAMPING = 0.03

MAX_POSITION_ITERATIONS = 100

MAX_JOINT_STEP = 0.15


# Orientation IK settings

IK_TIMEOUT = 0.1

ORIENTATION_ATTEMPTS = 10

DUPLICATE_TOLERANCE = 1e-4

COMMIT_INTERVAL = 50


# =========================================================
# QUATERNION CONVERSION
# =========================================================

def quaternion_from_rpy(roll, pitch, yaw):

    cr = math.cos(roll / 2)
    sr = math.sin(roll / 2)

    cp = math.cos(pitch / 2)
    sp = math.sin(pitch / 2)

    cy = math.cos(yaw / 2)
    sy = math.sin(yaw / 2)

    q = Quaternion()

    q.w = cr * cp * cy + sr * sp * sy

    q.x = sr * cp * cy - cr * sp * sy

    q.y = cr * sp * cy + sr * cp * sy

    q.z = cr * cp * sy - sr * sp * cy

    return q


# =========================================================
# DATABASE BUILDER NODE
# =========================================================

class DatabaseBuilder(Node):

    def __init__(self):

        super().__init__(
            "openarmx_workspace_database_builder"
        )

        # Forward kinematics

        self.fk_client = self.create_client(
            GetPositionFK,
            "/compute_fk"
        )

        # Inverse kinematics

        self.ik_client = self.create_client(
            GetPositionIK,
            "/compute_ik"
        )

        # Collision checking

        self.valid_client = self.create_client(
            GetStateValidity,
            "/check_state_validity"
        )

        # MoveIt joint limits

        self.parameter_client = self.create_client(
            GetParameters,
            "/move_group/get_parameters"
        )

        self.current_joint_state = None

        self.create_subscription(
            JointState,
            "/joint_states",
            self.joint_callback,
            10
        )

    # =====================================================
    # SERVICE CALL
    # =====================================================

    def call_service(self, client, request):

        future = client.call_async(request)

        rclpy.spin_until_future_complete(
            self,
            future
        )

        if not future.done():
            return None

        try:

            return future.result()

        except Exception as exc:

            self.get_logger().error(str(exc))

            return None

    # =====================================================
    # WAIT FOR SERVICES
    # =====================================================

    def wait_services(self):

        services = [

            (self.fk_client, "/compute_fk"),

            (self.ik_client, "/compute_ik"),

            (
                self.valid_client,
                "/check_state_validity"
            ),

            (
                self.parameter_client,
                "/move_group/get_parameters"
            ),
        ]

        for client, name in services:

            self.get_logger().info(
                f"Waiting for {name}"
            )

            if not client.wait_for_service(
                timeout_sec=10
            ):

                raise RuntimeError(
                    f"Service unavailable: {name}"
                )

    # =====================================================
    # JOINT STATE
    # =====================================================

    def joint_callback(self, msg):

        self.current_joint_state = msg

    def wait_joint_states(self):

        self.get_logger().info(
            "Waiting for /joint_states"
        )

        while (
            rclpy.ok()
            and self.current_joint_state is None
        ):

            rclpy.spin_once(
                self,
                timeout_sec=0.2
            )

        if self.current_joint_state is None:

            raise RuntimeError(
                "No joint states received"
            )

        return self.current_joint_state

    # =====================================================
    # JOINT LIMITS
    # =====================================================

    def get_limits(self, joints):

        names = []

        for joint in joints:

            names.extend([

                f"robot_description_planning.joint_limits.{joint}.min_position",

                f"robot_description_planning.joint_limits.{joint}.max_position",

            ])

        request = GetParameters.Request()

        request.names = names

        result = self.call_service(
            self.parameter_client,
            request
        )

        if result is None:

            raise RuntimeError(
                "Cannot read joint limits"
            )

        limits = {}

        for i, joint in enumerate(joints):

            low = result.values[2 * i]

            high = result.values[2 * i + 1]

            if low.type == 0 or high.type == 0:

                raise RuntimeError(
                    f"Missing joint limits: {joint}"
                )

            limits[joint] = (

                low.double_value,

                high.double_value

            )

            if limits[joint][0] >= limits[joint][1]:

                raise RuntimeError(
                    f"Invalid limits: {joint}"
                )

        return limits

    # =====================================================
    # MAKE ROBOT STATE
    # =====================================================

    def make_robot_state(
        self,
        current,
        joints,
        values
    ):

        state = RobotState()

        state.joint_state.name = list(
            current.name
        )

        state.joint_state.position = list(
            current.position
        )

        positions = dict(
            zip(
                current.name,
                current.position
            )
        )

        for joint, value in zip(joints, values):

            if joint not in positions:

                raise RuntimeError(
                    f"Missing joint: {joint}"
                )

            positions[joint] = float(value)

        state.joint_state.position = [

            positions[name]

            for name in current.name

        ]

        state.is_diff = False

        return state

    # =====================================================
    # FORWARD KINEMATICS
    # =====================================================

    def compute_fk(
        self,
        robot_state,
        link
    ):

        request = GetPositionFK.Request()

        request.header.frame_id = BASE_FRAME

        request.fk_link_names = [link]

        request.robot_state = robot_state

        result = self.call_service(
            self.fk_client,
            request
        )

        if result is None:
            return None

        if result.error_code.val != 1:
            return None

        if not result.pose_stamped:
            return None

        return result.pose_stamped[0].pose

    # =====================================================
    # COLLISION CHECK
    # =====================================================

    def check_validity(
        self,
        robot_state,
        group
    ):

        request = GetStateValidity.Request()

        request.robot_state = robot_state

        request.group_name = group

        result = self.call_service(
            self.valid_client,
            request
        )

        return (

            result is not None

            and result.valid

        )

    # =====================================================
    # ORIENTATION IK
    # =====================================================

    def compute_ik(
        self,
        seed_state,
        group,
        link,
        position,
        orientation
    ):

        request = GetPositionIK.Request()

        ik = request.ik_request

        ik.group_name = group

        ik.ik_link_name = link

        ik.pose_stamped.header.frame_id = BASE_FRAME

        ik.pose_stamped.pose.position.x = position[0]

        ik.pose_stamped.pose.position.y = position[1]

        ik.pose_stamped.pose.position.z = position[2]

        ik.pose_stamped.pose.orientation = orientation

        ik.robot_state = seed_state

        ik.avoid_collisions = False

        ik.timeout.sec = int(IK_TIMEOUT)

        ik.timeout.nanosec = int(
            (IK_TIMEOUT % 1.0) * 1e9
        )

        result = self.call_service(
            self.ik_client,
            request
        )

        if result is None:
            return None

        if result.error_code.val != 1:
            return None

        return result.solution

    # =====================================================
    # AXIS GENERATION
    # =====================================================

    def generate_axis(
        self,
        low,
        high,
        step
    ):

        if step <= 0 or low > high:

            raise ValueError(
                "Invalid axis range or interval"
            )

        count = int(
            math.floor(
                (high - low) / step + 1e-10
            )
        ) + 1

        return [
            low + i * step
            for i in range(count)
        ]
    # =====================================================
    # POSITION-ONLY IK
    # =====================================================

    def solve_position_only(
        self,
        current,
        joints,
        limits,
        group,
        link,
        target,
        attempts
    ):

        current_map = dict(
            zip(
                current.name,
                current.position
            )
        )

        current_values = np.array([
            current_map[j]
            for j in joints
        ], dtype=float)

        lower = np.array([
            limits[j][0]
            for j in joints
        ])

        upper = np.array([
            limits[j][1]
            for j in joints
        ])

        target = np.array(
            target,
            dtype=float
        )

        for attempt in range(attempts):

            # ---------------------------------------------
            # Initial joint values
            # ---------------------------------------------

            if attempt == 0:

                q = current_values.copy()

            elif attempt == 1:

                q = (lower + upper) / 2.0

            else:

                q = np.random.uniform(
                    lower,
                    upper
                )

            # ---------------------------------------------
            # Iterative position IK
            # ---------------------------------------------

            for iteration in range(
                MAX_POSITION_ITERATIONS
            ):

                state = self.make_robot_state(
                    current,
                    joints,
                    q
                )

                pose = self.compute_fk(
                    state,
                    link
                )

                if pose is None:
                    break

                p = np.array([

                    pose.position.x,

                    pose.position.y,

                    pose.position.z

                ])

                error = target - p

                error_norm = np.linalg.norm(
                    error
                )

                # -----------------------------------------
                # Position reached
                # -----------------------------------------

                if error_norm <= POSITION_TOLERANCE:

                    if self.check_validity(
                        state,
                        group
                    ):

                        return True

                    break

                # -----------------------------------------
                # Numerical Jacobian
                # -----------------------------------------

                J = np.zeros(
                    (3, len(joints))
                )

                jacobian_failed = False

                for n in range(len(joints)):

                    q_test = q.copy()

                    if (
                        q[n] + JACOBIAN_EPSILON
                        <= upper[n]
                    ):

                        q_test[n] += JACOBIAN_EPSILON

                        denominator = JACOBIAN_EPSILON

                    elif (
                        q[n] - JACOBIAN_EPSILON
                        >= lower[n]
                    ):

                        q_test[n] -= JACOBIAN_EPSILON

                        denominator = -JACOBIAN_EPSILON

                    else:

                        jacobian_failed = True
                        break

                    test_state = self.make_robot_state(
                        current,
                        joints,
                        q_test
                    )

                    test_pose = self.compute_fk(
                        test_state,
                        link
                    )

                    if test_pose is None:

                        jacobian_failed = True
                        break

                    p_test = np.array([

                        test_pose.position.x,

                        test_pose.position.y,

                        test_pose.position.z

                    ])

                    J[:, n] = (
                        p_test - p
                    ) / denominator

                if jacobian_failed:
                    break

                # -----------------------------------------
                # Damped Least Squares
                # -----------------------------------------

                try:

                    dq = J.T @ np.linalg.solve(

                        J @ J.T
                        + (DAMPING ** 2) * np.eye(3),

                        error

                    )

                except np.linalg.LinAlgError:

                    break

                # -----------------------------------------
                # Limit joint movement
                # -----------------------------------------

                dq = np.clip(
                    dq,
                    -MAX_JOINT_STEP,
                    MAX_JOINT_STEP
                )

                q = np.clip(
                    q + dq,
                    lower,
                    upper
                )

        return False

    # =====================================================
    # POSITION REACHABILITY TEST
    # =====================================================

    def test_position_reachability(
        self,
        current,
        joints,
        limits,
        group,
        link,
        x,
        y,
        z,
        attempts
    ):

        return self.solve_position_only(

            current,

            joints,

            limits,

            group,

            link,

            (x, y, z),

            attempts

        )
    # =====================================================
    # DATABASE CREATION
    # =====================================================

    def create_database(self):

        DB_FILE.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        conn = sqlite3.connect(
            str(DB_FILE)
        )

        conn.execute("PRAGMA foreign_keys = ON")

        # ---------------------------------------------
        # Sampling configuration
        # ---------------------------------------------

        conn.execute("""
        CREATE TABLE IF NOT EXISTS sampling_config (

            arm TEXT PRIMARY KEY,

            config TEXT NOT NULL

        )
        """)

        # ---------------------------------------------
        # XYZ positions
        # ---------------------------------------------

        conn.execute("""
        CREATE TABLE IF NOT EXISTS workspace_positions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            arm TEXT NOT NULL,

            grid_i INTEGER NOT NULL,

            grid_j INTEGER NOT NULL,

            grid_k INTEGER NOT NULL,

            x REAL NOT NULL,

            y REAL NOT NULL,

            z REAL NOT NULL,

            reachable INTEGER NOT NULL DEFAULT 0,

            completed INTEGER NOT NULL DEFAULT 0,

            UNIQUE (
                arm,
                grid_i,
                grid_j,
                grid_k
            )

        )
        """)

        # ---------------------------------------------
        # TCP orientations
        # ---------------------------------------------

        conn.execute("""
        CREATE TABLE IF NOT EXISTS workspace_orientations (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            position_id INTEGER NOT NULL,

            roll_index INTEGER NOT NULL,

            pitch_index INTEGER NOT NULL,

            yaw_index INTEGER NOT NULL,

            roll REAL NOT NULL,

            pitch REAL NOT NULL,

            yaw REAL NOT NULL,

            qx REAL NOT NULL,

            qy REAL NOT NULL,

            qz REAL NOT NULL,

            qw REAL NOT NULL,

            reachable INTEGER NOT NULL DEFAULT 0,

            completed INTEGER NOT NULL DEFAULT 0,

            FOREIGN KEY(position_id)

                REFERENCES workspace_positions(id)

                ON DELETE CASCADE,

            UNIQUE (
                position_id,
                roll_index,
                pitch_index,
                yaw_index
            )

        )
        """)

        # ---------------------------------------------
        # IK solutions
        # ---------------------------------------------

        conn.execute("""
        CREATE TABLE IF NOT EXISTS ik_solutions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            orientation_id INTEGER NOT NULL,

            joint1 REAL NOT NULL,

            joint2 REAL NOT NULL,

            joint3 REAL NOT NULL,

            joint4 REAL NOT NULL,

            joint5 REAL NOT NULL,

            joint6 REAL NOT NULL,

            joint7 REAL NOT NULL,

            FOREIGN KEY(orientation_id)

                REFERENCES workspace_orientations(id)

                ON DELETE CASCADE

        )
        """)

        # ---------------------------------------------
        # Indexes
        # ---------------------------------------------

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_position_arm

        ON workspace_positions(
            arm,
            reachable
        )
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_orientation_position

        ON workspace_orientations(
            position_id
        )
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_solution_orientation

        ON ik_solutions(
            orientation_id
        )
        """)

        conn.commit()

        return conn

    # =====================================================
    # CONFIGURATION CHECK
    # =====================================================

    def check_config(
        self,
        conn,
        arm,
        config_values
    ):

        config = ",".join(
            f"{value:.12g}"
            for value in config_values
        )

        row = conn.execute("""
        SELECT config

        FROM sampling_config

        WHERE arm = ?

        """, (arm,)).fetchone()

        if row is None:

            conn.execute("""
            INSERT INTO sampling_config

            VALUES (?, ?)

            """, (
                arm,
                config
            ))

            conn.commit()

            return

        if row[0] != config:

            raise RuntimeError(
                "Sampling configuration differs "
                "from existing database. "
                "Use original intervals or a new database."
            )

    # =====================================================
    # GET OR CREATE XYZ POSITION
    # =====================================================

    def get_position(
        self,
        conn,
        arm,
        i,
        j,
        k,
        x,
        y,
        z
    ):

        conn.execute("""
        INSERT OR IGNORE INTO workspace_positions (

            arm,

            grid_i,

            grid_j,

            grid_k,

            x,

            y,

            z

        )

        VALUES (?, ?, ?, ?, ?, ?, ?)

        """, (
            arm,
            i,
            j,
            k,
            x,
            y,
            z
        ))

        row = conn.execute("""
        SELECT

            id,

            reachable,

            completed

        FROM workspace_positions

        WHERE arm = ?

        AND grid_i = ?

        AND grid_j = ?

        AND grid_k = ?

        """, (
            arm,
            i,
            j,
            k
        )).fetchone()

        return row

    # =====================================================
    # GET OR CREATE TCP ORIENTATION
    # =====================================================

    def get_orientation(
        self,
        conn,
        position_id,
        ri,
        pi,
        yi,
        roll,
        pitch,
        yaw,
        q
    ):

        conn.execute("""
        INSERT OR IGNORE INTO workspace_orientations (

            position_id,

            roll_index,

            pitch_index,

            yaw_index,

            roll,

            pitch,

            yaw,

            qx,

            qy,

            qz,

            qw

        )

        VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )

        """, (
            position_id,

            ri,

            pi,

            yi,

            roll,

            pitch,

            yaw,

            q.x,

            q.y,

            q.z,

            q.w
        ))

        row = conn.execute("""
        SELECT

            id,

            completed

        FROM workspace_orientations

        WHERE position_id = ?

        AND roll_index = ?

        AND pitch_index = ?

        AND yaw_index = ?

        """, (
            position_id,
            ri,
            pi,
            yi
        )).fetchone()

        return row

    # =====================================================
    # EXTRACT JOINT VALUES
    # =====================================================

    def extract_joint_values(
        self,
        robot_state,
        joints
    ):

        positions = dict(
            zip(
                robot_state.joint_state.name,
                robot_state.joint_state.position
            )
        )

        try:

            return [
                positions[joint]
                for joint in joints
            ]

        except KeyError:

            return None

    # =====================================================
    # DUPLICATE SOLUTION CHECK
    # =====================================================

    def is_duplicate(
        self,
        conn,
        orientation_id,
        values
    ):

        rows = conn.execute("""
        SELECT

            joint1,

            joint2,

            joint3,

            joint4,

            joint5,

            joint6,

            joint7

        FROM ik_solutions

        WHERE orientation_id = ?

        """, (
            orientation_id,
        )).fetchall()

        for row in rows:

            difference = max(
                abs(a - b)
                for a, b in zip(
                    row,
                    values
                )
            )

            if difference < DUPLICATE_TOLERANCE:

                return True

        return False

    # =====================================================
    # SAVE IK SOLUTION
    # =====================================================

    def save_solution(
        self,
        conn,
        orientation_id,
        values
    ):

        conn.execute("""
        INSERT INTO ik_solutions (

            orientation_id,

            joint1,

            joint2,

            joint3,

            joint4,

            joint5,

            joint6,

            joint7

        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?)

        """, (
            orientation_id,
            *values
        ))

    # =====================================================
    # STAGE 1: POSITION REACHABILITY
    # =====================================================

    def run_position_stage(
        self,
        conn,
        arm_name,
        xs,
        ys,
        zs,
        current,
        limits,
        attempts
    ):

        arm = ARMS[arm_name]

        joints = arm["joints"]
        group = arm["group"]
        link = arm["link"]

        total = len(xs) * len(ys) * len(zs)

        completed_count = conn.execute("""
        SELECT COUNT(*)
        FROM workspace_positions
        WHERE arm = ? AND completed = 1
        """, (arm_name,)).fetchone()[0]

        reachable_count = conn.execute("""
        SELECT COUNT(*)
        FROM workspace_positions
        WHERE arm = ?
        AND completed = 1
        AND reachable = 1
        """, (arm_name,)).fetchone()[0]

        start = time.monotonic()

        self.get_logger().info(
            "Starting position reachability search"
        )

        for i, x in enumerate(xs):

            for j, y in enumerate(ys):

                for k, z in enumerate(zs):

                    row = self.get_position(
                        conn,
                        arm_name,
                        i, j, k,
                        x, y, z
                    )

                    sample_id, reachable, completed = row

                    if completed:
                        continue

                    result = self.test_position_reachability(
                        current,
                        joints,
                        limits,
                        group,
                        link,
                        x,
                        y,
                        z,
                        attempts
                    )

                    reachable = int(result)

                    conn.execute("""
                    UPDATE workspace_positions
                    SET reachable = ?,
                        completed = 1
                    WHERE id = ?
                    """, (
                        reachable,
                        sample_id
                    ))

                    completed_count += 1

                    if reachable:
                        reachable_count += 1

                    if completed_count % COMMIT_INTERVAL == 0:
                        conn.commit()

                    if (
                        completed_count % 10 == 0
                        or completed_count == total
                    ):

                        elapsed = time.monotonic() - start

                        rate = (
                            completed_count / elapsed
                            if elapsed > 0 else 0
                        )

                        remaining = (
                            (total - completed_count) / rate
                            if rate > 0 else 0
                        )

                        self.get_logger().info(
                            f"POSITION "
                            f"{completed_count}/{total} "
                            f"reachable={reachable_count} "
                            f"ETA={remaining/60:.1f} min"
                        )

        conn.commit()

        self.get_logger().info(
            f"Position stage completed: "
            f"{reachable_count}/{total} reachable"
        )

    # =====================================================
    # STAGE 2: TCP ORIENTATION SEARCH
    # =====================================================

    def run_orientation_stage(
        self,
        conn,
        arm_name,
        roll_values,
        pitch_values,
        yaw_values,
        current,
        limits,
        attempts
    ):

        arm = ARMS[arm_name]

        joints = arm["joints"]
        group = arm["group"]
        link = arm["link"]

        orientation_total = (
            len(roll_values)
            * len(pitch_values)
            * len(yaw_values)
        )

        positions = conn.execute("""
        SELECT id, x, y, z
        FROM workspace_positions
        WHERE arm = ?
        AND reachable = 1
        AND completed = 1
        ORDER BY id
        """, (arm_name,)).fetchall()

        total = len(positions) * orientation_total

        completed_count = conn.execute("""
        SELECT COUNT(*)
        FROM workspace_orientations o
        JOIN workspace_positions p
        ON o.position_id = p.id
        WHERE p.arm = ?
        AND o.completed = 1
        """, (arm_name,)).fetchone()[0]

        reachable_count = conn.execute("""
        SELECT COUNT(*)
        FROM workspace_orientations o
        JOIN workspace_positions p
        ON o.position_id = p.id
        WHERE p.arm = ?
        AND o.completed = 1
        AND o.reachable = 1
        """, (arm_name,)).fetchone()[0]

        solution_count = conn.execute("""
        SELECT COUNT(*)
        FROM ik_solutions s
        JOIN workspace_orientations o
        ON s.orientation_id = o.id
        JOIN workspace_positions p
        ON o.position_id = p.id
        WHERE p.arm = ?
        """, (arm_name,)).fetchone()[0]

        start = time.monotonic()

        processed_this_run = 0

        self.get_logger().info(
            f"Starting orientation search: "
            f"{len(positions)} positions, "
            f"{orientation_total} orientations per position"
        )

        for position_id, x, y, z in positions:

            position = (x, y, z)

            for ri, roll in enumerate(roll_values):

                for pi, pitch in enumerate(pitch_values):

                    for yi, yaw in enumerate(yaw_values):

                        q = quaternion_from_rpy(
                            math.radians(roll),
                            math.radians(pitch),
                            math.radians(yaw)
                        )

                        row = self.get_orientation(
                            conn,
                            position_id,
                            ri, pi, yi,
                            roll, pitch, yaw,
                            q
                        )

                        orientation_id, completed = row

                        if completed:
                            continue

                        found = []

                        current_map = dict(
                            zip(
                                current.name,
                                current.position
                            )
                        )

                        # ---------------------------------
                        # Multiple IK initial seeds
                        # ---------------------------------

                        for attempt in range(attempts):

                            if attempt == 0:

                                seed_values = [
                                    current_map[j]
                                    for j in joints
                                ]

                            elif attempt == 1:

                                seed_values = [
                                    (
                                        limits[j][0]
                                        + limits[j][1]
                                    ) / 2.0
                                    for j in joints
                                ]

                            else:

                                seed_values = [
                                    np.random.uniform(
                                        limits[j][0],
                                        limits[j][1]
                                    )
                                    for j in joints
                                ]

                            seed_state = self.make_robot_state(
                                current,
                                joints,
                                seed_values
                            )

                            solution = self.compute_ik(
                                seed_state,
                                group,
                                link,
                                position,
                                q
                            )

                            if solution is None:
                                continue

                            values = self.extract_joint_values(
                                solution,
                                joints
                            )

                            if values is None:
                                continue

                            # Check joint limits

                            if any(
                                value < limits[joint][0] - 1e-6
                                or value > limits[joint][1] + 1e-6
                                for joint, value in zip(
                                    joints,
                                    values
                                )
                            ):
                                continue

                            # Check collision validity

                            if not self.check_validity(
                                solution,
                                group
                            ):
                                continue

                            # Check duplicate solutions

                            duplicate = False

                            for existing in found:

                                difference = max(
                                    abs(a - b)
                                    for a, b in zip(
                                        existing,
                                        values
                                    )
                                )

                                if difference < DUPLICATE_TOLERANCE:

                                    duplicate = True
                                    break

                            if duplicate:
                                continue

                            if self.is_duplicate(
                                conn,
                                orientation_id,
                                values
                            ):
                                continue

                            found.append(values)

                            self.save_solution(
                                conn,
                                orientation_id,
                                values
                            )

                        # ---------------------------------
                        # Save orientation status
                        # ---------------------------------

                        orientation_reachable = int(
                            len(found) > 0
                        )

                        conn.execute("""
                        UPDATE workspace_orientations

                        SET reachable = ?,
                            completed = 1

                        WHERE id = ?

                        """, (
                            orientation_reachable,
                            orientation_id
                        ))

                        completed_count += 1

                        processed_this_run += 1

                        if orientation_reachable:
                            reachable_count += 1

                        solution_count += len(found)

                        if (
                            processed_this_run % COMMIT_INTERVAL == 0
                        ):
                            conn.commit()

                        # ---------------------------------
                        # Progress
                        # ---------------------------------

                        if (
                            processed_this_run % 100 == 0
                            or completed_count == total
                        ):

                            elapsed = (
                                time.monotonic() - start
                            )

                            rate = (
                                processed_this_run / elapsed
                                if elapsed > 0 else 0
                            )

                            remaining = (
                                (total - completed_count) / rate
                                if rate > 0 else 0
                            )

                            progress = (
                                100.0 * completed_count / total
                                if total else 100.0
                            )

                            self.get_logger().info(
                                f"ORIENTATION "
                                f"{completed_count}/{total} "
                                f"({progress:.2f}%) "
                                f"reachable={reachable_count} "
                                f"solutions={solution_count} "
                                f"ETA={remaining/60:.1f} min"
                            )

        conn.commit()

        self.get_logger().info(
            "Orientation search completed"
        )

        # =====================================================
    # DATABASE STATISTICS
    # =====================================================

    def print_statistics(
        self,
        conn,
        arm
    ):

        positions = conn.execute("""
        SELECT COUNT(*)
        FROM workspace_positions
        WHERE arm = ?
        AND completed = 1
        """, (arm,)).fetchone()[0]

        reachable = conn.execute("""
        SELECT COUNT(*)
        FROM workspace_positions
        WHERE arm = ?
        AND completed = 1
        AND reachable = 1
        """, (arm,)).fetchone()[0]

        orientations = conn.execute("""
        SELECT COUNT(*)
        FROM workspace_orientations o
        JOIN workspace_positions p
        ON o.position_id = p.id
        WHERE p.arm = ?
        AND o.completed = 1
        """, (arm,)).fetchone()[0]

        reachable_orientations = conn.execute("""
        SELECT COUNT(*)
        FROM workspace_orientations o
        JOIN workspace_positions p
        ON o.position_id = p.id
        WHERE p.arm = ?
        AND o.completed = 1
        AND o.reachable = 1
        """, (arm,)).fetchone()[0]

        solutions = conn.execute("""
        SELECT COUNT(*)
        FROM ik_solutions s
        JOIN workspace_orientations o
        ON s.orientation_id = o.id
        JOIN workspace_positions p
        ON o.position_id = p.id
        WHERE p.arm = ?
        """, (arm,)).fetchone()[0]

        print("\n")
        print("=" * 55)
        print("DATABASE SUMMARY")
        print("=" * 55)

        print(f"Completed positions: {positions:,}")

        print(f"Reachable positions: {reachable:,}")

        print(
            f"Completed orientations: "
            f"{orientations:,}"
        )

        print(
            f"Reachable orientations: "
            f"{reachable_orientations:,}"
        )

        print(f"Saved IK solutions: {solutions:,}")

        print(f"\nDatabase: {DB_FILE}")

    # =====================================================
    # MAIN RUN
    # =====================================================

    def run(
        self,
        arm_name,
        bounds,
        orientation_bounds,
        position_attempts,
        orientation_attempts
    ):

        arm = ARMS[arm_name]

        joints = arm["joints"]

        current = self.wait_joint_states()

        limits = self.get_limits(joints)

        # ---------------------------------------------
        # Generate XYZ axes
        # ---------------------------------------------

        xs, ys, zs = [

            self.generate_axis(
                *bounds[i:i+3]
            )

            for i in (0, 3, 6)

        ]

        # ---------------------------------------------
        # Generate orientation axes
        # ---------------------------------------------

        rolls, pitches, yaws = [

            self.generate_axis(
                *orientation_bounds[i:i+3]
            )

            for i in (0, 3, 6)

        ]

        position_total = (
            len(xs)
            * len(ys)
            * len(zs)
        )

        orientation_total = (
            len(rolls)
            * len(pitches)
            * len(yaws)
        )

        print("\n")
        print("=" * 55)
        print("WORKSPACE SAMPLING CONFIGURATION")
        print("=" * 55)

        print(f"Arm: {arm_name}")

        print(f"X samples: {len(xs)}")

        print(f"Y samples: {len(ys)}")

        print(f"Z samples: {len(zs)}")

        print(
            f"Total XYZ positions: "
            f"{position_total:,}"
        )

        print(f"Roll samples: {len(rolls)}")

        print(f"Pitch samples: {len(pitches)}")

        print(f"Yaw samples: {len(yaws)}")

        print(
            f"Orientations per position: "
            f"{orientation_total:,}"
        )

        print(
            f"Maximum orientation combinations: "
            f"{position_total * orientation_total:,}"
        )

        print("=" * 55)

        print(
            "\nPosition IK attempts:",
            position_attempts
        )

        print(
            "Orientation IK attempts:",
            orientation_attempts
        )

        confirm = input(
            "\nStart / resume? [y/n]: "
        ).strip().lower()

        if confirm != "y":
            return

        conn = self.create_database()

        config = (
            list(bounds)
            + list(orientation_bounds)
        )

        try:

            self.check_config(
                conn,
                arm_name,
                config
            )

            # -----------------------------------------
            # STAGE 1
            # -----------------------------------------

            self.run_position_stage(
                conn,
                arm_name,
                xs,
                ys,
                zs,
                current,
                limits,
                position_attempts
            )

            # -----------------------------------------
            # STAGE 2
            # -----------------------------------------

            self.run_orientation_stage(
                conn,
                arm_name,
                rolls,
                pitches,
                yaws,
                current,
                limits,
                orientation_attempts
            )

            # -----------------------------------------
            # SUMMARY
            # -----------------------------------------

            self.print_statistics(
                conn,
                arm_name
            )

        finally:

            conn.close()


# =========================================================
# MAIN PROGRAM
# =========================================================

def main():

    rclpy.init()

    node = DatabaseBuilder()

    try:

        print("\nOPENARMX TWO-STAGE WORKSPACE BUILDER")

        # ---------------------------------------------
        # ARM SELECTION
        # ---------------------------------------------

        print("\nSelect arm:")

        print("1. Left arm")

        print("2. Right arm")

        choice = input(
            "Selection [1/2]: "
        ).strip()

        if choice not in ("1", "2"):

            raise ValueError(
                "Invalid arm selection"
            )

        arm = (
            "left"
            if choice == "1"
            else "right"
        )

        # ---------------------------------------------
        # XYZ INPUT
        # ---------------------------------------------

        print("\nEnter XYZ workspace bounds (meters)")

        bounds = []

        for axis in ("X", "Y", "Z"):

            print(f"\n{axis} axis")

            low = float(
                input(f"{axis} min: ")
            )

            high = float(
                input(f"{axis} max: ")
            )

            step = float(
                input(f"{axis} interval: ")
            )

            bounds.extend([
                low,
                high,
                step
            ])

        # ---------------------------------------------
        # ORIENTATION INPUT
        # ---------------------------------------------

        print("\nTCP orientation bounds (degrees)")

        orientation_bounds = []

        defaults = [

            (-180, 180, 15),

            (-90, 90, 15),

            (-180, 180, 15)

        ]

        for axis, default in zip(
            ("Roll", "Pitch", "Yaw"),
            defaults
        ):

            print(f"\n{axis}")

            low = input(
                f"{axis} min [{default[0]}]: "
            ).strip()

            high = input(
                f"{axis} max [{default[1]}]: "
            ).strip()

            step = input(
                f"{axis} interval [{default[2]}]: "
            ).strip()

            orientation_bounds.extend([

                float(low) if low else default[0],

                float(high) if high else default[1],

                float(step) if step else default[2]

            ])

        # ---------------------------------------------
        # POSITION IK ATTEMPTS
        # ---------------------------------------------

        text = input(
            "\nPosition IK attempts [10]: "
        ).strip()

        position_attempts = (
            int(text)
            if text
            else 10
        )

        # ---------------------------------------------
        # ORIENTATION IK ATTEMPTS
        # ---------------------------------------------

        text = input(
            "Orientation IK attempts [10]: "
        ).strip()

        orientation_attempts = (
            int(text)
            if text
            else ORIENTATION_ATTEMPTS
        )

        if (
            position_attempts < 1
            or orientation_attempts < 1
        ):

            raise ValueError(
                "Attempts must be positive"
            )

        # ---------------------------------------------
        # VALIDATE INPUT
        # ---------------------------------------------

        for i in (0, 3, 6):

            node.generate_axis(
                *bounds[i:i+3]
            )

        for i in (0, 3, 6):

            node.generate_axis(
                *orientation_bounds[i:i+3]
            )

        # ---------------------------------------------
        # WAIT FOR ROS SERVICES
        # ---------------------------------------------

        node.wait_services()

        # ---------------------------------------------
        # RUN
        # ---------------------------------------------

        node.run(
            arm,
            bounds,
            orientation_bounds,
            position_attempts,
            orientation_attempts
        )

    except KeyboardInterrupt:

        print("\nInterrupted by user.")

        print(
            "Committed database records are preserved."
        )

    except Exception as exc:

        node.get_logger().error(
            str(exc)
        )

    finally:

        node.destroy_node()

        rclpy.shutdown()


if __name__ == "__main__":

    main()