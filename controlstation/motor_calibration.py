
#!/usr/bin/env python3

import argparse
import math
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor

from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from control_msgs.msg import JointTrajectoryControllerState
from control_msgs.action import FollowJointTrajectory, GripperCommand


# ---------------- CONFIGURATION ----------------

LEFT_JOINTS = [
    f"openarmx_left_joint{i}" for i in range(1, 8)
]

LEFT_GRIPPER = "openarmx_left_finger_joint1"

# ALL_JOINTS = list(LEFT_JOINTS) + [
# ]

ALL_JOINTS = list(LEFT_JOINTS)

# Position limits for the seven left-arm V10 joints.
LIMITS = {
    "openarmx_left_joint1": (-3.344396, 0.905604),
    "openarmx_left_joint2": (-3.2707963268, 0.1292036732),
    "openarmx_left_joint3": (-1.57, 1.57),
    "openarmx_left_joint4": (0.0, 1.8),
    "openarmx_left_joint5": (-1.5, 1.5),
    "openarmx_left_joint6": (-0.75, 0.75),
    "openarmx_left_joint7": (-1.4, 1.4),

    # LEFT_GRIPPER: (0.0, 0.044),
}

# Default trajectory duration. Increase this for slower movement.
DEFAULT_DURATION = 5.0

# Reject commands if joint feedback is older than this.
MAX_FEEDBACK_AGE = 0.5

REFRESH_MS = 200
GRIPPER_MAX_EFFORT = 14.0


# ---------------- ROS 2 NODE ----------------

class OpenArmNode:

    def __init__(self, robot_number=1):
        if robot_number not in (1, 2, 3):
            raise ValueError("robot_number must be 1, 2, or 3.")
        self.robot_number = robot_number
        self.namespace = "" if robot_number == 1 else f"/robot{robot_number}"
        prefix = "" if robot_number == 1 else f"robot{robot_number}_"
        self.left_joints = [
            f"openarmx_{prefix}left_joint{i}" for i in range(1, 8)
        ]
        self.controller_name = (
            "left_joint_trajectory_controller" if robot_number == 1
            else f"robot{robot_number}_left_joint_trajectory_controller"
        )
        self.node = rclpy.create_node(
            "openarmx_motor_dashboard" if robot_number == 1
            else f"openarmx_robot{robot_number}_motor_dashboard"
        )

        self.lock = threading.Lock()

        self.actual = {}
        self.velocity = {}

        # Interpolated position received from the controller
        self.arm_commands = {}

        # Last transmitted target position
        self.command_targets = {}

        # Last transmitted gripper target position
        self.gripper_commands = {}

        self.last_feedback_time = None
        self.events = queue.Queue()

        # Joint feedback
        self.joint_sub = self.node.create_subscription(
            JointState,
            f"{self.namespace}/joint_states" if self.namespace else "/joint_states",
            self.joint_callback,
            20
        )

        # Arm controller command feedback
        self.left_state_sub = self.node.create_subscription(
            JointTrajectoryControllerState,
            f"{self.namespace}/{self.controller_name}/state",
            lambda msg: self.controller_callback(msg),
            10
        )

        # Arm trajectory actions
        self.left_arm_client = ActionClient(
            self.node,
            FollowJointTrajectory,
            f"{self.namespace}/{self.controller_name}/follow_joint_trajectory"
        )

        # Gripper actions
        # self.left_gripper_client = ActionClient(
        #     self.node,
        #     GripperCommand,
        #     "/left_gripper_controller/gripper_cmd"
        # )

        #     self.node,
        #     GripperCommand,
        # )

        # ARM action state
        self.arm_busy = {
            "left": False,
        }

        # Currently active action handle
        self.active_arm_handles = {
            "left": None,
        }

        # Whether a goal transmission request has not received a response
        self.arm_request_in_flight = {
            "left": False,
        }

        # Latest goal waiting to be transmitted
        # Multiple rapid SET requests update the latest request
        self.pending_arm_goals = {
            "left": None,
        }

        # Used to distinguish stale action callbacks
        self.arm_generation = {
            "left": 0,
        }
        self.requested_arm_targets = {
            "left": {},
        }

        self.accepted_arm_targets = {
            "left": {},
        }

        self.arm_target_valid = {
            "left": False,
        }

        # self.gripper_target_valid = {
        #     LEFT_GRIPPER: False,
        # }

        # self.gripper_generation = {
        #     LEFT_GRIPPER: 0,
        # }
        
    def joint_callback(self, msg):
        positions = dict(zip(msg.name, msg.position))
        velocities = dict(zip(msg.name, msg.velocity)) if msg.velocity else {}

        with self.lock:
            self.actual.update({
                name: float(value)
                for name, value in positions.items()
            })

            self.velocity.update({
                name: float(value)
                for name, value in velocities.items()
            })

            self.last_feedback_time = time.monotonic()

            # # Initialize gripper command display from measured position.
            #     if name in positions and name not in self.gripper_commands:
            #         self.gripper_commands[name] = float(positions[name])

    def controller_callback(self, msg):
        desired = dict(zip(msg.joint_names, msg.desired.positions))

        with self.lock:
            self.arm_commands.update({
                name: float(value)
                for name, value in desired.items()
            })

    def snapshot(self):
        with self.lock:
            return (
                dict(self.actual),
                dict(self.velocity),
                dict(self.arm_commands),
                dict(self.command_targets),
                dict(self.gripper_commands),
                self.last_feedback_time
            )
    # ---------- ARM COMMAND ----------


    def send_arm(self, side, joints, targets, duration):
        if side != "left":
            raise ValueError("Only the left arm is available.")

        targets = {
            name: float(targets[name])
            for name in joints
        }

        with self.lock:

            self.arm_generation[side] += 1
            generation = self.arm_generation[side]

            # Store the most recent requested target
            self.requested_arm_targets[side] = dict(targets)

            # Replace the queued goal with the latest request
            self.pending_arm_goals[side] = (
                list(joints),
                dict(targets),
                float(duration),
                generation
            )

            self.arm_busy[side] = True

        # If a goal request is in progress, send the latest goal after it responds
        self._dispatch_pending_arm_goal(side)


    def zero_position(self, duration=DEFAULT_DURATION):
        """Command the seven left-arm joints to zero using the dashboard trajectory path."""
        self.send_arm(
            "left", self.left_joints,
            {name: 0.0 for name in self.left_joints}, duration
        )

    def _dispatch_pending_arm_goal(self, side):

        with self.lock:

            if self.arm_request_in_flight[side]:
                return

            pending = self.pending_arm_goals[side]

            if pending is None:
                return

            self.pending_arm_goals[side] = None
            self.arm_request_in_flight[side] = True

        joints, targets, duration, generation = pending

        if side != "left":
            self.events.put("ERROR: Only the left arm is available.")
            return

        client = self.left_arm_client

        if not client.server_is_ready():

            self.events.put(
                f"ERROR: {side} arm action server is not ready."
            )

            with self.lock:
                self.arm_request_in_flight[side] = False

                if (
                    self.arm_generation[side] == generation
                    and self.pending_arm_goals[side] is None
                ):
                    self.requested_arm_targets[side] = dict(
                        self.accepted_arm_targets[side]
                    )
                    self.arm_busy[side] = False

            # Process the latest request if a new command arrived meanwhile
            self._dispatch_pending_arm_goal(side)
            return

        trajectory = JointTrajectory()
        trajectory.joint_names = list(joints)

        point = JointTrajectoryPoint()
        point.positions = [
            targets[name] for name in joints
        ]

        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int(
            (duration - int(duration)) * 1_000_000_000
        )

        trajectory.points = [point]

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory

        try:

            future = client.send_goal_async(goal)

            future.add_done_callback(
                lambda f, arm=side, gen=generation,
                    t=dict(targets):
                    self.arm_goal_response(f, arm, gen, t)
            )

        except Exception as exc:

            self.events.put(
                f"ERROR: sending {side} arm goal: {exc}"
            )

            with self.lock:
                self.arm_request_in_flight[side] = False

                if (
                    self.arm_generation[side] == generation
                    and self.pending_arm_goals[side] is None
                ):
                    self.requested_arm_targets[side] = dict(
                        self.accepted_arm_targets[side]
                    )
                    self.arm_busy[side] = False

            self._dispatch_pending_arm_goal(side)


    def arm_goal_response(self, future, side, generation, targets):

        accepted = False

        try:
            handle = future.result()
            accepted = handle.accepted

            if not accepted:
                self.events.put(
                    f"ERROR: {side} arm goal rejected."
                )

            else:
                with self.lock:
                    # Record the accepted target regardless of generation number
                    self.arm_target_valid[side] = True
                    self.accepted_arm_targets[side] = dict(targets)
                    self.command_targets.update(targets)

                    if self.arm_generation[side] == generation:
                        self.active_arm_handles[side] = handle

                self.events.put(
                    f"{side.capitalize()} arm goal accepted."
                )

                result_future = handle.get_result_async()

                result_future.add_done_callback(
                    lambda f, arm=side, gen=generation:
                        self.arm_result(f, arm, gen)
                )

        except Exception as exc:
            self.events.put(
                f"ERROR: {side} arm goal response: {exc}"
            )

        finally:
            with self.lock:
                self.arm_request_in_flight[side] = False

                # If the latest request failed and no goal is queued
                # Restore the requested value to the last accepted target
                if (
                    self.arm_generation[side] == generation
                    and self.pending_arm_goals[side] is None
                    and not accepted
                ):
                    self.requested_arm_targets[side] = dict(
                        self.accepted_arm_targets[side]
                    )
                    self.arm_busy[side] = False

            self._dispatch_pending_arm_goal(side)

    def arm_result(self, future, side, generation):

        success = False

        try:
            wrapped = future.result()
            result = wrapped.result

            if (
                result.error_code
                == FollowJointTrajectory.Result.SUCCESSFUL
            ):
                success = True

                self.events.put(
                    f"{side.capitalize()} arm movement completed."
                )

            else:
                self.events.put(
                    f"WARNING: {side} arm result: "
                    f"error_code={result.error_code}, "
                    f"{result.error_string}"
                )

        except Exception as exc:
            self.events.put(
                f"ERROR: {side} arm result: {exc}"
            )

        finally:
            with self.lock:

                if self.arm_generation[side] == generation:

                    self.active_arm_handles[side] = None

                    if not success:
                        self.arm_target_valid[side] = False

                        self.requested_arm_targets[side] = {}

                        for name in self.left_joints:
                            self.command_targets.pop(name, None)

                    if (
                        self.pending_arm_goals[side] is None
                        and not self.arm_request_in_flight[side]
                    ):
                        self.arm_busy[side] = False

    
    # ---------- GRIPPER COMMAND ----------

    def send_gripper(self, side, joint_name, position):
        with self.lock:
            self.gripper_generation[joint_name] += 1
            generation = self.gripper_generation[joint_name]

        # client = (
        #     self.left_gripper_client if side == "left"
        # )

        if not client.server_is_ready():
            self.events.put(
                f"ERROR: {side} gripper action server is not ready."
            )
            return

        goal = GripperCommand.Goal()
        goal.command.position = float(position)
        goal.command.max_effort = GRIPPER_MAX_EFFORT

        try:
            future = client.send_goal_async(goal)

            future.add_done_callback(
                lambda f, arm=side, joint=joint_name,
                    pos=float(position), gen=generation:
                    self.gripper_goal_response(f, arm, joint, pos, gen)
            )

            self.events.put(
                f"{side.capitalize()} gripper goal submitted."
            )

        except Exception as exc:
            self.events.put(
                f"ERROR: sending {side} gripper goal: {exc}"
            )

    def gripper_goal_response(
        self, future, side, joint_name, position, generation
    ):
        try:
            handle = future.result()

            if not handle.accepted:
                self.events.put(
                    f"ERROR: {side} gripper goal rejected."
                )
                return

            with self.lock:
                self.gripper_commands[joint_name] = position
                self.gripper_target_valid[joint_name] = True

            self.events.put(
                f"{side.capitalize()} gripper goal accepted."
            )

            result_future = handle.get_result_async()

            result_future.add_done_callback(
                lambda f, arm=side, joint=joint_name:
                self.gripper_result(f, arm, joint)
            )

        except Exception as exc:
            self.events.put(
                f"ERROR: {side} gripper action: {exc}"
            )

    def gripper_result(self, future, side, joint_name):
        try:
            wrapped = future.result()
            result = wrapped.result

            if not result.reached_goal:
                with self.lock:
                    self.gripper_target_valid[joint_name] = False

            self.events.put(
                f"{side.capitalize()} gripper: "
                f"position={result.position:.5f}, "
                f"reached_goal={result.reached_goal}, "
                f"stalled={result.stalled}"
            )

        except Exception as exc:
            with self.lock:
                self.gripper_target_valid[joint_name] = False

            self.events.put(f"ERROR: gripper result: {exc}")


# ---------------- TKINTER DASHBOARD ----------------

class Dashboard:

    def __init__(self, root, ros):
        self.root = root
        self.ros = ros

        self.root.title("OpenArmX V10 Motor Dashboard")
        self.root.geometry("1000x760")

        self.actual_vars = {}
        self.command_vars = {}
        self.target_vars = {}

        self.initialized_targets = False

        self.build_interface()

        self.root.after(REFRESH_MS, self.refresh)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def build_interface(self):
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)

        ttk.Label(
            main,
            text="OpenArmX V10 — Live Motor Dashboard",
            font=("Arial", 16, "bold")
        ).pack(anchor="w", pady=(0, 5))

        ttk.Label(
            main,
            text=(
                "All positions are in radians. Actual = measured position. "
                "Command = arm controller desired position; "
                "gripper = last accepted target. "
                "Target = editable destination."
            ),
            wraplength=950
        ).pack(anchor="w", pady=(0, 10))

        table = ttk.Frame(main)
        table.pack(fill="both", expand=True)

        headers = [
            ("Joint", 34),
            ("Actual (rad)", 16),
            ("Current command (rad)", 23),
            ("Target (rad)", 16)
        ]

        header = ttk.Frame(table)
        header.pack(fill="x")

        for text, width in headers:
            ttk.Label(
                header,
                text=text,
                width=width,
                font=("Arial", 10, "bold")
            ).pack(side="left", padx=3)

        # Scrollable joint list
        canvas = tk.Canvas(table, highlightthickness=0)
        scrollbar = ttk.Scrollbar(
            table, orient="vertical", command=canvas.yview
        )

        self.rows = ttk.Frame(canvas)

        self.rows.bind(
            "<Configure>",
            lambda event: canvas.configure(
                scrollregion=canvas.bbox("all")
            )
        )

        canvas_window = canvas.create_window(
            (0, 0), window=self.rows, anchor="nw"
        )

        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(
                canvas_window, width=event.width
            )
        )

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.add_group("LEFT ARM", LEFT_JOINTS)
        self.add_group("GRIPPER", [LEFT_GRIPPER])

        # Trajectory duration
        duration_row = ttk.Frame(main)
        duration_row.pack(fill="x", pady=(10, 5))

        ttk.Label(
            duration_row, text="Movement duration (seconds):"
        ).pack(side="left")

        self.duration_var = tk.StringVar(
            value=str(DEFAULT_DURATION)
        )

        ttk.Entry(
            duration_row,
            textvariable=self.duration_var,
            width=8
        ).pack(side="left", padx=6)

        # Buttons
        buttons = ttk.Frame(main)
        buttons.pack(fill="x", pady=5)

        ttk.Button(
            buttons,
            text="SET",
            command=self.set_positions
        ).pack(side="left", padx=(0, 8))

        ttk.Button(
            buttons,
            text="ZERO POSITION",
            command=self.zero_position
        ).pack(side="left", padx=8)

        ttk.Button(
            buttons,
            text="HANDS UP",
            command=self.hands_up
        ).pack(side="left", padx=8)
        
        ttk.Button(
            buttons,
            text="Copy actual → targets",
            command=self.copy_actual
        ).pack(side="left", padx=8)

        # Status and messages
        self.status_var = tk.StringVar(
            value="Waiting for joint states..."
        )

        ttk.Label(
            main,
            textvariable=self.status_var,
            foreground="blue",
            wraplength=950
        ).pack(anchor="w", pady=(8, 2))

        self.event_var = tk.StringVar(value="Ready.")

        ttk.Label(
            main,
            textvariable=self.event_var,
            wraplength=950
        ).pack(anchor="w")

        ttk.Label(
            main,
            text=(
                "SAFETY: Check the robot workspace before moving. "
                "The zero button commands all seven left-arm joints to 0 rad; "
                "grippers are not moved. Keep the physical emergency stop "
                "accessible. URDF limits do not guarantee "
                "collision-free motion."
            ),
            foreground="#9b3500",
            wraplength=950
        ).pack(anchor="w", pady=(8, 0))

    def add_group(self, title, joints):
        ttk.Label(
            self.rows,
            text=title,
            font=("Arial", 10, "bold")
        ).pack(anchor="w", pady=(9, 3))

        for name in joints:
            row = ttk.Frame(self.rows)
            row.pack(fill="x", pady=1)

            short_name = name.replace("openarmx_", "")

            ttk.Label(
                row, text=short_name, width=34
            ).pack(side="left", padx=3)

            actual = tk.StringVar(value="—")
            command = tk.StringVar(value="—")
            target = tk.StringVar(value="0.00000")

            ttk.Label(
                row, textvariable=actual, width=16
            ).pack(side="left", padx=3)

            ttk.Label(
                row, textvariable=command, width=23
            ).pack(side="left", padx=3)

            ttk.Entry(
                row, textvariable=target, width=16
            ).pack(side="left", padx=3)

            self.actual_vars[name] = actual
            self.command_vars[name] = command
            self.target_vars[name] = target

    # ---------- LIVE REFRESH ----------

    def refresh(self):
        (
            actual,
            velocity,
            arm_commands,
            command_targets,
            gripper_commands,
            last_time
        ) = self.ros.snapshot()

        now = time.monotonic()

        if last_time is None:
            self.status_var.set("Waiting for /joint_states...")
        else:
            age = now - last_time
            missing = [n for n in ALL_JOINTS if n not in actual]

            if age > MAX_FEEDBACK_AGE:
                self.status_var.set(
                    f"WARNING: feedback is stale ({age:.2f} seconds). "
                    "Commands are disabled."
                )
            elif missing:
                self.status_var.set(
                    "Missing feedback: " + ", ".join(missing)
                )
            else:
                self.status_var.set(
                    f"Feedback OK — {len(ALL_JOINTS)} joints. "
                    f"Last update {age:.2f} seconds ago."
                )

        # Initialize target fields from actual positions on startup.
        if (
            not self.initialized_targets
            and all(name in actual for name in ALL_JOINTS)
        ):
            for name in ALL_JOINTS:
                self.target_vars[name].set(
                    f"{actual[name]:.5f}"
                )
            self.initialized_targets = True

        for name in ALL_JOINTS:
            if name in actual:
                self.actual_vars[name].set(
                    f"{actual[name]: .5f}"
                )
            else:
                self.actual_vars[name].set("—")

            # Display the command
            if name == LEFT_GRIPPER:

                # Last transmitted gripper target value
                command = gripper_commands.get(name, actual.get(name))

            else:

                # Last transmitted arm target value
                # Display the actual position when no command has been sent
                command = arm_commands.get(
                    name,
                    actual.get(name)
                )

            self.command_vars[name].set(
                f"{command: .5f}" if command is not None else "—"
            )

        # Display ROS action feedback in the GUI thread.
        while True:
            try:
                event = self.ros.events.get_nowait()
                self.event_var.set(event)
            except queue.Empty:
                break

        self.root.after(REFRESH_MS, self.refresh)

    # ---------- VALIDATION ----------

    def get_fresh_actual(self):
        actual, _, _, _, _, last_time = self.ros.snapshot()

        if (
            last_time is None
            or time.monotonic() - last_time > MAX_FEEDBACK_AGE
        ):
            messagebox.showerror(
                "Feedback error",
                "Joint feedback is missing or stale. No command sent."
            )
            return None

        missing = [name for name in ALL_JOINTS if name not in actual]

        if missing:
            messagebox.showerror(
                "Missing joint feedback",
                "\n".join(missing)
            )
            return None

        return actual

    def read_targets(self):
        targets = {}
        errors = []

        for name in ALL_JOINTS:
            try:
                value = float(self.target_vars[name].get())

                if not math.isfinite(value):
                    raise ValueError()

                low, high = LIMITS[name]

                if value < low or value > high:
                    errors.append(
                        f"{name}: {value:.5f} outside "
                        f"[{low:.5f}, {high:.5f}]"
                    )

                targets[name] = value

            except ValueError:
                errors.append(f"{name}: invalid number")

        if errors:
            messagebox.showerror(
                "Invalid target values",
                "\n".join(errors)
            )
            return None

        try:
            duration = float(self.duration_var.get())

            if not math.isfinite(duration) or duration < 1.0:
                raise ValueError()

        except ValueError:
            messagebox.showerror(
                "Invalid duration",
                "Enter a movement duration of at least 1 second."
            )
            return None

        return targets, duration

    # ---------- SEND COMMANDS ----------

    
    def send_targets(self, targets, actual, duration):

        # Retrieve the last requested arm target and gripper command
        with self.ros.lock:

            left_previous = dict(
                self.ros.requested_arm_targets["left"]
            )

            command_targets = dict(self.ros.command_targets)
            gripper_commands = dict(self.ros.gripper_commands)
            left_valid = self.ros.arm_target_valid["left"]
            # left_gripper_valid = self.ros.gripper_target_valid[LEFT_GRIPPER]

        # LEFT ARM
        left_targets = {}
        left_changed = False

        for name in LEFT_JOINTS:

            previous = left_previous.get(
                name,
                command_targets.get(name, actual[name])
            )

            if (
                not left_valid
                or abs(targets[name] - previous) > 0.001
            ):
                left_changed = True

            left_targets[name] = targets[name]

        if left_changed:

            self.ros.send_arm(
                "left",
                LEFT_JOINTS,
                left_targets,
                duration
            )

        # # LEFT GRIPPER
        # previous = gripper_commands.get(
        #     LEFT_GRIPPER,
        #     actual[LEFT_GRIPPER]
        # )

        # if (
        #     not left_gripper_valid
        #     or abs(targets[LEFT_GRIPPER] - previous) > 0.001
        # ):
        #     self.ros.send_gripper(
        #         "left",
        #         LEFT_GRIPPER,
        #         targets[LEFT_GRIPPER]
        #     )




    def set_positions(self):
        actual = self.get_fresh_actual()

        if actual is None:
            return

        result = self.read_targets()

        if result is None:
            return

        targets, duration = result

        if not messagebox.askyesno(
            "Confirm SET",
            "Send all target positions shown in the table?\n\n"
            "An arm receives a complete 7-joint trajectory if any "
            "target differs from its last requested target. "
            "Grippers move only when their target differs."
        ):
            return

        self.send_targets(targets, actual, duration)

    def zero_position(self):
        actual = self.get_fresh_actual()

        if actual is None:
            return

        try:
            duration = float(self.duration_var.get())

            if not math.isfinite(duration) or duration < 1.0:
                raise ValueError()

        except ValueError:
            messagebox.showerror(
                "Invalid duration",
                "Enter a movement duration of at least 1 second."
            )
            return

        if not messagebox.askyesno(
            "Confirm ZERO POSITION",
            "Move all seven left-arm joints to 0 radians?\n\n"
            "The grippers are not moved by this operation. "
            "Check the robot workspace before continuing."
        ):
            return

        for name in ALL_JOINTS:
            self.target_vars[name].set("0.00000")

        self.ros.zero_position(duration)


    def hands_up(self):
        actual = self.get_fresh_actual()

        if actual is None:
            return

        try:
            duration = float(self.duration_var.get())

            if not math.isfinite(duration) or duration < 1.0:
                raise ValueError()

        except ValueError:
            messagebox.showerror(
                "Invalid duration",
                "Enter a movement duration of at least 1 second."
            )
            return

        if not messagebox.askyesno(
            "Confirm HANDS UP",
            "Move the left arm to HANDS UP position?\n\n"
            "Left joint 4 = 0.2 rad\n"
            "All other left-arm joints = 0 rad"
        ):
            return

        targets = {name: 0.0 for name in ALL_JOINTS}

        targets["openarmx_left_joint4"] = 0.2

        for name in ALL_JOINTS:
            self.target_vars[name].set(f"{targets[name]:.5f}")

        self.send_targets(targets, actual, duration)


    def copy_actual(self):
        actual = self.get_fresh_actual()

        if actual is None:
            return

        for name in ALL_JOINTS:
            self.target_vars[name].set(
                f"{actual[name]:.5f}"
            )

        self.event_var.set(
            "Measured positions copied into target fields."
        )

    def close(self):
        if messagebox.askokcancel(
            "Exit",
            "Close the dashboard? This is not an emergency stop."
        ):
            self.root.destroy()


# ---------------- MAIN ----------------

AUTO_ZERO_TOLERANCE = 0.03


def run_auto_zero(duration=DEFAULT_DURATION, timeout=180.0, robot_number=1):
    """Calibrate and verify LEFT ARM joints 1-7 only.

    Wait for fresh left-arm feedback and its action server, retry transient
    action failures, and require measured positions to settle near zero.
    """
    if not math.isfinite(duration) or duration < 1.0:
        raise ValueError("Movement duration must be at least 1 second.")
    if not math.isfinite(timeout) or timeout < 10.0:
        raise ValueError("Startup timeout must be at least 10 seconds.")

    joints = None
    targets = None
    max_attempts = 3
    settle_timeout = max(10.0, duration + 8.0)

    rclpy.init()
    ros = None
    executor = None
    spin_thread = None
    try:
        ros = OpenArmNode(robot_number)
        joints = ros.left_joints
        targets = {name: 0.0 for name in joints}
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(ros.node)
        spin_thread = threading.Thread(
            target=executor.spin,
            name="openarmx-left-zero-executor",
            daemon=True,
        )
        spin_thread.start()

        print(
            f"[AUTO ZERO] ROBOT {robot_number}: waiting for fresh feedback "
            "on left-arm joints 1-7 and its trajectory action server...",
            flush=True,
        )

        startup_deadline = time.monotonic() + timeout
        while time.monotonic() < startup_deadline:
            actual, _, _, _, _, last_feedback = ros.snapshot()
            feedback_ready = (
                last_feedback is not None
                and time.monotonic() - last_feedback <= MAX_FEEDBACK_AGE
                and all(
                    name in actual and math.isfinite(actual[name])
                    for name in joints
                )
            )
            if feedback_ready and ros.left_arm_client.server_is_ready():
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(
                f"ROBOT {robot_number} is not ready: fresh feedback for all seven "
                "left joints and its trajectory action server are required."
            )

        for attempt in range(1, max_attempts + 1):
            actual, _, _, _, _, last_feedback = ros.snapshot()
            if (
                last_feedback is None
                or time.monotonic() - last_feedback > MAX_FEEDBACK_AGE
                or not all(name in actual for name in joints)
                or not ros.left_arm_client.server_is_ready()
            ):
                raise RuntimeError(
                    "LEFT ARM feedback or trajectory action server was lost; "
                    "stopping calibration without sending another command."
                )

            with ros.lock:
                ros.arm_target_valid["left"] = False

            print(
                f"[AUTO ZERO] ROBOT {robot_number} attempt {attempt}/{max_attempts}: "
                f"commanding seven left-arm joints to 0 rad over {duration:.1f} seconds.",
                flush=True,
            )
            ros.send_arm("left", joints, targets, duration)

            motion_deadline = time.monotonic() + settle_timeout
            action_finished = False
            action_succeeded = False

            while time.monotonic() < motion_deadline:
                actual, _, _, _, _, last_feedback = ros.snapshot()
                with ros.lock:
                    busy = ros.arm_busy["left"]
                    goal_valid = ros.arm_target_valid["left"]

                if not busy:
                    action_finished = True
                    action_succeeded = goal_valid
                    break
                time.sleep(0.1)

            if not action_finished:
                last_failure = "left trajectory action timed out"
            elif not action_succeeded:
                last_failure = "left trajectory goal was rejected or failed"
            else:
                # Controller success alone is insufficient. Wait until fresh
                # measured joint states settle inside the configured tolerance.
                verify_deadline = time.monotonic() + 5.0
                while time.monotonic() < verify_deadline:
                    actual, _, _, _, _, last_feedback = ros.snapshot()
                    feedback_fresh = (
                        last_feedback is not None
                        and time.monotonic() - last_feedback <= MAX_FEEDBACK_AGE
                        and all(name in actual for name in joints)
                    )
                    if feedback_fresh and all(
                        abs(actual[name]) <= AUTO_ZERO_TOLERANCE
                        for name in joints
                    ):
                        print(
                            f"[AUTO ZERO] ROBOT {robot_number} SUCCESS: all seven "
                            f"left-arm joints verified within ±{AUTO_ZERO_TOLERANCE:.3f} rad.",
                            flush=True,
                        )
                        return 0
                    time.sleep(0.1)

                last_failure = "left measured joint positions did not settle within tolerance"

            print(
                f"[AUTO ZERO] Attempt {attempt} did not pass: {last_failure}",
                flush=True,
            )

            if attempt < max_attempts:
                # Do not retry while a previous action is still active.
                with ros.lock:
                    still_busy = ros.arm_busy["left"]
                if still_busy:
                    raise RuntimeError(
                        "Previous LEFT ARM action is still active; "
                        "refusing to issue an overlapping retry."
                    )
                time.sleep(1.0)

        actual, _, _, _, _, last_feedback = ros.snapshot()
        details = []
        if last_feedback is None or time.monotonic() - last_feedback > MAX_FEEDBACK_AGE:
            details.append("left joint feedback is stale")
        else:
            details.extend(
                f"{name}={actual.get(name, float('nan')):.4f} rad"
                for name in joints
                if name not in actual
                or abs(actual[name]) > AUTO_ZERO_TOLERANCE
            )
        raise RuntimeError(
            f"ROBOT {robot_number} zero calibration failed after {max_attempts} attempts. "
            + (", ".join(details) if details else last_failure)
        )
    finally:
        if executor is not None:
            executor.shutdown(timeout_sec=2.0)
        if ros is not None:
            ros.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if spin_thread is not None:
            spin_thread.join(timeout=2.0)


def main():
    parser = argparse.ArgumentParser(
        description="OpenArmX 14-joint motor calibration dashboard"
    )
    parser.add_argument(
        "--auto-zero", action="store_true",
        help="wait for live controllers and automatically run ZERO POSITION",
    )
    parser.add_argument(
        "--robot", type=int, choices=[1, 2, 3], default=1,
        help="robot number to calibrate (default: 1)",
    )
    parser.add_argument(
        "--duration", type=float, default=DEFAULT_DURATION,
        help="ZERO POSITION trajectory duration in seconds (default: 5)",
    )
    parser.add_argument(
        "--timeout", type=float, default=180.0,
        help="maximum wait for environment readiness in seconds (default: 180)",
    )
    args = parser.parse_args()

    if args.auto_zero:
        try:
            return run_auto_zero(args.duration, args.timeout, args.robot)
        except Exception as exc:
            print(f"[AUTO ZERO] FAILED: {exc}", flush=True)
            return 1

    if args.robot != 1:
        parser.error("--robot 2 or 3 is supported with --auto-zero only.")
    rclpy.init()
    ros = OpenArmNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(ros.node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    root = tk.Tk()
    Dashboard(root, ros)
    try:
        root.mainloop()
    finally:
        executor.shutdown()
        ros.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=1.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
