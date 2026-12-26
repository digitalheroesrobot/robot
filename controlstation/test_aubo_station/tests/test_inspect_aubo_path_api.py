#!/usr/bin/env python3
"""Read-only inspection of AUBO offline trajectory APIs.

This script checks which path-buffer and Cartesian tracking methods are
available in the installed pyaubo_sdk and prints their exposed signatures.
It does not allocate a path buffer or send any motion command.
"""

import getpass
import importlib.metadata
import sys

import pyaubo_sdk


ROBOT_IP = "127.0.0.1"
ROBOT_PORT = 30004
ROBOT_NAME = "rob1"
USERNAME = "aubo"
REQUEST_TIMEOUT_MS = 3000

METHODS = (
    "pathBufferAlloc",
    "pathBufferAppend",
    "pathBufferEval",
    "pathBufferValid",
    "pathBufferFree",
    "pathBufferList",
    "movePathBuffer",
    "pathBufferFilter",
    "trackCartesian",
    "trackJoint",
    "servoCartesian",
    "setServoModeSelect",
    "getServoModeSelect",
)


def main():
    try:
        try:
            package_version = importlib.metadata.version("pyaubo-sdk")
        except importlib.metadata.PackageNotFoundError:
            package_version = "not available from package metadata"

        print("========== LOCAL PYTHON SDK ==========")
        print("pyaubo_sdk module:", getattr(pyaubo_sdk, "__file__", "unknown"))
        print("pyaubo-sdk package version:", package_version)

        rpc = pyaubo_sdk.RpcClient()
        connected = False

        try:
            print(f"\nConnecting to ARCS at {ROBOT_IP}:{ROBOT_PORT}...")
            rpc.setRequestTimeout(REQUEST_TIMEOUT_MS)
            result = rpc.connect(ROBOT_IP, ROBOT_PORT)
            print("Connect result:", result)
            if result != 0:
                raise RuntimeError(f"RPC connection failed: {result}")
            connected = True

            password = getpass.getpass("AUBO password: ")
            rpc.login(USERNAME, password)
            print("Login successful")

            names = rpc.getRobotNames()
            print("Robot names:", names)
            if ROBOT_NAME not in names:
                raise RuntimeError(f"{ROBOT_NAME} not found: {names}")

            robot = rpc.getRobotInterface(ROBOT_NAME)
            motion = robot.getMotionControl()

            print("\n========== MOTION API AVAILABILITY ==========")
            for name in METHODS:
                if not hasattr(motion, name):
                    print(f"{name}: NOT AVAILABLE")
                    continue

                method = getattr(motion, name)
                print(f"\n{name}: AVAILABLE")
                print("  signature/doc:")
                print(" ", getattr(method, "__doc__", None) or "No Python docstring exposed")

            print("\n========== PATH BUFFER ENUMS ==========")
            enum_names = [
                name for name in dir(pyaubo_sdk)
                if "PathBuffer" in name or "pathBuffer" in name
            ]
            if enum_names:
                for name in enum_names:
                    value = getattr(pyaubo_sdk, name)
                    print(f"{name}: {value}")
                    members = getattr(value, "__members__", None)
                    if members:
                        print("  members:", members)
            else:
                print("No PathBuffer enum/type exported at module level.")

            print("\nRead-only API inspection completed.")
            print("No path buffer was allocated and no motion command was sent.")

        finally:
            if connected:
                try:
                    rpc.disconnect()
                    print("RPC disconnected.")
                except Exception as exc:
                    print(f"RPC disconnect warning: {exc}", file=sys.stderr)

    except Exception as exc:
        print(f"\nTEST FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
