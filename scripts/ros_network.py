#!/usr/bin/env python3
"""Configure independent ROS 2 domains for this OpenArmX workspace."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

WORKSPACE = Path(__file__).resolve().parents[1]
CONFIG_PATH = WORKSPACE / ".openarmx_ros_network.json"
DEFAULT_DOMAINS = {"painting": 25, "control": 26}
OWNER_ENV = "OPENARMX_ROS_OWNER"


def validate(domains):
    if not isinstance(domains, dict) or set(domains) != set(DEFAULT_DOMAINS):
        raise ValueError("Expected exactly 'painting' and 'control' Domain IDs.")
    for app, domain in domains.items():
        if type(domain) is not int or not 0 <= domain <= 101:
            raise ValueError(f"{app}: Domain ID must be an integer from 0 to 101.")
    if domains["painting"] == domains["control"]:
        raise ValueError("Painting and Control Station must use different Domain IDs.")
    return domains


def read_config(path=CONFIG_PATH):
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return DEFAULT_DOMAINS.copy()
    try:
        return validate(json.loads(raw))
    except ValueError as exc:
        raise ValueError(f"Invalid ROS network configuration ({path}): {exc}") from exc


def write_config(domains, path=CONFIG_PATH):
    validate(domains)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                         dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            json.dump(domains, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def configure_application(app, path=CONFIG_PATH, environ=None):
    """Called before importing ROS-dependent application code, once per launch."""
    if environ is None:
        environ = os.environ
    domain = read_config(path)[app]
    environ["ROS_DOMAIN_ID"] = str(domain)
    environ[OWNER_ENV] = f"{WORKSPACE}:{app}"
    return domain


def bootstrap(app):
    try:
        domain = configure_application(app)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"[ROS NETWORK] Startup blocked: {exc}") from exc
    print(f"[ROS NETWORK] {app}: ROS_DOMAIN_ID={domain}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("show", help="Display both assigned Domain IDs.")
    setter = sub.add_parser("set", help="Persist one or both Domain IDs.")
    setter.add_argument("--painting", type=int)
    setter.add_argument("--control", type=int)
    getter = sub.add_parser("get", help="Print the selected Domain ID only.")
    getter.add_argument("app", choices=DEFAULT_DOMAINS)
    runner = sub.add_parser("exec", help="Run an external command in an application's domain.")
    runner.add_argument("app", choices=DEFAULT_DOMAINS)
    runner.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        domains = read_config()
        if args.command == "set":
            if args.painting is None and args.control is None:
                parser.error("set requires --painting and/or --control")
            if args.painting is not None:
                domains["painting"] = args.painting
            if args.control is not None:
                domains["control"] = args.control
            write_config(domains)
            print("Saved. Restart both applications and their ROS launches while idle "
                  "before using the new IDs. No running processes were stopped.")
        if args.command in ("show", "set"):
            print(f"Painting:        {domains['painting']}")
            print(f"Control Station: {domains['control']}")
            print(f"Config: {CONFIG_PATH}")
        elif args.command == "get":
            print(domains[args.app])
        elif args.command == "exec":
            command = args.args
            if command and command[0] == "--":
                command = command[1:]
            if not command:
                parser.error("exec requires a command")
            env = dict(os.environ, ROS_DOMAIN_ID=str(domains[args.app]))
            # External diagnostic or manually launched nodes are not app-owned.
            env.pop(OWNER_ENV, None)
            os.execvpe(command[0], command, env)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"[ROS NETWORK] {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
