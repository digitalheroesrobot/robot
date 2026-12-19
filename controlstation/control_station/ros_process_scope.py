"""Fail-closed scope checks for Control Station's Linux process cleanup."""
import os
from pathlib import Path

OWNER_ENV = "OPENARMX_ROS_OWNER"


def process_environment(pid, proc_root=Path("/proc")):
    try:
        entries = (proc_root / str(pid) / "environ").read_bytes().split(b"\0")
    except OSError:
        return None
    return dict(entry.split(b"=", 1) for entry in entries if b"=" in entry)


def in_current_domain(env):
    domain = os.environ.get("ROS_DOMAIN_ID")
    if domain is None or env is None:
        return False
    return env.get(b"ROS_DOMAIN_ID", b"0") == domain.encode()


def owned_environment(env):
    owner = os.environ.get(OWNER_ENV)
    return bool(owner and in_current_domain(env)
                and env.get(OWNER_ENV.encode()) == os.fsencode(owner))


def owns_process(pid):
    return owned_environment(process_environment(pid))
