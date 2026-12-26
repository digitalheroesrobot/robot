"""AUBO SDK availability probe.

Controller connection is intentionally not implemented until the exact
CB-M(L) Server/firmware and matching pyaubo_sdk version are confirmed.
This prevents guessed API calls or accidental motion during initial setup.
"""

from dataclasses import dataclass
import importlib.util


@dataclass(frozen=True)
class SdkProbe:
    available: bool
    module_name: str
    message: str


def probe_sdk():
    module_name = "pyaubo_sdk"
    available = importlib.util.find_spec(module_name) is not None
    if available:
        message = (
            "pyaubo_sdk is installed. Controller connection is not enabled "
            "until the matching SDK/Server API is verified."
        )
    else:
        message = (
            "pyaubo_sdk is not installed. Install the official AUBO wheel "
            "only after confirming compatibility with the controller Server."
        )
    return SdkProbe(available, module_name, message)
