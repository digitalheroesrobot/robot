"""Pinocchio-based dynamics robot wrapper.

Provides a thin wrapper around pinocchio that exposes the same
``.inertia(q)`` / ``.n`` interface used by the Asada metrics code,
but reads mass/inertia data directly from the URDF instead of relying
on the approximate rtb.models.DH parameter sets.
"""
from __future__ import annotations

import numpy as np


def urdf_has_inertial(urdf_path: str) -> bool:
    """Return True if the URDF contains at least one <inertial> block."""
    with open(urdf_path) as f:
        return "<inertial>" in f.read()


class PinocchioDynamicsRobot:
    """Thin pinocchio wrapper exposing ``.inertia(q)`` and ``.n``.

    Parameters
    ----------
    urdf_path:
        Absolute path to the robot URDF file.  The file must contain
        ``<inertial>`` tags for the results to be meaningful.
    """

    def __init__(self, urdf_path: str, gravity: np.ndarray | None = None) -> None:
        import pinocchio as pin
        self.model = pin.buildModelFromUrdf(urdf_path)
        if gravity is not None:
            self.model.gravity.linear = np.asarray(gravity, dtype=np.float64)
        self.data = self.model.createData()
        self._urdf_path = urdf_path

    @property
    def n(self) -> int:
        """Number of velocity DOFs (actuated joints, fixed joints excluded)."""
        return self.model.nv

    @property
    def effort_limit(self) -> np.ndarray:
        """Per-joint torque limits from URDF ``<limit effort=...>`` (n,)."""
        return np.array(self.model.effortLimit)

    def inertia(self, q: np.ndarray) -> np.ndarray:
        """Return the joint-space inertia matrix M(q) via CRBA.

        Parameters
        ----------
        q:
            Joint configuration vector, length ``self.n``.

        Returns
        -------
        np.ndarray
            (n, n) symmetric positive-definite inertia matrix.
        """
        import pinocchio as pin
        pin.crba(self.model, self.data, np.asarray(q, dtype=np.float64))
        return np.array(self.data.M)

    def gravity_torques(self, q: np.ndarray) -> np.ndarray:
        """Return gravity torques g(q) via pinocchio's generalized gravity algorithm.

        Parameters
        ----------
        q:
            Joint configuration vector, length ``self.n``.

        Returns
        -------
        np.ndarray
            (n,) gravity torque vector in joint space.
        """
        import pinocchio as pin
        pin.computeGeneralizedGravity(self.model, self.data, np.asarray(q, dtype=np.float64))
        return np.array(self.data.g)
