"""Neighboring CAD-face clearance for standard spray paths (millimetres)."""
import math
import numpy as np


def internal_neighbor_standoff(profile):
    """Resolve the independent bore process gap; legacy profiles stay strict.

    Zero means inherit target distance. The approved explicit floor is 40 mm;
    this is not the gun collision envelope or the target spray distance.
    """
    target = float(profile["standoff_mm"])
    try:
        value = float(profile.get("internal_neighbor_standoff_mm", 0.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid internal neighboring-surface distance") from exc
    if not math.isfinite(value) or (value != 0.0 and not 40.0 <= value <= 1000.0):
        raise ValueError("Internal neighboring-surface distance must be 0 (inherit) or 40–1000 mm")
    return target if value == 0.0 else value


class AdjacentStandoff:
    """Check actual triangle distances, even for unselected/excluded patches.

    The target patch's nominal distance is defined by its surface point and
    smooth normal. Every *other* patch must respect the caller's required process gap.
    AABB screening is only a broad phase; a nearby box is not a rejection.
    Per-patch locators are built lazily and reused throughout one generation.
    """
    def __init__(self, vertices, faces, labels):
        self.vertices = np.asarray(vertices, float)
        self.faces = np.asarray(faces, int)
        labels = np.asarray(labels, int)
        self.patches = np.unique(labels)
        self.cells = [np.flatnonzero(labels == patch) for patch in self.patches]
        triangles = self.vertices[self.faces]
        self.lower = np.array([triangles[ids].min(axis=(0, 1)) for ids in self.cells])
        self.upper = np.array([triangles[ids].max(axis=(0, 1)) for ids in self.cells])
        self.locators = {}

    def _locator(self, index):
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkPolyData, vtkCellArray, vtkStaticCellLocator
        from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        ids, inverse = np.unique(self.faces[self.cells[index]], return_inverse=True)
        faces = inverse.reshape(-1, 3)
        points = vtkPoints()
        points.SetData(numpy_to_vtk(np.ascontiguousarray(self.vertices[ids]), deep=True))
        cells = vtkCellArray()
        cells.SetCells(len(faces), numpy_to_vtkIdTypeArray(
            np.column_stack((np.full(len(faces), 3), faces)).astype(np.int64).ravel(), deep=True))
        mesh = vtkPolyData()
        mesh.SetPoints(points)
        mesh.SetPolys(cells)
        locator = vtkStaticCellLocator()
        locator.SetDataSet(mesh)
        locator.BuildLocator()
        self.locators[index] = locator
        return locator

    def closest_point_on_patch(self, point, patch):
        """Project onto the real CAD patch; return a global triangle index."""
        from vtkmodules.vtkCommonCore import reference
        index=int(np.searchsorted(self.patches,patch))
        if index>=len(self.patches) or self.patches[index]!=patch:
            raise ValueError("Unknown CAD patch")
        closest=[0.,0.,0.]
        cell,sub,distance2=reference(-1),reference(-1),reference(0.)
        self._locator(index).FindClosestPoint(point,closest,cell,sub,distance2)
        if not 0<=int(cell)<len(self.cells[index]) or not np.isfinite(float(distance2)):
            raise RuntimeError("Patch projection query failed")
        return np.asarray(closest),int(self.cells[index][int(cell)]),math.sqrt(max(0.,float(distance2)))

    def too_close(self, nozzle, target_patch, standoff):
        """Return True when another surface violates the configured distance."""
        # Only floating-point roundoff is tolerated, not a physical adjustment.
        minimum = float(standoff) - 1e-6
        if len(self.patches) <= 1:
            return False
        delta = np.maximum(0., np.maximum(self.lower - nozzle, nozzle - self.upper))
        candidates = np.flatnonzero((self.patches != target_patch) &
                                    (np.einsum("ij,ij->i", delta, delta) < minimum**2))
        if not len(candidates):
            return False
        from vtkmodules.vtkCommonCore import reference
        for index in candidates:
            locator = self.locators.get(index)
            if locator is None:
                locator = self._locator(index)
            closest = [0., 0., 0.]
            cell, sub, distance2 = reference(-1), reference(0), reference(0.)
            locator.FindClosestPoint(nozzle, closest, cell, sub, distance2)
            if int(cell) < 0 or not np.isfinite(float(distance2)):
                raise RuntimeError("Adjacent surface clearance query failed")
            if float(distance2) < minimum**2:
                return True
        return False
