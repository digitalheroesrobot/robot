"""Persistent catalog for products registered through the Admin page."""

import json
import os
import re
import shutil
import tempfile
import zipfile
import math
from pathlib import Path


class ProductCatalog:
    def __init__(self, products_dir):
        self.products_dir = Path(products_dir)
        self.meshes_dir = self.products_dir / "meshes"
        self.data_file = self.products_dir / "product_data.json"
        self.meshes_dir.mkdir(parents=True, exist_ok=True)
        self.products_dir.mkdir(parents=True, exist_ok=True)
        if not self.data_file.exists():
            # Seed the catalog from legacy mesh files so existing products remain visible.
            legacy_products = []
            for mesh in sorted(self.meshes_dir.glob("*")):
                lower_name = mesh.stem.lower()
                if (
                    mesh.is_file()
                    and mesh.suffix.lower() == ".stl"
                    and not mesh.stem.startswith("_")
                    and not lower_name.endswith("_collision")
                    and "collision" not in lower_name
                ):
                    legacy_products.append({
                        "name": mesh.stem,
                        "stl_file": f"meshes/{mesh.name}",
                        "path": None,
                        "pose": None,
                    })
            self._write({"version": 1, "products": legacy_products})

    def _read(self):
        try:
            data = json.loads(self.data_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot read product catalog: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("products"), list):
            raise RuntimeError("Product catalog has an invalid format.")
        return data

    def _write(self, data):
        self.products_dir.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=".product_data_", suffix=".json", dir=str(self.products_dir)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(data, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.data_file)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def products(self):
        return list(self._read()["products"])

    @staticmethod
    def _validate_name(name):
        value = str(name or "").strip()
        if not value or value in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9가-힣 _-]+", value):
            raise ValueError("Use letters, numbers, spaces, '_' or '-' for the product name.")
        return value

    @staticmethod
    def validate_traj_package(package_path):
        package_path = Path(package_path).expanduser().resolve()
        if not package_path.is_file() or package_path.suffix.lower() != ".traj":
            raise ValueError("Select a valid .traj package.")
        try:
            with zipfile.ZipFile(package_path) as archive:
                files = [item for item in archive.infolist() if not item.is_dir()]
                names = {item.filename.rstrip("/") for item in files}
                if any(Path(name).is_absolute() or ".." in Path(name).parts for name in names):
                    raise ValueError("The .traj package contains an unsafe path.")
                metadata_names = [name for name in names if Path(name).name == "metadata.json"]
                if len(metadata_names) != 1:
                    raise ValueError("The .traj package must contain one root metadata.json.")
                metadata_name = metadata_names[0]
                if Path(metadata_name).parent != Path("."):
                    raise ValueError("metadata.json must be at the package root.")
                metadata = json.loads(archive.read(metadata_name).decode("utf-8"))
                if not isinstance(metadata, dict):
                    raise ValueError("metadata.json must contain a JSON object.")
                for key in ("roll", "pitch", "yaw"):
                    value = metadata.get(key)
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                        raise ValueError(f"metadata.json has an invalid {key} value.")
                entry_names = [name for name in names if Path(name).name == "entry.json"]
                speed_directories = {
                    str(Path(name).parent)
                    for name in names
                    if Path(name).suffix.lower() == ".csv"
                    and len(Path(name).parts) >= 3
                    and Path(name).parent.name.replace(".", "", 1).lstrip("-").isdigit()
                    and Path(name).parent.parent.name.replace(".", "", 1).lstrip("-").isdigit()
                }
                if not speed_directories or any(
                    f"{directory}/entry.json" not in names
                    for directory in speed_directories
                ):
                    raise ValueError("Every numeric angle/speed directory must contain entry.json and trajectory CSV files.")
                for entry_name in entry_names:
                    entry = json.loads(archive.read(entry_name).decode("utf-8"))
                    if not isinstance(entry, dict) or not entry:
                        raise ValueError(f"{entry_name} must contain a non-empty JSON object.")
                    for robot, value in entry.items():
                        if not str(robot).isdigit() or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                            raise ValueError(f"{entry_name} contains an invalid robot entry.")
                return metadata
        except (OSError, zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid .traj package: {exc}") from exc

    def add(self, name, stl_source, path_value=None, pose=None):
        name = self._validate_name(name)
        source = Path(stl_source).expanduser().resolve()
        if not source.is_file() or source.suffix.lower() != ".stl":
            raise ValueError("Select a valid STL file.")
        if not path_value:
            raise ValueError("A trajectory path package is required.")
        if not isinstance(pose, dict) or not pose:
            raise ValueError("A valid reference pose is required.")
        data = self._read()
        traj_source = Path(path_value).expanduser().resolve()
        metadata = self.validate_traj_package(traj_source)
        if any(str(item.get("name", "")).casefold() == name.casefold()
               for item in data["products"]):
            raise ValueError(f"A product named '{name}' already exists.")
        destination = self.meshes_dir / f"{name}.STL"
        if destination.exists():
            raise FileExistsError(f"The STL file already exists: {destination.name}")

        temporary = self.meshes_dir / f".{name}.STL.tmp"
        try:
            shutil.copy2(source, temporary)
            os.replace(temporary, destination)
            trajectory_relative = None
            trajectory_destination = self.products_dir / "trajectories" / name
            if traj_source is not None:
                trajectory_root = self.products_dir / "trajectories"
                trajectory_root.mkdir(parents=True, exist_ok=True)
                if trajectory_destination.exists():
                    raise FileExistsError(f"Trajectory directory already exists: {trajectory_destination}")
                temporary_dir = Path(tempfile.mkdtemp(prefix=f".{name}_", dir=str(trajectory_root)))
                try:
                    with zipfile.ZipFile(traj_source) as archive:
                        for member in archive.infolist():
                            target = (temporary_dir / member.filename).resolve()
                            if temporary_dir.resolve() not in target.parents and target != temporary_dir.resolve():
                                raise ValueError("The .traj package contains an unsafe path.")
                            if member.is_dir():
                                target.mkdir(parents=True, exist_ok=True)
                            else:
                                target.parent.mkdir(parents=True, exist_ok=True)
                                with archive.open(member) as source_stream, target.open("wb") as target_stream:
                                    shutil.copyfileobj(source_stream, target_stream)
                    os.replace(temporary_dir, trajectory_destination)
                    trajectory_relative = f"trajectories/{name}"
                finally:
                    if temporary_dir.exists():
                        shutil.rmtree(temporary_dir, ignore_errors=True)
            item = {
                "name": name,
                "stl_file": f"meshes/{destination.name}",
                "path": trajectory_relative,
                "pose": metadata if metadata is not None else (pose if isinstance(pose, dict) else None),
            }
            data["products"].append(item)
            try:
                self._write(data)
            except Exception:
                destination.unlink(missing_ok=True)
                if trajectory_relative:
                    shutil.rmtree(trajectory_destination, ignore_errors=True)
                raise
        finally:
            temporary.unlink(missing_ok=True)
        return item

    def delete(self, names):
        requested = {str(name) for name in names}
        data = self._read()
        kept, removed = [], []
        for item in data["products"]:
            if item.get("name") in requested:
                removed.append(item)
            else:
                kept.append(item)
        if not removed:
            return []
        data["products"] = kept
        self._write(data)
        for item in removed:
            relative = Path(str(item.get("stl_file", "")))
            if relative.parts and relative.parts[0] == "meshes" and len(relative.parts) == 2:
                target = (self.products_dir / relative).resolve()
                if target.parent == self.meshes_dir.resolve():
                    target.unlink(missing_ok=True)
        return removed
