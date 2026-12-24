"""Persistent catalog for products registered through the Admin page."""

import json
import os
import re
import shutil
import tempfile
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

    def add(self, name, stl_source, path_value=None, pose=None):
        name = self._validate_name(name)
        source = Path(stl_source).expanduser().resolve()
        if not source.is_file() or source.suffix.lower() != ".stl":
            raise ValueError("Select a valid STL file.")
        data = self._read()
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
            item = {
                "name": name,
                "stl_file": f"meshes/{destination.name}",
                "path": str(path_value) if path_value else None,
                "pose": pose if isinstance(pose, dict) else None,
            }
            data["products"].append(item)
            try:
                self._write(data)
            except Exception:
                destination.unlink(missing_ok=True)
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
