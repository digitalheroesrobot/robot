from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import h5py


@dataclass(frozen=True)
class DatasetStorage:
    path: str
    logical_bytes: int
    storage_bytes: int
    compression: str | None
    chunks: tuple[int, ...] | None


@dataclass(frozen=True)
class CompressionSummary:
    input_path: Path
    output_path: Path
    input_file_bytes: int
    output_file_bytes: int
    datasets_before: list[DatasetStorage]
    datasets_after: list[DatasetStorage]

    def render(self) -> str:
        before_by_path = {dataset.path: dataset for dataset in self.datasets_before}
        after_by_path = {dataset.path: dataset for dataset in self.datasets_after}

        lines = [
            f"input_file={self.input_path} size={_format_bytes(self.input_file_bytes)}",
            f"output_file={self.output_path} size={_format_bytes(self.output_file_bytes)}",
            (
                "file_ratio="
                f"{_percent(self.output_file_bytes, self.input_file_bytes):.1f}% "
                f"({self.output_file_bytes - self.input_file_bytes:+d} bytes)"
            ),
            "",
            "dataset storage:",
        ]
        for path in sorted(before_by_path):
            before = before_by_path[path]
            after = after_by_path[path]
            lines.append(
                (
                    f"{path}: logical={_format_bytes(before.logical_bytes)} "
                    f"before={_format_bytes(before.storage_bytes)} "
                    f"after={_format_bytes(after.storage_bytes)} "
                    f"ratio={_percent(after.storage_bytes, before.storage_bytes):.1f}% "
                    f"compression={after.compression or 'none'} "
                    f"chunks={after.chunks}"
                )
            )
        return "\n".join(lines)


def _format_bytes(value: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(value)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{value} B"


def _percent(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return 100.0 * numerator / denominator


def _copy_attrs(src: h5py.AttributeManager, dst: h5py.AttributeManager) -> None:
    for key, value in src.items():
        dst[key] = value


def _dataset_nbytes(dataset: h5py.Dataset) -> int:
    return int(dataset.size) * dataset.dtype.itemsize


def _collect_storage(path: Path) -> list[DatasetStorage]:
    storage: list[DatasetStorage] = []
    with h5py.File(path, "r") as h5:
        def visitor(name: str, obj: h5py.Dataset | h5py.Group) -> None:
            if isinstance(obj, h5py.Dataset):
                storage.append(
                    DatasetStorage(
                        path=obj.name,
                        logical_bytes=_dataset_nbytes(obj),
                        storage_bytes=obj.id.get_storage_size(),
                        compression=obj.compression,
                        chunks=obj.chunks,
                    )
                )

        h5.visititems(visitor)
    return storage


def _choose_chunks(
    shape: tuple[int, ...],
    dtype_size: int,
    target_chunk_bytes: int,
) -> tuple[int, ...] | None:
    if not shape:
        return None

    max_chunk_elements = max(1, target_chunk_bytes // max(dtype_size, 1))
    chunks = [max(1, int(dim)) for dim in shape]
    while math.prod(chunks) > max_chunk_elements:
        dim_index = max(range(len(chunks)), key=chunks.__getitem__)
        chunks[dim_index] = max(1, math.ceil(chunks[dim_index] / 2))
    return tuple(chunks)


def _can_gzip(dataset: h5py.Dataset) -> bool:
    if dataset.shape == ():
        return False
    if h5py.check_dtype(vlen=dataset.dtype) is not None:
        return False
    return dataset.dtype.kind != "O"


def _copy_dataset(
    src: h5py.Dataset,
    dst_parent: h5py.File | h5py.Group,
    name: str,
    *,
    level: int,
    chunk_bytes: int,
) -> None:
    create_kwargs: dict[str, object] = {}
    if _can_gzip(src):
        create_kwargs["compression"] = "gzip"
        create_kwargs["compression_opts"] = level
        create_kwargs["chunks"] = src.chunks or _choose_chunks(
            src.shape,
            src.dtype.itemsize,
            chunk_bytes,
        )
    if src.maxshape is not None:
        create_kwargs["maxshape"] = src.maxshape

    dst = dst_parent.create_dataset(name, data=src[()], dtype=src.dtype, **create_kwargs)
    _copy_attrs(src.attrs, dst.attrs)


def _copy_group(
    src: h5py.Group,
    dst_parent: h5py.File | h5py.Group,
    name: str,
    *,
    level: int,
    chunk_bytes: int,
) -> None:
    dst = dst_parent.create_group(name)
    _copy_attrs(src.attrs, dst.attrs)
    for child_name, child in src.items():
        if isinstance(child, h5py.Group):
            _copy_group(child, dst, child_name, level=level, chunk_bytes=chunk_bytes)
        else:
            _copy_dataset(child, dst, child_name, level=level, chunk_bytes=chunk_bytes)


def repack_hdf5_with_gzip(
    input_path: str | Path,
    output_path: str | Path,
    *,
    level: int = 4,
    chunk_bytes: int = 1 << 20,
) -> CompressionSummary:
    input_file = Path(input_path)
    output_file = Path(output_path)

    if not 1 <= level <= 9:
        raise ValueError("gzip level must be between 1 and 9")
    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    if input_file.resolve() == output_file.resolve():
        raise ValueError("input and output paths must be different")

    with h5py.File(input_file, "r") as src, h5py.File(output_file, "w") as dst:
        _copy_attrs(src.attrs, dst.attrs)
        for name, child in src.items():
            if isinstance(child, h5py.Group):
                _copy_group(child, dst, name, level=level, chunk_bytes=chunk_bytes)
            else:
                _copy_dataset(child, dst, name, level=level, chunk_bytes=chunk_bytes)

    return CompressionSummary(
        input_path=input_file,
        output_path=output_file,
        input_file_bytes=input_file.stat().st_size,
        output_file_bytes=output_file.stat().st_size,
        datasets_before=_collect_storage(input_file),
        datasets_after=_collect_storage(output_file),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m reachability_map.hdf5_gzip",
        description="Copy an HDF5 file and gzip-compress each non-scalar dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", help="Input HDF5 file path.")
    parser.add_argument(
        "output",
        nargs="?",
        help="Output HDF5 file path. Defaults to INPUT with '_gzip' appended.",
    )
    parser.add_argument("--level", type=int, default=4, help="Gzip compression level.")
    parser.add_argument(
        "--chunk-bytes",
        type=int,
        default=1 << 20,
        help="Target maximum chunk size for datasets that are currently contiguous.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    output_path = (
        Path(args.output)
        if args.output is not None
        else input_path.with_name(f"{input_path.stem}_gzip{input_path.suffix}")
    )

    if output_path.exists() and not args.force:
        parser.error(f"output file already exists: {output_path}")

    summary = repack_hdf5_with_gzip(
        input_path,
        output_path,
        level=args.level,
        chunk_bytes=args.chunk_bytes,
    )
    print(summary.render())


if __name__ == "__main__":
    main()
