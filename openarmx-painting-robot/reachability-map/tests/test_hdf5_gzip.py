from __future__ import annotations

import h5py
import numpy as np

from reachability_map.hdf5_gzip import repack_hdf5_with_gzip


def test_repack_hdf5_with_gzip_preserves_data_and_reduces_zero_dataset(tmp_path):
    input_path = tmp_path / "input.h5"
    output_path = tmp_path / "output.h5"

    with h5py.File(input_path, "w") as h5:
        h5.attrs["root_attr"] = "value"
        grid = h5.create_group("grid")
        grid.attrs["delta"] = 0.1
        grid.create_dataset("zeros", data=np.zeros((8, 8, 8), dtype=np.float32))
        grid.create_dataset("scalar", data=np.array(7, dtype=np.int64))

    summary = repack_hdf5_with_gzip(input_path, output_path, level=4, chunk_bytes=4096)

    before = {dataset.path: dataset for dataset in summary.datasets_before}
    after = {dataset.path: dataset for dataset in summary.datasets_after}

    assert after["/grid/zeros"].compression == "gzip"
    assert after["/grid/zeros"].storage_bytes < before["/grid/zeros"].storage_bytes
    assert after["/grid/scalar"].compression is None

    with h5py.File(output_path, "r") as h5:
        assert h5.attrs["root_attr"] == "value"
        assert h5["grid"].attrs["delta"] == 0.1
        np.testing.assert_array_equal(h5["grid/zeros"][:], np.zeros((8, 8, 8), dtype=np.float32))
        assert h5["grid/scalar"][()] == 7
