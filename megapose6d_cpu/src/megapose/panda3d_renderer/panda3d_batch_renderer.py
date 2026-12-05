"""
Copyright (c) 2022 Inria & NVIDIA CORPORATION & AFFILIATES. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""



# Standard Library
from dataclasses import dataclass
from typing import List, Optional, Set, Union

# Third Party
import numpy as np
import torch
import torch.multiprocessing
import queue
import os

# MegaPose
from megapose.datasets.object_dataset import RigidObjectDataset
from megapose.lib3d.transform import Transform
from megapose.lib3d.transform_ops import invert_transform_matrices
from megapose.utils.logging import get_logger

# Local Folder
from .panda3d_scene_renderer import Panda3dSceneRenderer
from .types import (
    CameraRenderingData,
    Panda3dCameraData,
    Panda3dLightData,
    Panda3dObjectData,
    Resolution,
)

logger = get_logger(__name__)


@dataclass
class RenderOutput:
    """
    rgb: (h, w, 3) uint8
    normals: (h, w, 3) uint8
    depth: (h, w, 1) float32
    """

    data_id: int
    rgb: Optional[np.ndarray]
    normals: Optional[np.ndarray]
    depth: Optional[np.ndarray]
    error: Optional[str] = None


@dataclass
class BatchRenderOutput:
    """
    rgb: (bsz, 3, h, w) float, values in [0, 1]
    normals: (bsz, 3, h, w) float, values in [0, 1]
    depth: (bsz, 1, h, w) float, in meters.
    """

    rgbs: torch.Tensor
    normals: Optional[torch.Tensor]
    depths: Optional[torch.Tensor]


@dataclass
class SceneData:
    camera_data: Panda3dCameraData
    light_datas: List[Panda3dLightData]
    object_datas: List[Panda3dObjectData]


@dataclass
class RenderArguments:
    data_id: int
    render_normals: bool
    render_depth: bool
    scene_data: SceneData


def worker_loop(
    worker_id: int,
    in_queue: torch.multiprocessing.Queue,
    out_queue: torch.multiprocessing.Queue,
    object_dataset: RigidObjectDataset,
    preload_labels: Set[str] = set(),
    startup_queue: Optional[torch.multiprocessing.Queue] = None,
) -> None:

    try:
        renderer = Panda3dSceneRenderer(
            asset_dataset=object_dataset,
            preload_labels=preload_labels,
        )
    except BaseException as exc:
        if startup_queue is not None:
            startup_queue.put(
                ("error", worker_id, f"{type(exc).__name__}: {exc}")
            )
        raise

    if startup_queue is not None:
        startup_queue.put(("ready", worker_id, os.getpid()))
    print(f"[RENDER WORKER READY] worker={worker_id} pid={os.getpid()}", flush=True)

    while True:
        render_args: Union[RenderArguments, None] = in_queue.get()
        if render_args is None:
            break

        scene_data = render_args.scene_data
        is_valid = (
            np.isfinite(scene_data.object_datas[0].TWO.toHomogeneousMatrix()).all()
            and np.isfinite(scene_data.camera_data.TWC.toHomogeneousMatrix()).all()
            and np.isfinite(scene_data.camera_data.K).all()
        )

        print(f"[RENDER JOB START] worker={worker_id} data_id={render_args.data_id}", flush=True)
        try:
            if is_valid:
                # Set copy_arrays=True so that the numpy
                # arrays are contiguous. This ensures that they
                # have non-negative strides and can be converted into
                # torch.tensors.
                renderings = renderer.render_scene(
                    object_datas=scene_data.object_datas,
                    camera_datas=[scene_data.camera_data],
                    light_datas=scene_data.light_datas,
                    render_normals=render_args.render_normals,
                    render_depth=render_args.render_depth,
                    copy_arrays=True,
                )
                renderings_ = renderings[0]
            else:
                h, w = scene_data.camera_data.resolution
                renderings_ = CameraRenderingData(
                    rgb=np.zeros((h, w, 3), dtype=np.uint8),
                    normals=np.zeros((h, w, 1), dtype=np.uint8),
                    depth=np.zeros((h, w, 1), dtype=np.float32),
                )
        except Exception as exc:
            out_queue.put(RenderOutput(
                data_id=render_args.data_id,
                rgb=None,
                normals=None,
                depth=None,
                error=f"{type(exc).__name__}: {exc}",
            ))
            print(f"[RENDER JOB FAILED] worker={worker_id} data_id={render_args.data_id}: {exc}", flush=True)
            continue

        # Keep rendered images as NumPy arrays.
        # Avoid Torch shared-memory allocation inside Panda3D workers.
        rgb_array = np.ascontiguousarray(renderings_.rgb).copy()

        normals_array = None
        if render_args.render_normals:
            normals_array = np.ascontiguousarray(
                renderings_.normals
            ).copy()

        depth_array = None
        if render_args.render_depth:
            depth_array = np.ascontiguousarray(
                renderings_.depth
            ).copy()

        output = RenderOutput(
            data_id=render_args.data_id,
            rgb=rgb_array,
            normals=normals_array,
            depth=depth_array,
        )

        del render_args
        out_queue.put(output)
        print(f"[RENDER JOB COMPLETE] worker={worker_id} data_id={output.data_id}", flush=True)

    logger.debug(f"Close worker: {worker_id}")


class Panda3dBatchRenderer:
    def __init__(
        self,
        object_dataset: RigidObjectDataset,
        n_workers: int = 8,
        preload_cache: bool = True,
        split_objects: bool = False,
    ):

        assert n_workers >= 1
        self._object_dataset = object_dataset
        self._n_workers = n_workers
        self._split_objects = split_objects

        # Initialize before starting workers so __del__ can
        # safely handle partially initialized instances.
        self._is_closed = False

        self._init_renderers(preload_cache)

    def make_scene_data(
        self,
        labels: List[str],
        TCO: torch.Tensor,
        K: torch.Tensor,
        light_datas: List[List[Panda3dLightData]],
        resolution: Resolution,
    ) -> List[SceneData]:
        """_summary_

        Args:
            labels (List[str]): _description_
            TCO (torch.Tensor): (bsz, 4, 4) float
            K (torch.Tensor): (bsz, 3, 3) float
            light_datas (List[List[Panda3dLightData]]): _description_
            resolution (Resolution): _description_

        Returns:
            List[SceneData]: _description_
        """
        bsz = TCO.shape[0]
        assert TCO.shape == (bsz, 4, 4)
        assert K.shape == (bsz, 3, 3)

        TCO = TCO.detach()
        TOC = invert_transform_matrices(TCO).cpu().numpy().astype(np.float32)
        K = K.cpu().numpy()
        TWO = Transform((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0))
        scene_datas = []
        for label_n, TOC_n, K_n, lights_n in zip(labels, TOC, K, light_datas):
            scene_data = SceneData(
                camera_data=Panda3dCameraData(
                    TWC=Transform(TOC_n),
                    K=K_n,
                    resolution=resolution,
                ),
                object_datas=[
                    Panda3dObjectData(
                        label=label_n,
                        TWO=TWO,
                    )
                ],
                light_datas=lights_n,
            )
            scene_datas.append(scene_data)
        return scene_datas

    def render(
        self,
        labels: List[str],
        TCO: torch.Tensor,
        K: torch.Tensor,
        light_datas: List[List[Panda3dLightData]],
        resolution: Resolution,
        render_depth: bool = False,
        render_mask: bool = False,
        render_normals: bool = False,
    ) -> BatchRenderOutput:

        if render_mask:
            raise NotImplementedError

        scene_datas = self.make_scene_data(labels, TCO, K, light_datas, resolution)
        bsz = len(scene_datas)

        # Rendered outputs must follow the input pose tensor device.
        device = TCO.device

        def numpy_to_device(array):
            tensor = torch.from_numpy(np.ascontiguousarray(array))

            if device.type == "cuda":
                tensor = tensor.pin_memory().to(
                    device,
                    non_blocking=True,
                )
            else:
                tensor = tensor.to(device)

            return tensor

        for n, scene_data_n in enumerate(scene_datas):
            render_args = RenderArguments(
                data_id=n,
                scene_data=scene_data_n,
                render_depth=render_depth,
                render_normals=render_normals,
            )

            in_queue = self._object_label_to_queue[scene_data_n.object_datas[0].label]
            in_queue.put(render_args)

        list_rgbs = [None for _ in np.arange(bsz)]
        list_depths = [None for _ in np.arange(bsz)]
        list_normals = [None for _ in np.arange(bsz)]

        for n in np.arange(bsz):
            try:
                renders = self._out_queue.get(timeout=90.0)
            except queue.Empty as exc:
                worker_states = [
                    f"pid={worker.pid}, alive={worker.is_alive()}, exitcode={worker.exitcode}"
                    for worker in self._renderers
                ]
                raise RuntimeError(
                    "Timed out waiting 90 seconds for Panda3D render output; "
                    + "; ".join(worker_states)
                ) from exc
            if renders.error:
                raise RuntimeError(f"Panda3D render worker failed: {renders.error}")
            data_id = renders.data_id
            list_rgbs[data_id] = renders.rgb
            if render_depth:
                list_depths[data_id] = renders.depth
            if render_normals:
                list_normals[data_id] = renders.normals
            del renders

        assert list_rgbs[0] is not None
        rgbs_np = np.ascontiguousarray(np.stack(list_rgbs))
        rgbs = numpy_to_device(rgbs_np)
        rgbs = rgbs.float().permute(0, 3, 1, 2) / 255

        if render_depth:
            assert list_depths[0] is not None
            depths_np = np.ascontiguousarray(np.stack(list_depths))
            depths = numpy_to_device(depths_np)
            depths = depths.float().permute(0, 3, 1, 2)
        else:
            depths = None

        if render_normals:
            assert list_normals[0] is not None
            normals_np = np.ascontiguousarray(np.stack(list_normals))
            normals = numpy_to_device(normals_np)
            normals = normals.float().permute(0, 3, 1, 2) / 255
        else:
            normals = None

        return BatchRenderOutput(
            rgbs=rgbs,
            depths=depths,
            normals=normals,
        )

    def _init_renderers(self, preload_cache: bool) -> None:
        object_labels = [obj.label for obj in self._object_dataset.list_objects]

        self._renderers: List[torch.multiprocessing.Process] = []
        # CUDA is initialized by MegaPose before the first render request.
        # Forking a Panda3D/OpenGL worker from that process can inherit unsafe
        # CUDA and graphics runtime state. Spawn each renderer in a clean process.
        mp_context = torch.multiprocessing.get_context("spawn")
        startup_queue = mp_context.Queue()

        if self._split_objects:
            self._in_queues: List[torch.multiprocessing.Queue] = [
                mp_context.Queue() for _ in range(self._n_workers)
            ]
            self._worker_id_to_queue = {n: self._in_queues[n] for n in range(self._n_workers)}
            object_labels_split = np.array_split(object_labels, self._n_workers)
            self._object_label_to_queue = dict()
            for n, split in enumerate(object_labels_split):
                for label in split:
                    self._object_label_to_queue[label] = self._in_queues[n]
        else:
            object_labels_split = [object_labels for _ in range(self._n_workers)]
            self._in_queues = [mp_context.Queue()]
            self._object_label_to_queue = {k: self._in_queues[0] for k in object_labels}
            self._worker_id_to_queue = {n: self._in_queues[0] for n in range(self._n_workers)}

        self._out_queue: torch.multiprocessing.Queue = mp_context.Queue()

        for n in range(self._n_workers):
            if preload_cache:
                preload_labels = set(object_labels_split[n].tolist())
            else:
                preload_labels = set()
            renderer_process = mp_context.Process(
                target=worker_loop,
                kwargs=dict(
                    worker_id=n,
                    in_queue=self._worker_id_to_queue[n],
                    out_queue=self._out_queue,
                    object_dataset=self._object_dataset,
                    preload_labels=preload_labels,
                    startup_queue=startup_queue,
                ),
            )
            renderer_process.start()
            self._renderers.append(renderer_process)
            print(
                f"[RENDER WORKER SPAWN] worker={n} pid={renderer_process.pid} "
                "start_method=spawn",
                flush=True,
            )

        # Do not allow inference to enter a 90-second render wait when a worker
        # failed during Panda3D/OpenGL initialization. Confirm every worker first.
        ready_workers = set()
        try:
            while len(ready_workers) < self._n_workers:
                try:
                    status = startup_queue.get(timeout=90.0)
                except queue.Empty as exc:
                    worker_states = [
                        f"worker={n}, pid={worker.pid}, alive={worker.is_alive()}, "
                        f"exitcode={worker.exitcode}"
                        for n, worker in enumerate(self._renderers)
                    ]
                    raise RuntimeError(
                        "Timed out waiting for Panda3D worker startup; "
                        + "; ".join(worker_states)
                    ) from exc

                state, worker_id, detail = status
                if state == "error":
                    raise RuntimeError(
                        f"Panda3D worker {worker_id} failed during startup: {detail}"
                    )
                if state != "ready":
                    raise RuntimeError(
                        f"Unexpected Panda3D worker startup status: {status!r}"
                    )
                ready_workers.add(worker_id)
        except Exception:
            for worker in self._renderers:
                if worker.is_alive():
                    worker.terminate()
                worker.join(timeout=2.0)
            raise
        finally:
            startup_queue.close()

    def stop(self) -> None:
        # Make shutdown idempotent, including calls from __del__.
        if getattr(self, "_is_closed", True):
            return

        self._is_closed = True

        log = globals().get("logger")
        if log is not None:
            log.debug("Stopping batch renderer...")

        renderers = getattr(self, "_renderers", [])
        worker_queues = getattr(self, "_worker_id_to_queue", {})

        # Ask workers to exit normally.
        for n in range(getattr(self, "_n_workers", 0)):
            try:
                worker_queues[n].put(None)
            except Exception:
                pass

        # Wait for normal shutdown; terminate only stalled workers.
        for renderer_process in renderers:
            try:
                renderer_process.join(timeout=5.0)

                if renderer_process.is_alive():
                    if log is not None:
                        log.warning(
                            "Renderer worker %s did not stop; terminating.",
                            renderer_process.pid,
                        )

                    renderer_process.terminate()
                    renderer_process.join(timeout=2.0)

            except Exception:
                pass

        # Close queues after workers have stopped.
        queues = getattr(self, "_in_queues", [])

        for queue in queues:
            try:
                queue.close()
            except Exception:
                pass

        out_queue = getattr(self, "_out_queue", None)

        if out_queue is not None:
            try:
                out_queue.close()
            except Exception:
                pass

        if log is not None:
            log.debug("Batch renderer is closed.")

    def __del__(self) -> None:
        # Interpreter shutdown may partially clear module globals.
        try:
            self.stop()
        except Exception:
            pass
