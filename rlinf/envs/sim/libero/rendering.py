# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sample LIBERO camera poses in physics workers and draw them in one worker."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from rlinf.utils.logging import get_logger

if TYPE_CHECKING:
    from robosuite.utils.binding_utils import MjRenderContextOffscreen, MjSim

logger = get_logger()


def _visual_arrays(sim: MjSim) -> tuple[np.ndarray, ...]:
    # MuJoCo's world transforms are already evaluated at the camera tick.
    # Recomputing them from end-of-step qpos moves the wrist camera in time.
    data, model = sim.data, sim.model
    return (
        data.geom_xpos,
        data.geom_xmat,
        data.site_xpos,
        data.site_xmat,
        data.cam_xpos,
        data.cam_xmat,
        data.light_xpos,
        data.light_xdir,
        data.xpos,
        data.xmat,
        data.xipos,
        data.ximat,
        model.geom_rgba,
        model.site_rgba,
    )


def capture_visuals(sim: MjSim) -> np.ndarray:
    """Copy the current rigid scene and visibility into one observable."""
    return np.concatenate([array.ravel() for array in _visual_arrays(sim)])


def _draw(
    context: MjRenderContextOffscreen,
    camera: str,
    width: int,
    height: int,
    depth: bool,
) -> np.ndarray | tuple[np.ndarray, np.ndarray] | None:
    """Draw one view and verify the same readback that supplies its pixels."""
    import mujoco

    # On affected EGL devices mjr_readPixels can return without writing its
    # output or setting a GL error. Include a known row outside the camera's
    # viewport so a legitimate dark scene is never mistaken for a failed read.
    rows = height + 1
    if width > context.con.offWidth or rows > context.con.offHeight:
        # Resize just the framebuffer. Rebuilding the context reloads all textures.
        mujoco.mjr_resizeOffscreen(
            max(width, context.con.offWidth),
            max(rows, context.con.offHeight),
            context.con,
        )
    camera_id = context.sim.model.camera_name2id(camera)
    context.render(width, height, camera_id=camera_id)
    mujoco.mjr_rectangle(mujoco.MjrRect(0, height, width, 1), 1, 0, 1, 1)
    rgb = np.empty((rows, width, 3), dtype=np.uint8)
    rgb[-1] = 0
    z = np.empty((rows, width), dtype=np.float32) if depth else None
    if z is not None:
        z[0, 0] = -1
    mujoco.mjr_readPixels(rgb, z, mujoco.MjrRect(0, 0, width, rows), context.con)
    if not (rgb[-1] == (255, 0, 255)).all() or (z is not None and z[0, 0] < 0):
        return None
    return rgb[:-1] if z is None else (rgb[:-1], z[:-1])


class RenderScenes:
    """Own one offscreen context per distinct model in the active batch."""

    def __init__(self, device_id: int, collision: bool, visual: bool) -> None:
        self._device_id = device_id
        self._geom_groups = (collision, visual)
        self._models: dict[int, str] = {}
        self._contexts: dict[str, MjRenderContextOffscreen] = {}

    def __contains__(self, index: int) -> bool:
        return index in self._models

    def update(self, models: dict[int, str]) -> None:
        """Replace changed models and release scenes after their last slot leaves."""
        self._models.update(models)
        active = set(self._models.values())
        for xml in self._contexts.keys() - active:
            self._release(xml)

    def prepare(self, index: int, values: np.ndarray) -> MjRenderContextOffscreen:
        """Bind the slot's model and restore its camera sample for rendering."""
        from robosuite.utils.binding_utils import MjRenderContextOffscreen, MjSim

        xml = self._models[index]
        if xml not in self._contexts:
            sim = MjSim.from_xml_string(xml)
            context = MjRenderContextOffscreen(sim, device_id=self._device_id)
            context.vopt.geomgroup[:2] = self._geom_groups
            self._contexts[xml] = context
        context = self._contexts[xml]
        context.gl_ctx.make_current()
        offset = 0
        for array in _visual_arrays(context.sim):
            end = offset + array.size
            array[:] = values[offset:end].reshape(array.shape)
            offset = end
        return context

    def render(
        self,
        index: int,
        values: np.ndarray,
        camera: str,
        width: int,
        height: int,
        depth: bool,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Retry one failed read with a fresh context and the same camera sample."""
        frame = _draw(self.prepare(index, values), camera, width, height, depth)
        if frame is None:
            logger.warning(
                "LIBERO camera %s in slot %d failed readback. Recreating the context.",
                camera,
                index,
            )
            self._release(self._models[index])
            frame = _draw(self.prepare(index, values), camera, width, height, depth)
            if frame is None:
                raise RuntimeError(
                    f"LIBERO camera {camera!r} in slot {index} failed readback twice. "
                    "Check for other EGL processes on this GPU or run with OSMesa."
                )
        return frame

    def _release(self, xml: str) -> None:
        import mujoco

        context = self._contexts.pop(xml)
        context.gl_ctx.make_current()
        # A failed readback can leave draws pending at context destruction.
        # Drain them at teardown without synchronizing the normal frame loop.
        try:
            mujoco.mjr_finish()
        finally:
            context.sim.free()

    def close(self) -> None:
        """Release all graphics resources in the process that created them."""
        self._models.clear()
        for xml in list(self._contexts):
            self._release(xml)
