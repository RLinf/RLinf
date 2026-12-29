# Copyright 2025 The RLinf Authors.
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

import os
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional, Protocol, Union

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


class RolloutInfoReceiver(Protocol):
    """Optional environment capability for policy routing feedback."""

    def set_rollout_infos(self, infos: dict[str, torch.Tensor]) -> None:
        """Consume batched diagnostics before the associated actions execute."""


class TrajectoryInfoProvider(Protocol):
    """Optional environment capability for exporting trace-only step data."""

    def trajectory_info_spec(self) -> dict[str, torch.dtype]:
        """Declare info keys and dtypes; each value has leading axis num_envs."""


_tf = None


def _get_tensorflow():
    global _tf
    if _tf is None:
        try:
            import tensorflow as tf
        except ImportError as exc:  # pragma: no cover
            raise ImportError("tensorflow is required for crop_and_resize") from exc
        _tf = tf
    return _tf


def get_env_attr(env, name: str, default: Any = None) -> Any:
    """Fetch an attribute from a (possibly wrapped) gym/gymnasium env.

    Walks the wrapper stack so the attribute is found even when ``env`` is
    nested, e.g. ``CollectEpisode(RecordVideo(base_env))``.

    ``get_wrapper_attr`` is tried first, then the ``env`` chain is walked
    directly. The fallback is what handles wrappers over an env that is not a
    ``gymnasium.Env`` (world-model envs, for instance): ``get_wrapper_attr``
    recurses into the wrapped env and raises there because the base env does not
    define it.

    Args:
        env: The (possibly wrapped) environment.
        name: The attribute name to look up.
        default: Value returned when the attribute is not present.

    Returns:
        The resolved attribute, or ``default`` if it cannot be found.
    """
    if hasattr(env, "get_wrapper_attr"):
        try:
            return env.get_wrapper_attr(name)
        except AttributeError:
            pass

    inner = env
    while inner is not None:
        try:
            return getattr(inner, name)
        except AttributeError:
            inner = getattr(inner, "env", None)
    return default


def get_rollout_info_receiver(env: Any) -> Callable[[dict[str, torch.Tensor]], None]:
    """Require a routing-feedback receiver on an environment or its wrappers."""
    receiver = get_env_attr(env, "set_rollout_infos")
    if not callable(receiver):
        raise ValueError(
            f"Routing feedback requires {type(env).__name__} to implement "
            "set_rollout_infos(infos)."
        )
    return receiver


def to_tensor(
    array: Union[dict, torch.Tensor, np.ndarray, list, Any], device: str = "cpu"
) -> Union[dict, torch.Tensor, list, None]:
    """
    Copied from ManiSkill!
    Maps any given sequence to a torch tensor on the CPU/GPU. If physx gpu is not enabled then we use CPU, otherwise GPU, unless specified
    by the device argument. Also handles None inputs (or lists/arrays containing None) by returning None or a list of None/Tensors.

    Args:
        array: The data to map to a tensor
        device: The device to put the tensor on. By default this is None and to_tensor will put the device on the GPU if physx is enabled
            and CPU otherwise

    """
    if array is None:
        return None

    if isinstance(array, dict):
        return {k: to_tensor(v, device=device) for k, v in array.items()}
    elif isinstance(array, torch.Tensor):
        ret = array.to(device)
    elif isinstance(array, np.ndarray):
        if array.dtype == object:
            return [to_tensor(x, device=device) for x in array]

        if array.dtype == np.uint16:
            array = array.astype(np.int32)
        elif array.dtype == np.uint32:
            array = array.astype(np.int64)
        ret = torch.tensor(array).to(device)
    else:
        if isinstance(array, list) and any(x is None for x in array):
            return [to_tensor(x, device=device) for x in array]

        if (
            isinstance(array, list)
            and len(array) > 0
            and isinstance(array[0], np.ndarray)
        ):
            array = np.array(array)
            if array.dtype == object:
                return [to_tensor(x, device=device) for x in array]

        ret = torch.tensor(array, device=device)

    if ret.dtype == torch.float64:
        ret = ret.to(torch.float32)
    return ret


def recursive_to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    elif isinstance(obj, list):
        return [recursive_to_device(elem, device) for elem in obj]
    elif isinstance(obj, tuple):
        return tuple(recursive_to_device(elem, device) for elem in obj)
    elif isinstance(obj, dict):
        return {k: recursive_to_device(v, device) for k, v in obj.items()}
    else:
        return obj


def valid_action_mask_from_counts(counts: Any, chunk_size: int) -> torch.Tensor:
    """Build a ``[B, C]`` prefix mask from per-environment executed action counts.

    The count includes the episode-ending action. Later padded slots are false.
    """
    if isinstance(counts, torch.Tensor):
        count_tensor = counts.detach().to(dtype=torch.long)
    else:
        count_tensor = torch.as_tensor(np.asarray(counts), dtype=torch.long)
    if count_tensor.ndim == 0:
        count_tensor = count_tensor.unsqueeze(0)
    action_indices = torch.arange(chunk_size, device=count_tensor.device)
    return action_indices.unsqueeze(0) < count_tensor.unsqueeze(1)


def scatter_at_last_valid_step(
    values: torch.Tensor,
    chunk_size: int,
    counts: Any = None,
) -> torch.Tensor:
    """Place per-environment ``[B]`` values at each env's last executed slot.

    When ``counts`` is ``None``, values land on the final chunk index
    ``chunk_size - 1``. Environments with ``count <= 0`` remain zero/false.
    """
    out = torch.zeros(
        (values.shape[0], chunk_size),
        dtype=values.dtype,
        device=values.device,
    )
    if counts is None:
        if chunk_size > 0:
            out[:, -1] = values
        return out
    if chunk_size == 0:
        return out
    if isinstance(counts, torch.Tensor):
        count_tensor = counts.detach().to(device=values.device, dtype=torch.long)
    else:
        count_tensor = torch.as_tensor(
            np.asarray(counts), device=values.device, dtype=torch.long
        )
    count_tensor = count_tensor.reshape(values.shape[0]).clamp(min=0, max=chunk_size)
    rows = torch.arange(values.shape[0], device=values.device)
    indices = (count_tensor - 1).clamp(min=0)
    out[rows, indices] = torch.where(count_tensor > 0, values, torch.zeros_like(values))
    return out


def list_of_dict_to_dict_of_list(
    list_of_dict: list[dict[str, Any]],
) -> dict[str, list[Any]]:
    """
    Convert a list of dictionaries to a dictionary of lists.

    Args:
        list_of_dict: List of dictionaries with same keys

    Returns:
        Dictionary where each key maps to a list of values
    """
    if len(list_of_dict) == 0:
        return {}
    keys = list_of_dict[0].keys()
    output = {key: [] for key in keys}
    for data in list_of_dict:
        for key, item in data.items():
            assert key in output
            output[key].append(item)
    return output


def save_rollout_video(
    rollout_images: list[np.ndarray], output_dir: str, video_name: str, fps: int = 30
) -> None:
    """
    Saves an MP4 replay of an episode.

    Args:
        rollout_images: List of images from the episode
        output_dir: Directory to save the video
        video_name: Name of the output video file
        fps: Frames per second for the video
    """
    os.makedirs(output_dir, exist_ok=True)
    mp4_path = os.path.join(output_dir, f"{video_name}.mp4")
    try:
        import imageio
    except ImportError as exc:
        raise ImportError(
            "imageio is required to save rollout videos; install rlinf[embodied]."
        ) from exc

    video_writer = imageio.get_writer(mp4_path, fps=fps)
    for img in rollout_images:
        video_writer.append_data(img)
    video_writer.close()


def tile_images(
    images: list[Union[np.ndarray, torch.Tensor]], nrows: int = 1
) -> Union[np.ndarray, torch.Tensor]:
    """
    Copied from maniskill https://github.com/haosulab/ManiSkill
    Tile multiple images to a single image comprised of nrows and an appropriate number of columns to fit all the images.
    The images can also be batched (e.g. of shape (B, H, W, C)), but give images must all have the same batch size.

    if nrows is 1, images can be of different sizes. If nrows > 1, they must all be the same size.
    """
    # Sort images in descending order of vertical height
    batched = False
    if len(images[0].shape) == 4:
        batched = True
    if nrows == 1:
        images = sorted(images, key=lambda x: x.shape[0 + batched], reverse=True)

    columns: list[list[Union[np.ndarray, torch.Tensor]]] = []
    if batched:
        max_h = images[0].shape[1] * nrows
        cur_h = 0
        cur_w = images[0].shape[2]
    else:
        max_h = images[0].shape[0] * nrows
        cur_h = 0
        cur_w = images[0].shape[1]

    # Arrange images in columns from left to right
    column = []
    for im in images:
        if cur_h + im.shape[0 + batched] <= max_h and cur_w == im.shape[1 + batched]:
            column.append(im)
            cur_h += im.shape[0 + batched]
        else:
            columns.append(column)
            column = [im]
            cur_h, cur_w = im.shape[0 + batched : 2 + batched]
    columns.append(column)

    # Tile columns
    total_width = sum(x[0].shape[1 + batched] for x in columns)

    is_torch = False
    if torch is not None:
        is_torch = isinstance(images[0], torch.Tensor)

    output_shape = (max_h, total_width, 3)
    if batched:
        output_shape = (images[0].shape[0], max_h, total_width, 3)
    if is_torch:
        output_image = torch.zeros(output_shape, dtype=images[0].dtype)
    else:
        output_image = np.zeros(output_shape, dtype=images[0].dtype)
    cur_x = 0
    for column in columns:
        cur_w = column[0].shape[1 + batched]
        next_x = cur_x + cur_w
        if is_torch:
            column_image = torch.concatenate(column, dim=0 + batched)
        else:
            column_image = np.concatenate(column, axis=0 + batched)
        cur_h = column_image.shape[0 + batched]
        output_image[..., :cur_h, cur_x:next_x, :] = column_image
        cur_x = next_x
    return output_image


def put_text_on_image(
    image: np.ndarray, lines: list[str], max_width: int = 200
) -> np.ndarray:
    """
    Put text lines on an image with automatic line wrapping.

    Args:
        image: Input image as numpy array
        lines: List of text lines to add
        max_width: Maximum width for text wrapping
    """
    assert image.dtype == np.uint8, image.dtype
    image = image.copy()
    image = Image.fromarray(image)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=20)

    new_lines = []
    for line in lines:
        words = line.split()
        current_line = []

        for word in words:
            test_line = " ".join(current_line + [word])
            test_width = font.getlength(test_line)

            if test_width <= max_width:
                current_line.append(word)
            else:
                new_lines.append(" ".join(current_line))
                current_line = [word]
        if current_line:
            new_lines.append(" ".join(current_line))

    y = -10
    for line in new_lines:
        bbox = draw.textbbox((0, 0), text=line)
        textheight = bbox[3] - bbox[1]
        y += textheight + 10
        x = 10
        draw.text((x, y), text=line, fill=(0, 0, 0))
    return np.array(image)


def put_info_on_image(
    image: np.ndarray,
    info: dict[str, float],
    extras: Optional[list[str]] = None,
    overlay: bool = True,
) -> np.ndarray:
    """
    Put information dictionary and extra lines on an image.

    Args:
        image: Input image
        info: Dictionary of key-value pairs to display
        extras: Additional text lines to display
        overlay: Whether to overlay text on image
    """
    lines = [
        f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}"
        for k, v in info.items()
    ]
    if extras is not None:
        lines.extend(extras)
    return put_text_on_image(image, lines)


def crop_and_resize(image, crop_scale, batch_size):
    """
    Center-crops an image to have area `crop_scale` * (original image area), and then resizes back
    to original size. We use the same logic seen in the `dlimp` RLDS datasets wrapper to avoid
    distribution shift at test time.
    """
    tf = _get_tensorflow()

    assert image.shape.ndims == 3 or image.shape.ndims == 4
    expanded_dims = False
    if image.shape.ndims == 3:
        image = tf.expand_dims(image, axis=0)
        expanded_dims = True

    new_heights = tf.reshape(
        tf.clip_by_value(tf.sqrt(crop_scale), 0, 1), shape=(batch_size,)
    )
    new_widths = tf.reshape(
        tf.clip_by_value(tf.sqrt(crop_scale), 0, 1), shape=(batch_size,)
    )

    height_offsets = (1 - new_heights) / 2
    width_offsets = (1 - new_widths) / 2
    bounding_boxes = tf.stack(
        [
            height_offsets,
            width_offsets,
            height_offsets + new_heights,
            width_offsets + new_widths,
        ],
        axis=1,
    )

    image = tf.image.crop_and_resize(
        image, bounding_boxes, tf.range(batch_size), (224, 224)
    )

    if expanded_dims:
        image = image[0]

    return image


def center_crop_image(image):
    tf = _get_tensorflow()

    batch_size = 1
    crop_scale = 0.9

    image = tf.convert_to_tensor(np.array(image))
    orig_dtype = image.dtype

    image = tf.image.convert_image_dtype(image, tf.float32)
    image = crop_and_resize(image, crop_scale, batch_size)
    image = tf.clip_by_value(image, 0, 1)
    image = tf.image.convert_image_dtype(image, orig_dtype, saturate=True)

    image = Image.fromarray(image.numpy())
    image = image.convert("RGB")
    return image


def partition_success_seeds(
    success_seeds: torch.Tensor,
    *,
    base_seed: int,
    seed_offset: int,
    total_num_processes: int,
    num_group: int,
) -> torch.Tensor:
    """Shuffle success seeds globally and return the non-overlapping worker slice."""
    global_generator = torch.Generator()
    global_generator.manual_seed(base_seed)
    shuffled_indices = torch.randperm(success_seeds.numel(), generator=global_generator)
    shuffled_seeds = success_seeds[shuffled_indices]

    seeds_per_worker = shuffled_seeds.numel() // total_num_processes
    start = seed_offset * seeds_per_worker
    end = start + seeds_per_worker
    worker_seeds = shuffled_seeds[start:end]

    keep_count = (worker_seeds.numel() // num_group) * num_group
    return worker_seeds[:keep_count]


def parse_short_memory_config(
    short_memory: Mapping[str, Any] | None,
) -> tuple[int, int, float] | None:
    """Validate ``short_memory`` settings and return ``(num_frames, stride, fps)``."""
    if short_memory is None:
        return None
    num_frames = int(short_memory["num_frames"])
    stride = int(short_memory["stride"])
    fps = float(short_memory["fps"])
    if num_frames < 1 or stride < 1 or fps <= 0:
        raise ValueError(
            "short_memory requires num_frames >= 1, stride >= 1, and fps > 0, "
            f"got {short_memory}."
        )
    return num_frames, stride, fps


def resolve_skip_intermediate_renders(
    cfg: Any,
    *,
    default: bool = True,
) -> bool:
    """Resolve ``skip_intermediate_renders`` for a chunk-stepped simulator.

    Defaults to ``False`` when per-step observations are required by
    ``data_collection.enabled``, ``short_memory``, or eval video recording
    (``is_eval=True`` with ``video_cfg.save_video=True``). Raises
    ``ValueError`` if ``skip_intermediate_renders`` is explicitly set to
    ``True`` alongside ``data_collection.enabled`` or ``short_memory``.
    """
    from omegaconf import OmegaConf

    def _select(key: str) -> Any:
        if OmegaConf.is_config(cfg):
            return OmegaConf.select(cfg, key, default=None)
        if isinstance(cfg, Mapping):
            cur: Any = cfg
            for part in key.split("."):
                if not isinstance(cur, Mapping) or part not in cur:
                    return None
                cur = cur[part]
            return cur
        return None

    explicit = _select("skip_intermediate_renders")
    collect_enabled = bool(_select("data_collection.enabled") or False)
    short_memory = _select("short_memory")
    is_eval = bool(_select("is_eval") or False)
    save_video = bool(_select("video_cfg.save_video") or False)
    if explicit is not None:
        skip = bool(explicit)
        if skip and collect_enabled:
            raise ValueError(
                "data_collection.enabled requires skip_intermediate_renders=False "
                "to record observations for every control step."
            )
        if skip and short_memory is not None:
            raise ValueError(
                "short_memory requires skip_intermediate_renders=False "
                "to record every control step."
            )
        return skip
    if collect_enabled or short_memory is not None or (is_eval and save_video):
        return False
    return bool(default)


def disable_skip_intermediate_renders(env: Any) -> bool:
    """Disable intermediate render skipping on ``env`` or its wrapped base env.

    Walks the wrapper chain so wrappers that require per-step observations
    (such as :class:`CollectEpisode`) disable render skipping directly through
    the environment contract regardless of config flags.

    Returns:
        ``True`` if an underlying environment exposed ``skip_intermediate_renders``
        and it was updated to ``False``; ``False`` otherwise.
    """
    inner = env
    while inner is not None:
        if "skip_intermediate_renders" in getattr(inner, "__dict__", ()):
            inner.skip_intermediate_renders = False
            return True
        inner = getattr(inner, "env", None)
    return False


def _make_noop_robosuite_sensor(orig_sensor: Any) -> Callable[[Any], np.ndarray]:
    """Return a no-op robosuite sensor callable preserving ``__modality__``."""

    def _noop_sensor(_obs_cache: Any) -> np.ndarray:
        return np.empty((0,), dtype=np.uint8)

    modality = getattr(orig_sensor, "__modality__", None)
    if modality is not None:
        _noop_sensor.__modality__ = modality
    return _noop_sensor


def set_robosuite_camera_rendering(
    observables: Mapping[str, Any] | None,
    names: Sequence[str],
    enabled: bool,
    saved_sensors: dict[str, tuple[Any, Any]],
) -> None:
    """Toggle robosuite camera rendering without freezing observable clocks.

    Keeping ``obs._enabled = True`` and swapping ``obs._sensor`` to a no-op
    lets robosuite's ``Observable.update()`` keep advancing its internal
    sampling timer identically to baseline, so re-enabling on the target step
    renders at the exact same MuJoCo substep. Entries are keyed by observable
    object identity so a ``hard_reset`` that rebuilds observables never
    restores a stale sensor closure.
    """
    if observables is None:
        return
    for name in names:
        obs = observables.get(name)
        if obs is None:
            continue
        orig_sensor = getattr(obs, "_sensor", None)
        if callable(orig_sensor):
            if not enabled:
                saved = saved_sensors.get(name)
                if saved is None or saved[0] is not obs:
                    saved_sensors[name] = (obs, orig_sensor)
                    obs._sensor = _make_noop_robosuite_sensor(orig_sensor)
            else:
                saved = saved_sensors.pop(name, None)
                if saved is not None and saved[0] is obs:
                    obs._sensor = saved[1]
        else:
            obs._enabled = enabled


def restore_camera_rendering(env_target: Any) -> None:
    """Re-enable camera rendering in ``finally`` without masking an active error.

    When an exception is already unwinding (for example, a worker crash or RPC
    timeout that faulted the ``BatchVectorEnv`` pool), secondary errors from
    restoring rendering are suppressed so the original failure propagates.
    """
    if sys.exc_info()[0] is None:
        env_target.set_camera_rendering(True)
        return
    try:
        env_target.set_camera_rendering(True)
    except Exception:
        pass


def short_memory_window_capacity(num_frames: int, stride: int) -> int:
    """Return the ring-buffer capacity needed for ``num_frames`` at ``stride``."""
    return (num_frames - 1) * stride + 1


def sample_short_memory_frames(
    frames: Sequence[Any],
    num_frames: int,
    stride: int,
    fps: float,
    step_fn: Callable[[Any], int | float] | None = None,
) -> tuple[list[Any], int, np.ndarray, np.ndarray]:
    """Sample oldest-to-current strided frames with left-padding mask and offsets."""
    selected = list(frames)[::-stride][:num_frames]
    selected.reverse()
    missing = num_frames - len(selected)
    frame_mask = np.arange(num_frames) >= missing
    time_offsets = np.zeros(num_frames, dtype=np.float32)
    if selected:
        if step_fn is not None:
            current_step = step_fn(selected[-1])
            deltas = np.array(
                [step_fn(frame) - current_step for frame in selected],
                dtype=np.float32,
            )
        else:
            deltas = np.arange(-(len(selected) - 1), 1, dtype=np.float32) * stride
        time_offsets[missing:] = deltas / fps
    return selected, missing, frame_mask, time_offsets


def find_all_zero_image_views(obs: Any) -> dict[str, tuple[int, int]]:
    """Return ``{view_key: (zero_frames, total_frames)}`` for all-zero image views.

    Inspects canonical image entries declared by :attr:`PolicyObsSpec.IMAGE_KEYS`.
    Leading dimensions before the final three image axes are flattened so each
    individual ``(env, view)`` frame is checked independently.
    """
    if not isinstance(obs, Mapping):
        return {}

    from .policy_obs import PolicyObsSpec

    offending: dict[str, tuple[int, int]] = {}
    for key in PolicyObsSpec.IMAGE_KEYS:
        value = obs.get(key)
        if isinstance(value, torch.Tensor):
            if value.ndim < 3 or value.numel() == 0:
                continue
            frame_elems = value.shape[-3] * value.shape[-2] * value.shape[-1]
            flat = value.reshape(-1, frame_elems)
            zero_count = int((flat == 0).all(dim=1).sum().item())
            total = int(flat.shape[0])
        elif isinstance(value, np.ndarray):
            if value.ndim < 3 or value.size == 0:
                continue
            frame_elems = value.shape[-3] * value.shape[-2] * value.shape[-1]
            flat = value.reshape(-1, frame_elems)
            zero_count = int((flat == 0).all(axis=1).sum())
            total = int(flat.shape[0])
        else:
            continue
        if zero_count > 0:
            offending[key] = (zero_count, total)
    return offending


def warn_on_all_zero_images(
    obs: Any,
    *,
    context: str = "",
) -> dict[str, tuple[int, int]]:
    """Log an actionable warning if ``obs`` contains any all-zero image frame.

    Args:
        obs: Observation mapping returned by an environment reset.
        context: Optional short label (such as the environment class name)
            included in the warning message.

    Returns:
        Mapping of offending image keys to ``(zero_frames, total_frames)``;
        empty when every image frame contains at least one non-zero pixel.
    """
    offending = find_all_zero_image_views(obs)
    if not offending:
        return offending

    from rlinf.utils.logging import get_logger

    summary = ", ".join(
        f"{key}={zero}/{total}" for key, (zero, total) in offending.items()
    )
    backend_parts = [
        f"{var}={os.environ[var]}"
        for var in ("MUJOCO_GL", "PYOPENGL_PLATFORM")
        if os.environ.get(var)
    ]
    backend_hint = f" [{', '.join(backend_parts)}]" if backend_parts else ""
    scope = f" ({context})" if context else ""
    get_logger().warning(
        "All-zero (black) image frame(s) detected on initial reset%s%s: %s. "
        "Offscreen rendering may be returning blank frames silently "
        "(for example, due to GPU driver or multi-process EGL context "
        "interference). Check MUJOCO_GL/PYOPENGL_PLATFORM (try "
        "MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa), verify the GPU "
        "driver, or run a standalone EGL rendering check.",
        scope,
        backend_hint,
        summary,
    )
    return offending
