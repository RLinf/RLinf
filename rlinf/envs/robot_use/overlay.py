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

"""Lightweight visual overlay and lossless PNG helpers for Robot-Use environments.

Kept strictly free of ``torch``, ``ray``, and simulator imports so Robot-Use
``EnvServer`` backends can run inside minimal isolated simulator venvs.
"""

from __future__ import annotations

import base64
import io
from typing import Any

__all__ = [
    "draw_coord_ruler",
    "encode_rgb_to_png_b64",
]


def encode_rgb_to_png_b64(image: Any, *, compress_level: int | None = None) -> str:
    """Losslessly encode an HxWx3 uint8 RGB array (or PIL Image) to base64 PNG."""
    import numpy as np
    from PIL import Image

    if isinstance(image, Image.Image):
        pil_img = image if image.mode == "RGB" else image.convert("RGB")
    else:
        arr = np.asarray(image)
        pil_img = Image.fromarray(arr)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
    buf = io.BytesIO()
    save_kwargs: dict[str, Any] = {"format": "PNG"}
    if compress_level is not None:
        save_kwargs["compress_level"] = int(compress_level)
    pil_img.save(buf, **save_kwargs)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def draw_coord_ruler(
    rgb: Any,
    *,
    u_min: float = 0.0,
    u_max: float = 1000.0,
    v_min: float = 0.0,
    v_max: float = 1000.0,
) -> Any:
    """Overlay a lightweight 0..1000 border coordinate ruler on an RGB image."""
    import numpy as np
    from PIL import Image, ImageDraw

    pil = (
        rgb.convert("RGB")
        if isinstance(rgb, Image.Image)
        else Image.fromarray(rgb).convert("RGB")
    )
    w, h = pil.size
    draw = ImageDraw.Draw(pil, "RGBA")
    top_h = min(14, h)
    left_w = min(24, w)
    draw.rectangle([0, 0, w, top_h], fill=(0, 0, 0, 150))
    if h > top_h:
        draw.rectangle([0, top_h, left_w, h], fill=(0, 0, 0, 150))

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = int(round(frac * (w - 1)))
        u_val = int(round(u_min + frac * (u_max - u_min)))
        draw.line([(x, 0), (x, 18)], fill=(255, 255, 0, 230), width=1)
        tx = min(max(x + 2, 2), w - 28)
        draw.text((tx, 2), str(u_val), fill=(255, 255, 0, 255))

        y = int(round(frac * (h - 1)))
        v_val = int(round(v_min + frac * (v_max - v_min)))
        draw.line([(0, y), (26, y)], fill=(255, 255, 0, 230), width=1)
        ty = min(max(y + 2, 16), h - 12)
        draw.text((2, ty), str(v_val), fill=(255, 255, 0, 255))

    for frac in (0.25, 0.5, 0.75):
        x = int(round(frac * (w - 1)))
        y = int(round(frac * (h - 1)))
        draw.line([(x, h - 8), (x, h - 1)], fill=(255, 255, 0, 200), width=1)
        draw.line([(w - 8, y), (w - 1, y)], fill=(255, 255, 0, 200), width=1)

    return np.asarray(pil, dtype=np.uint8)
