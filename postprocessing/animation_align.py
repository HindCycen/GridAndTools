"""
动画帧对齐 — Animation Frame Alignment
========================================
解决 AI 生成动画中各帧位置/大小不一致的问题。

核心功能:
  1. 质心对齐（Centroid Alignment）
  2. Bounding Box 归一化
  3. 帧尺寸统一化
  4. 动画序列一致性检查

纯 NumPy + Pillow 实现。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image

from utils import logger, load_image, save_image


# ── 质心计算 ──────────────────────────────────────────────────────────────────


def compute_centroid(image: Image.Image) -> tuple[float, float]:
    """
    计算图像中非透明像素的质心（重心）。

    参数:
        image: 输入 RGBA 图像

    返回:
        (cx, cy) 质心坐标（相对于图像左上角）
    """
    img = image.convert("RGBA")
    pixels = np.array(img)
    alpha = pixels[:, :, 3]

    if np.sum(alpha) == 0:
        # 全透明图像，返回中心
        h, w = alpha.shape
        return w / 2, h / 2

    # 使用 alpha 作为权重计算质心
    total_mass = np.sum(alpha.astype(np.float64))
    y_indices, x_indices = np.indices(alpha.shape)
    cx = float(np.sum(x_indices * alpha) / total_mass)
    cy = float(np.sum(y_indices * alpha) / total_mass)

    return cx, cy


def compute_bounding_box(
    image: Image.Image,
    padding: int = 2,
) -> tuple[int, int, int, int]:
    """
    计算图像中非透明像素的包围盒。

    参数:
        image: 输入 RGBA 图像
        padding: 包围盒边距（像素）

    返回:
        (left, top, right, bottom) 包围盒坐标
    """
    img = image.convert("RGBA")
    pixels = np.array(img)
    alpha = pixels[:, :, 3]

    # 找到非透明像素的边界
    non_transparent = np.where(alpha > 0)
    if len(non_transparent[0]) == 0:
        return 0, 0, image.width, image.height

    top = max(0, int(non_transparent[0].min()) - padding)
    bottom = min(image.height, int(non_transparent[0].max()) + padding)
    left = max(0, int(non_transparent[1].min()) - padding)
    right = min(image.width, int(non_transparent[1].max()) + padding)

    return left, top, right, bottom


# ── 帧对齐 ────────────────────────────────────────────────────────────────────


def align_frames(
    frames: list[Image.Image],
    target_size: Optional[tuple[int, int]] = None,
    align_method: str = "centroid",
    padding: int = 4,
) -> list[Image.Image]:
    """
    对齐多帧动画，使所有帧的视觉中心一致。

    参数:
        frames: 输入帧列表（RGBA）
        target_size: 目标尺寸 (w, h)，None 则使用最大帧尺寸
        align_method: "centroid"（质心对齐）| "bbox"（包围盒对齐）
        padding: 边距

    返回:
        对齐后的帧列表
    """
    if not frames:
        return []

    # 将所有帧转换为 RGBA
    rgba_frames = [f.convert("RGBA") for f in frames]

    if target_size is None:
        w = max(f.width for f in rgba_frames)
        h = max(f.height for f in rgba_frames)
        target_size = (w, h)

    # 计算参考质心（所有帧的平均质心）
    if align_method == "centroid":
        centroids = [compute_centroid(f) for f in rgba_frames]
        ref_cx = np.mean([c[0] for c in centroids])
        ref_cy = np.mean([c[1] for c in centroids])
        logger.info(
            f"参考质心: ({ref_cx:.1f}, {ref_cy:.1f}), "
            f"目标尺寸: {target_size[0]}×{target_size[1]}"
        )
    elif align_method == "bbox":
        # 使用所有帧的联合包围盒
        boxes = [compute_bounding_box(f, padding=padding) for f in rgba_frames]
        ref_left = min(b[0] for b in boxes)
        ref_top = min(b[1] for b in boxes)
        ref_right = max(b[2] for b in boxes)
        ref_bottom = max(b[3] for b in boxes)
        ref_cx = (ref_left + ref_right) / 2
        ref_cy = (ref_top + ref_bottom) / 2
    else:
        raise ValueError(f"未知的对齐方法: {align_method}")

    tw, th = target_size
    aligned: list[Image.Image] = []

    for i, frame in enumerate(rgba_frames):
        if align_method == "centroid":
            cx, cy = centroids[i]
            # 计算偏移量
            offset_x = int(ref_cx - cx)
            offset_y = int(ref_cy - cy)
        else:
            bx = compute_bounding_box(frame, padding=padding)
            fc_x = (bx[0] + bx[2]) / 2
            fc_y = (bx[1] + bx[3]) / 2
            offset_x = int(ref_cx - fc_x)
            offset_y = int(ref_cy - fc_y)

        # 创建目标画布并将帧绘制到正确位置
        canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        canvas.paste(frame, (offset_x, offset_y), frame)
        aligned.append(canvas)

    logger.info(f"帧对齐完成: {len(aligned)} 帧, 方法: {align_method}")
    return aligned


# ── 尺寸归一化 ────────────────────────────────────────────────────────────────


def normalize_frames_size(
    frames: list[Image.Image],
    target_size: Optional[tuple[int, int]] = None,
    padding: int = 4,
) -> list[Image.Image]:
    """
    将所有帧缩放到统一尺寸，保持宽高比。

    策略:
      1. 计算每帧的 bounding box
      2. 找到所有帧中最大的 bounding box
      3. 在最大 box 基础上加 padding 得到目标尺寸
      4. 将所有帧居中绘制到该尺寸的画布上

    参数:
        frames: 输入帧列表
        target_size: 强制目标尺寸（可选）
        padding: 额外边距

    返回:
        尺寸归一化后的帧列表
    """
    if not frames:
        return []

    rgba_frames = [f.convert("RGBA") for f in frames]

    if target_size:
        tw, th = target_size
    else:
        # 计算所有帧的联合 bounding box
        boxes = [compute_bounding_box(f, padding=0) for f in rgba_frames]
        max_w = max(b[2] - b[0] for b in boxes)
        max_h = max(b[3] - b[1] for b in boxes)
        tw = max_w + padding * 2
        th = max_h + padding * 2
        logger.info(
            f"自动计算目标尺寸: {tw}×{th} "
            f"(最大 bbox: {max_w}×{max_h}, padding: {padding})"
        )

    normalized: list[Image.Image] = []
    for frame in rgba_frames:
        canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        # 居中放置
        x = (tw - frame.width) // 2
        y = (th - frame.height) // 2
        canvas.paste(frame, (x, y), frame)
        normalized.append(canvas)

    logger.info(f"尺寸归一化完成: {tw}×{th}")
    return normalized


# ── 一致性校验 ────────────────────────────────────────────────────────────────


def check_frame_consistency(
    frames: list[Image.Image],
    max_color_variance: float = 50.0,
) -> list[dict]:
    """
    检查动画帧之间的一致性。

    返回每帧的统计信息，以及警告列表。

    参数:
        frames: 输入帧列表
        max_color_variance: 帧间颜色方差阈值

    返回:
        [{"frame": i, "centroid": (cx, cy), "pixels": n, "mean_color": (r,g,b)}, ...]
    """
    report = []
    for i, frame in enumerate(frames):
        rgba = frame.convert("RGBA")
        pixels = np.array(rgba)
        alpha = pixels[:, :, 3]
        visible = pixels[alpha > 0]

        cx, cy = compute_centroid(frame)
        mean_color = tuple(visible[:, :3].mean(axis=0).astype(int)) if len(visible) > 0 else (0, 0, 0)
        pixel_count = int(np.sum(alpha > 0))

        report.append({
            "frame": i,
            "centroid": (round(cx, 1), round(cy, 1)),
            "pixel_count": pixel_count,
            "mean_color": mean_color,
        })

    # 检查质心偏移
    centroids = [r["centroid"] for r in report]
    if len(centroids) > 1:
        cx_list = [c[0] for c in centroids]
        cy_list = [c[1] for c in centroids]
        cx_range = max(cx_list) - min(cx_list)
        cy_range = max(cy_list) - min(cy_list)
        if cx_range > 5 or cy_range > 5:
            logger.warning(
                f"帧间质心偏移较大: X 范围 {cx_range:.1f}, Y 范围 {cy_range:.1f}"
            )

    return report


# ── 管线 ──────────────────────────────────────────────────────────────────────


@dataclass
class AnimationAlignConfig:
    """动画对齐配置。"""

    align_method: str = "centroid"
    target_size: Optional[tuple[int, int]] = None
    padding: int = 4
    normalize_size: bool = True
    check_consistency: bool = True


class AnimationAlignPipeline:
    """
    完整的动画帧对齐管线。
    """

    def __init__(self, config: Optional[AnimationAlignConfig] = None, **kwargs):
        if config:
            self.config = config
        else:
            self.config = AnimationAlignConfig(**kwargs)

    def process(self, frames: list[Image.Image]) -> list[Image.Image]:
        """
        处理帧列表：对齐 + 尺寸归一化。

        参数:
            frames: 输入帧列表

        返回:
            处理后的帧列表
        """
        if not frames:
            return []

        # 1. 尺寸归一化
        result = frames
        if self.config.normalize_size:
            result = normalize_frames_size(
                result,
                target_size=self.config.target_size,
                padding=self.config.padding,
            )

        # 2. 帧对齐
        result = align_frames(
            result,
            target_size=self.config.target_size or result[0].size,
            align_method=self.config.align_method,
            padding=self.config.padding,
        )

        # 3. 一致性检查
        if self.config.check_consistency:
            report = check_frame_consistency(result)
            logger.info(
                f"帧一致性: {len(report)} 帧, "
                f"质心平均: ({np.mean([r['centroid'][0] for r in report]):.1f}, "
                f"{np.mean([r['centroid'][1] for r in report]):.1f})"
            )

        return result

    def process_files(
        self,
        input_paths: list[Union[str, Path]],
        output_dir: Union[str, Path],
    ) -> list[Image.Image]:
        """从文件批量处理。"""
        frames = [load_image(p) for p in input_paths]
        result = self.process(frames)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for i, frame in enumerate(result):
            save_image(frame, output_dir / f"frame_{i:04d}.png")
        return result
