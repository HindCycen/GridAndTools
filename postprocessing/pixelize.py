"""
像素化管线 — Pixel Art Conversion Pipeline
============================================
将任意输入图像转换为像素艺术风格。

核心流程:
  1. 按比例放大中间工作区（4x），保留细节
  2. 调色板映射 + 抖动
  3. 降采样到 2x 目标尺寸（LANCZOS）
  4. 边缘检测与修复
  5. 最终 NEAREST 缩放到目标尺寸

此模块不需要 GPU。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image

from utils import logger, load_image, save_image
from .palette import Palette, load_palette, quantize_to_palette, check_palette_deviation
from .edge_fix import EdgeFixPipeline


# ── 管线配置 ──────────────────────────────────────────────────────────────────


@dataclass
class PixelateConfig:
    """像素化管线配置。"""

    target_size: int = 64
    intermediate_scale: int = 4
    palette_path: str = ""
    dither: bool = True
    dither_algorithm: str = "floyd_steinberg"
    edge_fix_enabled: bool = True
    remove_isolated_pixels: bool = True
    check_deviation: bool = True
    deviation_threshold: float = 40.0
    formula: str = "cie76"


# ── 像素化函数 ────────────────────────────────────────────────────────────────


def pixelate_image(
    image: Image.Image,
    palette: Palette,
    target_size: int = 64,
    intermediate_scale: int = 4,
    dither: bool = True,
    dither_algorithm: str = "floyd_steinberg",
    edge_fix_enabled: bool = True,
    remove_isolated_pixels: bool = True,
    check_dev: bool = True,
    deviation_threshold: float = 40.0,
    formula: str = "cie76",
) -> Image.Image:
    """
    将单张图像转换为像素艺术风格。

    参数:
        image: 输入图像（任意尺寸）
        palette: 目标调色板
        target_size: 最终像素尺寸（如 64 = 64×64）
        intermediate_scale: 中间工作区缩放倍数
        dither: 是否启用抖动
        dither_algorithm: 抖动算法
        edge_fix_enabled: 是否启用边缘修复
        remove_isolated_pixels: 是否清除孤立像素
        check_dev: 是否检查调色板偏离度
        deviation_threshold: 偏离阈值
        formula: 颜色距离公式

    返回:
        像素化后的图像（RGBA 模式）
    """
    # 确保 RGBA
    img = image.convert("RGBA")
    orig_size = img.size

    # ── 步骤 1: 分离 alpha ──
    alpha = img.getchannel("A")
    rgb = img.convert("RGB")

    # ── 步骤 2: 放大到中间工作区 ──
    work_size = target_size * intermediate_scale
    rgb_work = rgb.resize((work_size, work_size), Image.LANCZOS)

    # ── 步骤 3: 调色板映射 + 抖动 ──
    rgb_quantized = quantize_to_palette(
        rgb_work,
        palette,
        dither=dither,
        dither_algorithm=dither_algorithm,
        formula=formula,
    )

    # ── 步骤 4: 边缘修复（在中间尺寸上操作） ──
    if edge_fix_enabled:
        edge_pipeline = EdgeFixPipeline(
            remove_isolated_pixels=remove_isolated_pixels,
        )
        rgb_quantized = edge_pipeline.process(rgb_quantized)

    # ── 步骤 5: 降采样到 2x 目标尺寸 ──
    half_size = target_size * 2
    rgb_half = rgb_quantized.resize((half_size, half_size), Image.LANCZOS)

    # ── 步骤 6: 再降采样到最终尺寸（NEAREST 保持硬边） ──
    rgb_final = rgb_half.resize((target_size, target_size), Image.NEAREST)

    # ── 步骤 7: 处理透明度 ──
    # 将 alpha 通道也做像素化处理
    alpha_resized = alpha.resize((target_size, target_size), Image.LANCZOS)

    # 组合最终图像
    result = Image.merge("RGBA", (*rgb_final.split(), alpha_resized))

    # ── 步骤 8: 调色板偏离度检查 ──
    if check_dev:
        is_ok, avg_dev = check_palette_deviation(
            rgb_final, palette, threshold=deviation_threshold
        )
        if not is_ok:
            logger.warning(
                f"调色板偏离度 {avg_dev:.1f} 超过阈值 {deviation_threshold}，"
                f"建议重新生成或调整参数"
            )
        else:
            logger.info(f"调色板偏离度: {avg_dev:.1f} (阈值: {deviation_threshold})")

    logger.info(
        f"像素化完成: {orig_size[0]}×{orig_size[1]} → "
        f"{target_size}×{target_size}"
    )
    return result


def pixelate_batch(
    images: list[Image.Image],
    palette: Palette,
    target_size: int = 64,
    **kwargs,
) -> list[Image.Image]:
    """
    批量像素化。共享调色板和配置。

    参数:
        images: 输入图像列表
        palette: 调色板
        target_size: 目标尺寸
        **kwargs: 传递给 pixelate_image 的其他参数

    返回:
        像素化后的图像列表
    """
    results = []
    for i, img in enumerate(images):
        logger.info(f"像素化进度: {i + 1}/{len(images)}")
        result = pixelate_image(
            img,
            palette,
            target_size=target_size,
            **kwargs,
        )
        results.append(result)
    return results


# ── 高级管线 ──────────────────────────────────────────────────────────────────


class PixelatePipeline:
    """
    可配置的像素化管线，支持链式调用。
    """

    def __init__(self, config: Optional[PixelateConfig] = None):
        self.config = config or PixelateConfig()
        self._palette: Optional[Palette] = None

    def load_palette(self, path: Optional[str] = None) -> Palette:
        """加载调色板。"""
        palette_path = path or self.config.palette_path
        if not palette_path:
            # 尝试从默认位置加载
            from utils import PALETTE_FILE
            palette_path = str(PALETTE_FILE)
        self._palette = load_palette(palette_path)
        return self._palette

    @property
    def palette(self) -> Palette:
        if self._palette is None:
            self.load_palette()
        return self._palette  # type: ignore

    def process(self, image: Image.Image) -> Image.Image:
        """处理单张图像。"""
        return pixelate_image(
            image,
            self.palette,
            target_size=self.config.target_size,
            intermediate_scale=self.config.intermediate_scale,
            dither=self.config.dither,
            dither_algorithm=self.config.dither_algorithm,
            edge_fix_enabled=self.config.edge_fix_enabled,
            remove_isolated_pixels=self.config.remove_isolated_pixels,
            check_dev=self.config.check_deviation,
            deviation_threshold=self.config.deviation_threshold,
            formula=self.config.formula,
        )

    def process_batch(
        self,
        images: list[Image.Image],
        output_dir: Optional[Union[str, Path]] = None,
        names: Optional[list[str]] = None,
    ) -> list[Image.Image]:
        """
        批量处理并可选保存。

        参数:
            images: 输入图像列表
            output_dir: 保存目录（可选）
            names: 文件名列表（与 images 对应）

        返回:
            处理后的图像列表
        """
        results = self._process_with_progress(images)

        if output_dir and names:
            for img, name in zip(results, names):
                path = Path(output_dir) / name
                save_image(img, path)

        return results

    def _process_with_progress(self, images: list[Image.Image]) -> list[Image.Image]:
        results = []
        total = len(images)
        for i, img in enumerate(images):
            if total > 1:
                logger.info(f"进度: {i + 1}/{total}")
            results.append(self.process(img))
        return results

    def process_file(
        self,
        input_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
    ) -> Image.Image:
        """处理单个文件。"""
        img = load_image(input_path)
        result = self.process(img)
        if output_path:
            save_image(result, output_path)
        return result
