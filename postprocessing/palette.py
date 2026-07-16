"""
调色板系统 — Palette System
============================
核心功能：
  1. 从 JSON 加载/定义调色板
  2. 将任意图像量化到目标调色板（支持抖动）
  3. 调色板颜色距离计算
  4. 调色板分析（主色提取、偏离度检查）

不依赖任何 GPU 库，仅用 Pillow + NumPy。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image

from utils import hex_to_rgb, rgb_to_hex, logger


# ── 数据结构 ──────────────────────────────────────────────────────────────────


@dataclass
class Palette:
    """调色板，包含一组命名颜色。"""

    name: str = "Untitled Palette"
    description: str = ""
    colors: dict[str, dict[str, str]] = field(default_factory=dict)
    _flat_rgb: Optional[list[tuple[int, int, int]]] = None
    _flat_names: Optional[list[tuple[str, str]]] = None  # [(category, name), ...]

    @property
    def flat_rgb(self) -> list[tuple[int, int, int]]:
        """获取展平后的 RGB 列表。"""
        if self._flat_rgb is None:
            self._flatten()
        return self._flat_rgb  # type: ignore

    @property
    def flat_count(self) -> int:
        """调色板颜色总数。"""
        return len(self.flat_rgb)

    @property
    def rgb_array(self) -> np.ndarray:
        """获取 (N, 3) 的 NumPy 数组。"""
        return np.array(self.flat_rgb, dtype=np.uint8)

    def _flatten(self) -> None:
        """将嵌套的颜色字典展平。"""
        rgb_list: list[tuple[int, int, int]] = []
        name_list: list[tuple[str, str]] = []
        for category, subcolors in self.colors.items():
            if isinstance(subcolors, dict):
                for name, hex_val in subcolors.items():
                    rgb_list.append(hex_to_rgb(hex_val))
                    name_list.append((category, name))
            elif isinstance(subcolors, str):
                # 直接是颜色值
                rgb_list.append(hex_to_rgb(subcolors))
                name_list.append((category, category))
        self._flat_rgb = rgb_list
        self._flat_names = name_list

    def get_hex_list(self) -> list[str]:
        """获取 #RRGGBB 格式的列表。"""
        return [rgb_to_hex(c) for c in self.flat_rgb]

    def to_json(self) -> dict:
        """序列化为 JSON 兼容字典。"""
        return {
            "name": self.name,
            "description": self.description,
            "colors": self.colors,
            "total_count": self.flat_count,
        }


# ── 加载 ──────────────────────────────────────────────────────────────────────


def load_palette(path: Union[str, Path]) -> Palette:
    """
    从 JSON 文件加载调色板。

    JSON 格式:
        {
            "name": "...",
            "description": "...",
            "colors": {
                "category_name": {
                    "color_name": "#RRGGBB",
                    ...
                },
                ...
            }
        }
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    palette = Palette(
        name=data.get("name", "Untitled"),
        description=data.get("description", ""),
        colors=data.get("colors", {}),
    )
    logger.info(f"调色板已加载: {palette.name} ({palette.flat_count} 色)")
    return palette


def flatten_palette(palette_json: dict) -> list[tuple[int, int, int]]:
    """（兼容旧接口）将嵌套调色板 JSON 展平为 RGB 列表。"""
    colors: list[tuple[int, int, int]] = []
    for category in palette_json.get("colors", {}).values():
        if isinstance(category, dict):
            for name, hex_color in category.items():
                colors.append(hex_to_rgb(hex_color))
    return colors


# ── 颜色距离 ──────────────────────────────────────────────────────────────────


def color_distance(
    c1: tuple[int, int, int],
    c2: tuple[int, int, int],
    formula: str = "cie76",
) -> float:
    """
    计算两种颜色的感知距离。

    支持:
      - "euclidean": 标准 RGB 欧氏距离（最快）
      - "weighted": 加权 RGB（人眼对绿色最敏感）
      - "cie76": CIE76 标准（ΔE*ab，使用 Lab 空间，最准确）
    """
    if formula == "euclidean":
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))

    elif formula == "weighted":
        # 人眼对绿色最敏感，蓝色最不敏感
        r = (c1[0] - c2[0]) ** 2
        g = (c1[1] - c2[1]) ** 2
        b = (c1[2] - c2[2]) ** 2
        return math.sqrt(3 * r + 4 * g + 2 * b) / 3

    elif formula == "cie76":
        # RGB → Lab 转换（简化版）
        def _linearize(v: float) -> float:
            v = v / 255.0
            return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

        def _rgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
            r, g, b = [_linearize(x) for x in rgb]
            # RGB → XYZ (D65)
            x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
            y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
            z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
            # XYZ → Lab
            xn, yn, zn = 0.95047, 1.0, 1.08883
            x, y, z = x / xn, y / yn, z / zn

            def _f(t: float) -> float:
                return t ** (1 / 3) if t > 0.008856 else (7.787 * t + 16 / 116)

            fx, fy, fz = _f(x), _f(y), _f(z)
            L = 116 * fy - 16
            a = 500 * (fx - fy)
            b = 200 * (fy - fz)
            return L, a, b

        l1, a1, b1 = _rgb_to_lab(c1)
        l2, a2, b2 = _rgb_to_lab(c2)
        return math.sqrt((l1 - l2) ** 2 + (a1 - a2) ** 2 + (b1 - b2) ** 2)

    else:
        raise ValueError(f"未知的距离公式: {formula}")


def nearest_color(
    color: tuple[int, int, int],
    palette: Union[Palette, list[tuple[int, int, int]]],
    formula: str = "cie76",
) -> tuple[int, int, int]:
    """
    在调色板中找到最近的颜色。

    参数:
        color: 目标 RGB 颜色
        palette: Palette 对象或 RGB 列表
        formula: 距离公式

    返回:
        调色板中最接近的 RGB 颜色
    """
    if isinstance(palette, Palette):
        colors = palette.flat_rgb
    else:
        colors = palette

    best = min(colors, key=lambda c: color_distance(color, c, formula))
    return best


# ── 量化 ──────────────────────────────────────────────────────────────────────


def _find_nearest_with_index(
    color: np.ndarray,
    palette_array: np.ndarray,
) -> int:
    """
    在调色板数组中找到最近颜色的索引（向量化实现）。

    参数:
        color: (3,) uint8 数组
        palette_array: (N, 3) uint8 数组

    返回:
        最近颜色的索引
    """
    diff = palette_array.astype(np.float64) - color.astype(np.float64)
    dist = np.sqrt(np.sum(diff ** 2, axis=1))
    return int(np.argmin(dist))


def quantize_to_palette(
    image: Image.Image,
    palette: Union[Palette, list[tuple[int, int, int]]],
    dither: bool = True,
    dither_algorithm: str = "floyd_steinberg",
    formula: str = "cie76",
) -> Image.Image:
    """
    将图像量化到目标调色板。

    参数:
        image: 输入 RGBA/RGB 图像
        palette: Palette 对象或 RGB 列表
        dither: 是否启用抖动
        dither_algorithm: "floyd_steinberg" | "bayer" | "none"
        formula: 颜色距离公式

    返回:
        量化后的图像（RGB 模式）
    """
    if isinstance(palette, Palette):
        palette_colors = palette.flat_rgb
    else:
        palette_colors = palette

    if not palette_colors:
        raise ValueError("调色板为空")

    palette_array = np.array(palette_colors, dtype=np.uint8)
    img = image.convert("RGB")
    pixels = np.array(img, dtype=np.uint8)
    h, w = pixels.shape[:2]
    result = np.zeros_like(pixels)

    if not dither or dither_algorithm == "none":
        # 无抖动：逐像素找最近色（向量化）
        for y in range(h):
            for x in range(w):
                idx = _find_nearest_with_index(pixels[y, x], palette_array)
                result[y, x] = palette_array[idx]

    elif dither_algorithm == "floyd_steinberg":
        # Floyd-Steinberg 误差扩散抖动
        pixels_float = pixels.astype(np.float32)
        for y in range(h):
            for x in range(w):
                old_pixel = pixels_float[y, x].copy()
                idx = _find_nearest_with_index(
                    np.clip(old_pixel, 0, 255).astype(np.uint8),
                    palette_array,
                )
                new_pixel = palette_array[idx].astype(np.float32)
                result[y, x] = new_pixel.astype(np.uint8)
                quant_error = old_pixel - new_pixel

                # 扩散误差到邻近像素
                if x + 1 < w:
                    pixels_float[y, x + 1] += quant_error * 7 / 16
                if y + 1 < h:
                    if x > 0:
                        pixels_float[y + 1, x - 1] += quant_error * 3 / 16
                    pixels_float[y + 1, x] += quant_error * 5 / 16
                    if x + 1 < w:
                        pixels_float[y + 1, x + 1] += quant_error * 1 / 16

    elif dither_algorithm == "bayer":
        # Bayer 有序抖动（8×8 矩阵）
        bayer_matrix = np.array([
            [0, 32, 8, 40, 2, 34, 10, 42],
            [48, 16, 56, 24, 50, 18, 58, 26],
            [12, 44, 4, 36, 14, 46, 6, 38],
            [60, 28, 52, 20, 62, 30, 54, 22],
            [3, 35, 11, 43, 1, 33, 9, 41],
            [51, 19, 59, 27, 49, 17, 57, 25],
            [15, 47, 7, 39, 13, 45, 5, 37],
            [63, 31, 55, 23, 61, 29, 53, 21],
        ], dtype=np.float32)
        bayer_matrix = bayer_matrix / 64.0 - 0.5  # 归一化到 [-0.5, 0.5]

        pixels_float = pixels.astype(np.float32)
        for y in range(h):
            for x in range(w):
                threshold = bayer_matrix[y % 8, x % 8] * 32  # 抖动强度
                adjusted = np.clip(pixels_float[y, x] + threshold, 0, 255)
                idx = _find_nearest_with_index(
                    adjusted.astype(np.uint8),
                    palette_array,
                )
                result[y, x] = palette_array[idx]
    else:
        raise ValueError(f"未知的抖动算法: {dither_algorithm}")

    return Image.fromarray(result, mode="RGB")


# ── 调色板分析 ────────────────────────────────────────────────────────────────


def analyze_image_palette(
    image: Image.Image,
    max_colors: int = 32,
) -> list[tuple[tuple[int, int, int], float]]:
    """
    分析图像的主要颜色。

    返回:
        [(R, G, B), 占比], ...] 按占比降序排列
    """
    img = image.convert("RGB")
    pixels = np.array(img).reshape(-1, 3)

    # K-Means 简化版：先统计唯一色再聚类
    unique_colors, counts = np.unique(pixels, axis=0, return_counts=True)
    total = counts.sum()

    # 按出现频率排序
    idx = np.argsort(-counts)
    result = []
    for i in idx[:max_colors]:
        color = tuple(unique_colors[i].tolist())
        ratio = float(counts[i]) / total
        result.append((color, ratio))

    return result


def check_palette_deviation(
    image: Image.Image,
    palette: Palette,
    threshold: float = 40.0,
    sample_ratio: float = 0.1,
) -> tuple[bool, float]:
    """
    检查图像颜色是否偏离调色板过远。

    参数:
        image: 输入图像
        palette: 目标调色板
        threshold: 平均偏离阈值（CIE76），超过则判定为偏离
        sample_ratio: 采样比例（0-1），加速用

    返回:
        (是否合规, 平均偏离值)
    """
    img = image.convert("RGB")
    pixels = np.array(img)

    # 采样
    h, w = pixels.shape[:2]
    if sample_ratio < 1.0:
        step = max(1, int(1 / sample_ratio))
        pixels = pixels.reshape(-1, 3)[::step]

    total_dist = 0.0
    count = 0
    for pixel in pixels:
        nearest = nearest_color(tuple(pixel), palette, formula="cie76")
        dist = color_distance(tuple(pixel), nearest, formula="cie76")
        total_dist += dist
        count += 1

    avg_deviation = total_dist / count
    is_ok = avg_deviation <= threshold
    return is_ok, avg_deviation
