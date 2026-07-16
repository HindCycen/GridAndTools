"""
边缘修复管线 — Edge Fix Pipeline
==================================
解决 Pillow 像素化过程中出现的边缘伪影问题。

核心功能:
  1. Sobel/Canny 边缘检测
  2. 子像素抗锯齿（Sub-pixel Anti-aliasing）
  3. 孤立像素清理（去除 1×1 噪点）
  4. 3×3 中值滤波平滑

纯 NumPy + Pillow 实现，不依赖 OpenCV。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image

from utils import logger


# ── 边缘检测 ──────────────────────────────────────────────────────────────────


def _sobel_operator(pixels: np.ndarray) -> np.ndarray:
    """
    Sobel 边缘检测。

    参数:
        pixels: (H, W) 灰度数组，值域 [0, 255]

    返回:
        (H, W) 边缘强度数组，值域 [0, 255]
    """
    # Sobel X 核
    kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    # Sobel Y 核
    kernel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    h, w = pixels.shape
    padded = np.pad(pixels.astype(np.float32), 1, mode="edge")
    grad_x = np.zeros((h, w), dtype=np.float32)
    grad_y = np.zeros((h, w), dtype=np.float32)

    for i in range(h):
        for j in range(w):
            region = padded[i : i + 3, j : j + 3]
            grad_x[i, j] = np.sum(region * kernel_x)
            grad_y[i, j] = np.sum(region * kernel_y)

    magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
    magnitude = np.clip(magnitude, 0, 255)
    return magnitude.astype(np.uint8)


def _canny_edge_detection(
    pixels: np.ndarray,
    low_threshold: float = 30,
    high_threshold: float = 90,
) -> np.ndarray:
    """
    简化的 Canny 边缘检测。

    参数:
        pixels: (H, W) 灰度数组
        low_threshold: 低阈值
        high_threshold: 高阈值

    返回:
        (H, W) 二值边缘图（0 或 255）
    """
    # 1. 高斯模糊
    from scipy.ndimage import gaussian_filter

    blurred = gaussian_filter(pixels.astype(np.float32), sigma=1.0)

    # 2. Sobel 梯度
    magnitude = _sobel_operator(blurred.clip(0, 255).astype(np.uint8))

    # 3. 非极大值抑制（简化）
    h, w = magnitude.shape
    suppressed = np.zeros_like(magnitude)
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            region = magnitude[i - 1 : i + 2, j - 1 : j + 2]
            center = magnitude[i, j]
            # 简单比较：如果中心是局部最大值则保留
            if center >= np.max(region):
                suppressed[i, j] = center

    # 4. 双阈值
    strong = (suppressed >= high_threshold).astype(np.uint8) * 255
    weak = ((suppressed >= low_threshold) & (suppressed < high_threshold)).astype(
        np.uint8
    )

    # 5. 边缘跟踪（简化：保留强边缘和与强边缘相连的弱边缘）
    edges = strong.copy()
    # 多次膨胀连接弱边缘
    from scipy.ndimage import binary_dilation

    kernel = np.ones((3, 3), dtype=bool)
    dilated = binary_dilation(strong > 0, kernel, iterations=2)
    edges = ((dilated) & (weak > 0)).astype(np.uint8) * 255
    edges = np.maximum(edges, strong)

    return edges.astype(np.uint8)


def detect_edges(
    image: Image.Image,
    method: str = "sobel",
    low_threshold: float = 30,
    high_threshold: float = 90,
) -> Image.Image:
    """
    检测图像边缘。

    参数:
        image: 输入 RGB 图像
        method: "sobel" | "canny"
        low_threshold: Canny 低阈值
        high_threshold: Canny 高阈值

    返回:
        灰度边缘图
    """
    gray = image.convert("L")
    pixels = np.array(gray, dtype=np.uint8)

    if method == "sobel":
        edges = _sobel_operator(pixels)
    elif method == "canny":
        try:
            edges = _canny_edge_detection(pixels, low_threshold, high_threshold)
        except ImportError:
            logger.warning("scipy 未安装，回退到 Sobel 边缘检测")
            edges = _sobel_operator(pixels)
    else:
        raise ValueError(f"未知的边缘检测方法: {method}")

    return Image.fromarray(edges, mode="L")


# ── 孤立像素清理 ──────────────────────────────────────────────────────────────


def _find_isolated_pixels(
    pixels: np.ndarray,
    threshold: int = 2,
) -> np.ndarray:
    """
    查找孤立像素（与周围颜色都不同的像素点）。

    参数:
        pixels: (H, W, 3) RGB 数组
        threshold: 认为"不同"的最小颜色距离

    返回:
        (H, W) 布尔掩码，True 表示该像素孤立
    """
    h, w = pixels.shape[:2]
    mask = np.zeros((h, w), dtype=bool)

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            center = pixels[y, x].astype(np.int16)
            neighbors = pixels[y - 1 : y + 2, x - 1 : x + 2].astype(np.int16)
            # 排除中心自身
            neighbor_mask = np.ones((3, 3), dtype=bool)
            neighbor_mask[1, 1] = False
            neighbor_pixels = neighbors[neighbor_mask]

            # 计算中心与所有邻居的距离
            diffs = np.sqrt(np.sum((neighbor_pixels - center) ** 2, axis=1))
            similar_count = np.sum(diffs < threshold)

            if similar_count == 0:
                mask[y, x] = True

    return mask


def clean_isolated_pixels(
    image: Image.Image,
    threshold: int = 30,
    max_iterations: int = 3,
) -> Image.Image:
    """
    清理图像中的孤立像素（噪点）。

    用多数邻居的颜色替换孤立像素。

    参数:
        image: 输入 RGB 图像
        threshold: 颜色距离阈值
        max_iterations: 最大迭代次数

    返回:
        清理后的图像
    """
    pixels = np.array(image.convert("RGB"), dtype=np.uint8)
    h, w = pixels.shape[:2]

    for iteration in range(max_iterations):
        mask = _find_isolated_pixels(pixels, threshold=threshold)
        isolated_count = np.sum(mask)

        if isolated_count == 0:
            break

        # 用邻居的中位数替换
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                if mask[y, x]:
                    neighbors = pixels[y - 1 : y + 2, x - 1 : x + 2]
                    # 计算邻居的中位数颜色
                    median_color = np.median(
                        neighbors.reshape(-1, 3), axis=0
                    ).astype(np.uint8)
                    pixels[y, x] = median_color

        logger.info(
            f"孤立像素清理: 第 {iteration + 1} 次迭代, "
            f"清理了 {isolated_count} 个像素"
        )

    return Image.fromarray(pixels, mode="RGB")


# ── 子像素抗锯齿 ──────────────────────────────────────────────────────────────


def _subpixel_aa(
    pixels: np.ndarray,
    edges: np.ndarray,
    strength: float = 0.5,
) -> np.ndarray:
    """
    子像素抗锯齿：在边缘处混合相邻颜色。

    参数:
        pixels: (H, W, 3) RGB 数组
        edges: (H, W) 边缘强度图
        strength: 混合强度 (0-1)

    返回:
        处理后的 (H, W, 3) 数组
    """
    result = pixels.copy().astype(np.float32)
    h, w = pixels.shape[:2]

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            edge_strength = edges[y, x] / 255.0
            if edge_strength < 0.1:
                continue

            # 获取 3×3 邻域的颜色均值
            neighbors = pixels[y - 1 : y + 2, x - 1 : x + 2].astype(np.float32)
            mean_color = np.mean(neighbors.reshape(-1, 3), axis=0)

            # 加权混合
            alpha = edge_strength * strength
            result[y, x] = pixels[y, x] * (1 - alpha) + mean_color * alpha

    return np.clip(result, 0, 255).astype(np.uint8)


# ── 中值滤波 ──────────────────────────────────────────────────────────────────


def median_filter(
    image: Image.Image,
    kernel_size: int = 3,
) -> Image.Image:
    """
    中值滤波平滑图像，去除椒盐噪点。

    参数:
        image: 输入图像
        kernel_size: 卷积核大小（必须是奇数）

    返回:
        滤波后的图像
    """
    if kernel_size % 2 == 0:
        raise ValueError(f"卷积核大小必须是奇数，收到 {kernel_size}")

    pixels = np.array(image.convert("RGB"), dtype=np.uint8)
    h, w = pixels.shape[:2]
    pad = kernel_size // 2
    result = np.zeros_like(pixels)

    padded = np.pad(pixels, ((pad, pad), (pad, pad), (0, 0)), mode="edge")

    for y in range(h):
        for x in range(w):
            region = padded[y : y + kernel_size, x : x + kernel_size]
            result[y, x] = np.median(region.reshape(-1, 3), axis=0).astype(np.uint8)

    return Image.fromarray(result, mode="RGB")


# ── 管线 ──────────────────────────────────────────────────────────────────────


@dataclass
class EdgeFixConfig:
    """边缘修复配置。"""

    edge_detection_method: str = "sobel"
    remove_isolated_pixels: bool = True
    isolated_pixel_threshold: int = 30
    isolated_pixel_iterations: int = 3
    subpixel_aa_enabled: bool = True
    subpixel_aa_strength: float = 0.5
    median_filter_enabled: bool = True
    median_filter_kernel: int = 3


class EdgeFixPipeline:
    """
    完整的边缘修复管线。
    """

    def __init__(self, config: Optional[EdgeFixConfig] = None, **kwargs):
        if config:
            self.config = config
        else:
            self.config = EdgeFixConfig(**kwargs)

    def process(self, image: Image.Image) -> Image.Image:
        """
        对图像应用完整的边缘修复管线。

        参数:
            image: 输入 RGB 图像

        返回:
            修复后的图像
        """
        img = image.convert("RGB")
        pixels = np.array(img, dtype=np.uint8)

        # 1. 边缘检测（用于后续步骤）
        edges = None
        if self.config.subpixel_aa_enabled:
            edge_img = detect_edges(
                img,
                method=self.config.edge_detection_method,
            )
            edges = np.array(edge_img, dtype=np.uint8)

        # 2. 子像素抗锯齿
        if self.config.subpixel_aa_enabled and edges is not None:
            pixels = _subpixel_aa(
                pixels, edges, strength=self.config.subpixel_aa_strength
            )
            img = Image.fromarray(pixels, mode="RGB")

        # 3. 中值滤波
        if self.config.median_filter_enabled:
            img = median_filter(img, kernel_size=self.config.median_filter_kernel)

        # 4. 孤立像素清理
        if self.config.remove_isolated_pixels:
            img = clean_isolated_pixels(
                img,
                threshold=self.config.isolated_pixel_threshold,
                max_iterations=self.config.isolated_pixel_iterations,
            )

        logger.info("边缘修复完成")
        return img
