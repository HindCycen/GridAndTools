"""
精灵表拼接 — Sprite Sheet Assembly
====================================
将多帧动画拼接为精灵表（Sprite Sheet），
并生成 Godot 可读取的元数据。

支持布局:
  - horizontal: 所有帧水平排列
  - vertical: 所有帧垂直排列
  - grid: 按行列网格排列
  - custom: 自定义行列数

纯 Pillow 实现。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Union

from PIL import Image

from utils import logger, save_image


class SpriteSheetLayout(str, Enum):
    """精灵表布局模式。"""

    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"
    GRID = "grid"
    CUSTOM = "custom"


# ── 数据类 ──────────────────────────────────────────────────────────────────


@dataclass
class FrameInfo:
    """单帧信息。"""

    index: int
    name: str = ""
    x: int = 0
    y: int = 0
    width: int = 0
    height: int = 0
    duration: float = 0.1  # 秒


@dataclass
class SpriteSheetMetadata:
    """精灵表元数据，可直接用于 Godot 资源定义。"""

    name: str = ""
    source_path: str = ""  # Godot 资源路径 (res://...)
    frame_width: int = 0
    frame_height: int = 0
    columns: int = 1
    rows: int = 1
    total_frames: int = 0
    animations: dict[str, list[int]] = field(default_factory=dict)
    frame_durations: list[float] = field(default_factory=list)
    pivot: tuple[float, float] = (0.5, 0.5)  # 锚点

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "source_path": self.source_path,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "columns": self.columns,
            "rows": self.rows,
            "total_frames": self.total_frames,
            "animations": self.animations,
            "frame_durations": self.frame_durations,
            "pivot": list(self.pivot),
        }


# ── 核心函数 ──────────────────────────────────────────────────────────────────


def frames_to_sprite_sheet(
    frames: list[Image.Image],
    layout: Union[str, SpriteSheetLayout] = SpriteSheetLayout.HORIZONTAL,
    columns: Optional[int] = None,
    padding: int = 0,
    bg_color: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> tuple[Image.Image, SpriteSheetMetadata]:
    """
    将帧列表拼接为精灵表。

    参数:
        frames: 输入帧列表（所有帧尺寸应一致）
        layout: 布局模式
        columns: 网格布局时的列数（None 自动计算）
        padding: 帧间距（像素）
        bg_color: 背景颜色 (RGBA)

    返回:
        (精灵表图像, 元数据)
    """
    if not frames:
        raise ValueError("帧列表为空")

    # 确保所有帧尺寸一致
    frame_w = max(f.width for f in frames)
    frame_h = max(f.height for f in frames)

    # 将所有帧统一到相同尺寸
    uniform_frames = []
    for f in frames:
        if f.size != (frame_w, frame_h):
            canvas = Image.new("RGBA", (frame_w, frame_h), bg_color)
            canvas.paste(f, ((frame_w - f.width) // 2, (frame_h - f.height) // 2), f)
            uniform_frames.append(canvas)
        else:
            uniform_frames.append(f.convert("RGBA"))

    n = len(uniform_frames)

    # 计算布局
    if layout == SpriteSheetLayout.HORIZONTAL:
        cols = n
        rows = 1
    elif layout == SpriteSheetLayout.VERTICAL:
        cols = 1
        rows = n
    elif layout == SpriteSheetLayout.GRID:
        if columns:
            cols = columns
            rows = math.ceil(n / cols)
        else:
            cols = int(math.ceil(math.sqrt(n)))
            rows = int(math.ceil(n / cols))
    elif layout == SpriteSheetLayout.CUSTOM:
        if not columns:
            raise ValueError("CUSTOM 布局需要指定 columns")
        cols = columns
        rows = math.ceil(n / cols)
    else:
        raise ValueError(f"未知布局: {layout}")

    sheet_width = cols * frame_w + (cols - 1) * padding
    sheet_height = rows * frame_h + (rows - 1) * padding

    sheet = Image.new("RGBA", (sheet_width, sheet_height), bg_color)
    metadata = SpriteSheetMetadata(
        name="sprite_sheet",
        frame_width=frame_w,
        frame_height=frame_h,
        columns=cols,
        rows=rows,
        total_frames=n,
        frame_durations=[0.1] * n,
    )

    for i, frame in enumerate(uniform_frames):
        col = i % cols
        row = i // cols
        x = col * (frame_w + padding)
        y = row * (frame_h + padding)
        sheet.paste(frame, (x, y), frame)

    logger.info(
        f"精灵表拼接完成: {n} 帧, {cols}×{rows}, "
        f"每帧 {frame_w}×{frame_h}, 总尺寸 {sheet_width}×{sheet_height}"
    )

    return sheet, metadata


def extract_frames(
    sprite_sheet: Image.Image,
    frame_width: int,
    frame_height: int,
    columns: int,
    rows: int,
    padding: int = 0,
) -> list[Image.Image]:
    """
    从精灵表中提取帧。

    参数:
        sprite_sheet: 精灵表图像
        frame_width: 每帧宽度
        frame_height: 每帧高度
        columns: 列数
        rows: 行数
        padding: 帧间距

    返回:
        帧列表
    """
    frames: list[Image.Image] = []
    for row in range(rows):
        for col in range(columns):
            x = col * (frame_width + padding)
            y = row * (frame_height + padding)
            frame = sprite_sheet.crop((x, y, x + frame_width, y + frame_height))
            frames.append(frame)

    return frames


# ── 导出 ──────────────────────────────────────────────────────────────────────


def save_sprite_sheet(
    sheet: Image.Image,
    metadata: SpriteSheetMetadata,
    output_path: Union[str, Path],
    save_metadata: bool = True,
) -> Path:
    """
    保存精灵表和元数据。

    参数:
        sheet: 精灵表图像
        metadata: 元数据
        output_path: 输出路径（不含扩展名，自动追加 .png）
        save_metadata: 是否保存元数据 JSON

    返回:
        保存的 PNG 路径
    """
    output_path = Path(output_path)
    png_path = output_path.with_suffix(".png")

    # 保存 PNG
    save_image(sheet, png_path)

    # 更新元数据中的源路径
    metadata.source_path = f"res://{png_path.relative_to(png_path.parents[2] if 'GridAndGroves' in str(png_path) else png_path.parent).as_posix()}"

    # 保存元数据 JSON
    if save_metadata:
        json_path = output_path.with_suffix(".json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metadata.to_json(), f, ensure_ascii=False, indent=2)
        logger.info(f"元数据已保存: {json_path}")

    return png_path


# ── 高级 API ─────────────────────────────────────────────────────────────────


class SpriteSheetBuilder:
    """
    精灵表构建器，支持链式调用添加动画。
    """

    def __init__(self, frame_width: int, frame_height: int):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self._frames: list[Image.Image] = []
        self._animations: dict[str, list[int]] = {}
        self._durations: list[float] = []
        self._current_anim: Optional[str] = None

    def begin_animation(self, name: str) -> "SpriteSheetBuilder":
        """开始新的动画序列。"""
        if name in self._animations:
            logger.warning(f"动画 '{name}' 已存在，将被覆盖")
        self._current_anim = name
        self._animations[name] = []
        return self

    def add_frame(
        self,
        frame: Image.Image,
        duration: float = 0.1,
    ) -> "SpriteSheetBuilder":
        """添加一帧到当前动画。"""
        if self._current_anim is None:
            raise RuntimeError("请先调用 begin_animation()")
        idx = len(self._frames)
        self._frames.append(frame)
        self._animations[self._current_anim].append(idx)
        self._durations.append(duration)
        return self

    def add_frames(
        self,
        frames: list[Image.Image],
        duration: float = 0.1,
    ) -> "SpriteSheetBuilder":
        """批量添加帧到当前动画。"""
        for f in frames:
            self.add_frame(f, duration)
        return self

    def build(
        self,
        layout: Union[str, SpriteSheetLayout] = SpriteSheetLayout.HORIZONTAL,
        columns: Optional[int] = None,
        padding: int = 0,
    ) -> tuple[Image.Image, SpriteSheetMetadata]:
        """构建精灵表。"""
        if not self._frames:
            raise ValueError("没有帧被添加")

        sheet, metadata = frames_to_sprite_sheet(
            self._frames,
            layout=layout,
            columns=columns,
            padding=padding,
        )
        metadata.animations = self._animations
        metadata.frame_durations = self._durations
        return sheet, metadata

    def build_and_save(
        self,
        output_path: Union[str, Path],
        layout: Union[str, SpriteSheetLayout] = SpriteSheetLayout.HORIZONTAL,
        columns: Optional[int] = None,
        padding: int = 0,
    ) -> Path:
        """构建并保存到文件。"""
        sheet, metadata = self.build(layout=layout, columns=columns, padding=padding)
        return save_sprite_sheet(sheet, metadata, output_path)
