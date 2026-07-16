"""
GridAndTools — 共享工具函数
============================
图像加载/保存、路径管理、日志等通用功能。
不依赖任何 GPU/深度学习库。
"""

import json
import logging
import os
from pathlib import Path
from typing import Optional, Union

from PIL import Image

# ── 日志 ──────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("GridAndTools")


# ── 路径常量 ──────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent
TEMPLATES_DIR = PROJECT_ROOT / "templates"
OUTPUT_DIR = PROJECT_ROOT / "output"
PALETTE_FILE = TEMPLATES_DIR / "palette_32.json"
ICON_PROMPTS_FILE = TEMPLATES_DIR / "icon_prompts.json"
CONFIG_FILE = PROJECT_ROOT / "config.json"


# ── 图像工具 ──────────────────────────────────────────────────────────────────


def load_image(path: Union[str, Path]) -> Image.Image:
    """加载图像并转换为 RGBA 模式。"""
    img = Image.open(path)
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    return img


def save_image(img: Image.Image, path: Union[str, Path], quality: int = 100) -> Path:
    """保存图像，自动创建目录。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=quality)
    logger.info(f"已保存: {path}")
    return path


def ensure_dir(path: Union[str, Path]) -> Path:
    """确保目录存在，返回 Path 对象。"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# ── JSON 工具 ─────────────────────────────────────────────────────────────────


def load_json(path: Union[str, Path]) -> dict:
    """加载 JSON 文件。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict, path: Union[str, Path], indent: int = 2) -> Path:
    """保存 JSON 文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)
    logger.info(f"已保存 JSON: {path}")
    return path


# ── 调色板工具 ────────────────────────────────────────────────────────────────


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """#RRGGBB → (R, G, B)"""
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    """(R, G, B) → #RRGGBB"""
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def flatten_palette(palette_json: dict) -> list[tuple[int, int, int]]:
    """
    将嵌套的调色板 JSON 展平为 RGB 元组列表。

    输入格式:
        {"colors": {"skin": {"light": "#F0C9A0", ...}, ...}}
    输出:
        [(240, 201, 160), ...]
    """
    colors: list[tuple[int, int, int]] = []
    for category in palette_json.get("colors", {}).values():
        if isinstance(category, dict):
            for name, hex_color in category.items():
                colors.append(hex_to_rgb(hex_color))
    logger.info(f"调色板已展平: {len(colors)} 色")
    return colors


# ── Godot 资源路径工具 ───────────────────────────────────────────────────────


def godot_resolve_path(local_path: Path) -> str:
    """
    将本地路径转换为 Godot 资源路径。

    例如: C:\\Workspace\\GridAndGroves\\resources\\blockpart_picture\\Strike.png
        → res://resources/blockpart_picture/Strike.png
    """
    godot_root = PROJECT_ROOT.parent / "GridAndGroves"
    try:
        relative = local_path.resolve().relative_to(godot_root.resolve())
        return "res://" + relative.as_posix()
    except ValueError:
        logger.warning(f"路径不在 Godot 项目内: {local_path}")
        return local_path.as_posix()
