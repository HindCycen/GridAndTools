#!/usr/bin/env python3
"""
GridAndTools — 管线演示脚本
==============================
无需 GPU，用随机图像演示完整的后处理管线流程。

运行:
  python demo_pipeline.py

输出:
  output/demo/ 目录下生成演示结果
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import logger, ensure_dir, save_image
from postprocessing.palette import Palette, load_palette, hex_to_rgb
from postprocessing.pixelize import pixelate_image
from postprocessing.edge_fix import detect_edges, clean_isolated_pixels, median_filter
from postprocessing.animation_align import (
    align_frames,
    normalize_frames_size,
    compute_centroid,
)
from postprocessing.sprite_sheet import (
    frames_to_sprite_sheet,
    SpriteSheetBuilder,
    save_sprite_sheet,
)


def create_demo_images() -> dict[str, Image.Image]:
    """生成演示用的模拟图像。"""
    images = {}

    # 1. 模拟 BlockPart 图标（简单形状）
    for name, draw_fn in [
        ("strike_demo", lambda d: _draw_sword(d)),
        ("shield_demo", lambda d: _draw_shield(d)),
        ("arrow_demo", lambda d: _draw_arrow(d)),
        ("heart_demo", lambda d: _draw_heart(d)),
        ("flame_demo", lambda d: _draw_flame(d)),
    ]:
        img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw_fn(draw)
        images[name] = img

    # 2. 模拟动画帧（小圆移动）
    frames = []
    for i in range(8):
        frame = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        draw = ImageDraw.Draw(frame)
        x = 10 + i * 5
        y = 20 + int(5 * np.sin(i * np.pi / 4))
        draw.ellipse([x - 8, y - 8, x + 8, y + 8], fill=(80, 160, 240, 255))
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(160, 220, 255, 255))
        frames.append(frame)
    images["animation_frames"] = frames

    return images


def _draw_sword(draw: ImageDraw.Draw):
    # 剑身
    draw.rectangle([120, 40, 136, 180], fill=(180, 180, 190, 255))
    # 剑格
    draw.rectangle([100, 170, 156, 190], fill=(160, 130, 50, 255))
    # 剑柄
    draw.rectangle([124, 190, 132, 220], fill=(100, 70, 30, 255))
    # 剑尖
    draw.polygon([(120, 40), (136, 40), (128, 20)], fill=(200, 200, 210, 255))


def _draw_shield(draw: ImageDraw.Draw):
    draw.rectangle([80, 40, 176, 216], fill=(60, 100, 180, 255))
    draw.rectangle([92, 60, 164, 200], fill=(80, 130, 200, 255))
    draw.rectangle([120, 100, 136, 180], fill=(180, 150, 60, 255))
    draw.ellipse([100, 80, 156, 120], fill=(200, 180, 80, 255))


def _draw_arrow(draw: ImageDraw.Draw):
    draw.polygon([(40, 128), (200, 108), (200, 88), (240, 128), (200, 168), (200, 148)],
                 fill=(140, 100, 50, 255))
    draw.rectangle([180, 114, 200, 142], fill=(120, 80, 40, 255))


def _draw_heart(draw: ImageDraw.Draw):
    cx, cy = 128, 120
    for t in np.linspace(0, 2 * np.pi, 60):
        x = int(cx + 60 * (16 * np.sin(t) ** 3))
        y = int(cy - 50 * (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)))
        draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(200, 60, 60, 255))


def _draw_flame(draw: ImageDraw.Draw):
    draw.ellipse([100, 80, 156, 200], fill=(200, 80, 20, 255))
    draw.ellipse([110, 60, 146, 140], fill=(240, 160, 40, 255))
    draw.ellipse([118, 40, 138, 100], fill=(255, 220, 80, 255))


def load_palette_fallback() -> Palette:
    """加载调色板，如果文件不存在则创建默认。"""
    palette_path = Path("templates/palette_32.json")
    if palette_path.exists():
        return load_palette(palette_path)

    # 创建最小的测试调色板
    palette = Palette(
        name="Demo Palette",
        description="用于演示的简易调色板",
        colors={
            "demo": {
                "white": "#F0F0F0",
                "light_gray": "#C0C0C0",
                "gray": "#808080",
                "dark_gray": "#404040",
                "black": "#1A1A1A",
                "red": "#C04040",
                "blue": "#4060C0",
                "green": "#40A060",
                "yellow": "#E0B040",
                "orange": "#E08020",
                "brown": "#8A6040",
                "skin": "#D4A574",
            }
        },
    )
    return palette


def main():
    print("=" * 60)
    print("  GridAndTools — 后处理管线演示")
    print("  (无需 GPU，完全本地运行)")
    print("=" * 60)

    ensure_dir("output/demo")

    # 1. 加载调色板
    print("\n📦 1. 加载调色板...")
    palette = load_palette_fallback()
    print(f"   调色板: {palette.name} ({palette.flat_count} 色)")

    # 2. 创建演示图像
    print("\n🎨 2. 创建演示图像...")
    images = create_demo_images()

    # 3. 像素化演示
    print("\n✨ 3. 像素化演示...")
    for name in ["strike_demo", "shield_demo", "arrow_demo", "heart_demo", "flame_demo"]:
        img = images[name]
        result = pixelate_image(
            img,
            palette,
            target_size=64,
            dither=True,
            edge_fix_enabled=True,
        )
        save_image(result, f"output/demo/pixel_{name}.png")
        print(f"   ✓ {name}: {img.size[0]}×{img.size[1]} → 64×64")

    # 4. 边缘检测演示
    print("\n🔍 4. 边缘检测演示...")
    demo_img = images["strike_demo"]
    edges = detect_edges(demo_img.convert("RGB"), method="sobel")
    save_image(edges, "output/demo/edges_sobel.png")
    print("   ✓ edges_sobel.png")

    # 5. 动画帧对齐演示
    print("\n🎬 5. 动画帧对齐演示...")
    frames = images["animation_frames"]
    print(f"   原始帧数: {len(frames)}, 尺寸: {frames[0].size}")

    # 显示原始帧质心
    centroids = [compute_centroid(f) for f in frames]
    cx_list = [c[0] for c in centroids]
    cy_list = [c[1] for c in centroids]
    print(f"   原始质心范围: X [{min(cx_list):.1f}-{max(cx_list):.1f}], "
          f"Y [{min(cy_list):.1f}-{max(cy_list):.1f}]")

    # 对齐
    aligned = align_frames(frames, align_method="centroid")
    aligned_centroids = [compute_centroid(f) for f in aligned]
    acx = [c[0] for c in aligned_centroids]
    acy = [c[1] for c in aligned_centroids]
    print(f"   对齐后质心范围: X [{min(acx):.1f}-{max(acx):.1f}], "
          f"Y [{min(acy):.1f}-{max(acy):.1f}]")

    # 保存对齐后的帧
    for i, frame in enumerate(aligned):
        save_image(frame, f"output/demo/aligned_frame_{i:04d}.png")
    print(f"   已保存 {len(aligned)} 帧对齐结果")

    # 6. 精灵表拼接演示
    print("\n🖼️  6. 精灵表拼接演示...")
    sheet, metadata = frames_to_sprite_sheet(
        aligned,
        layout="grid",
        columns=4,
        padding=2,
    )
    save_sprite_sheet(sheet, metadata, "output/demo/demo_spritesheet.png")
    print(f"   精灵表: {sheet.size[0]}×{sheet.size[1]}, "
          f"{metadata.total_frames} 帧, {metadata.columns}×{metadata.rows}")

    # 7. 使用 SpriteSheetBuilder
    print("\n🏗️  7. SpriteSheetBuilder 演示...")
    builder = SpriteSheetBuilder(64, 64)
    builder.begin_animation("idle")
    builder.add_frames(aligned, duration=0.1)
    builder.begin_animation("loop")
    builder.add_frames(aligned[:4], duration=0.15)
    sheet2, meta2 = builder.build(layout="horizontal")
    print(f"   动画: {list(meta2.animations.keys())}")
    print(f"   总帧数: {meta2.total_frames}")

    # 8. 完整管线演示：图像→像素化→精灵表
    print("\n🔄 8. 完整管线演示...")
    pixelated_frames = []
    for i, frame in enumerate(frames):
        pixelated = pixelate_image(
            frame,
            palette,
            target_size=32,
            dither=True,
            edge_fix_enabled=True,
        )
        pixelated_frames.append(pixelated)

    aligned_pixel = align_frames(pixelated_frames)
    sheet3, meta3 = frames_to_sprite_sheet(aligned_pixel, layout="horizontal")
    save_sprite_sheet(sheet3, meta3, "output/demo/full_pipeline_demo.png")
    print(f"   完整管线输出: {sheet3.size[0]}×{sheet3.size[1]}, {meta3.total_frames} 帧")

    print("\n" + "=" * 60)
    print("  ✅ 演示完成！所有输出在 output/demo/ 目录下")
    print("=" * 60)


if __name__ == "__main__":
    main()
