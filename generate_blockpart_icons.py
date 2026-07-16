#!/usr/bin/env python3
"""
GridAndTools — BlockPart 图标生成器（主入口）
===============================================
自动生成 GridAndGroves 游戏所需的 BlockPart 贴图。

两种模式:
  1. 生成模式 (--generate): 需要本地模型，调用 Stable Diffusion 生成
  2. 后处理模式 (--process): 无模型时，对现有图像做像素化处理

使用:
  # 后处理模式：对已存在的图像做像素风格转换
  python generate_blockpart_icons.py --process --input existing_images/ --output output/blockpart/

  # 生成模式（需要本地模型 + diffusers）
  python generate_blockpart_icons.py --generate --all

  # 查看状态
  python generate_blockpart_icons.py --status
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

# 确保能找到项目模块
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import (
    logger,
    load_image,
    save_image,
    ensure_dir,
    load_json,
    PROJECT_ROOT,
    TEMPLATES_DIR,
    OUTPUT_DIR,
    ICON_PROMPTS_FILE,
)
from config import load_config, get_config
from postprocessing import (
    PixelatePipeline,
    Palette,
    load_palette,
    SpriteSheetBuilder,
    SpriteSheetLayout,
)


# ── 常量 ──────────────────────────────────────────────────────────────────────


DEFAULT_PALETTE = TEMPLATES_DIR / "palette_32.json"
DEFAULT_PROMPTS = ICON_PROMPTS_FILE
DEFAULT_OUTPUT = OUTPUT_DIR / "blockpart"


# ── 后处理模式：对现有图像做像素风格转换 ──────────────────────────────────


def process_existing_images(
    input_dir: Path,
    output_dir: Path,
    palette_path: Path = DEFAULT_PALETTE,
    target_size: int = 64,
) -> list[Path]:
    """
    对现有图像做像素风格转换（不需要 GPU）。

    这是无模型时的核心功能：
      1. 读取 input_dir 中的所有 PNG
      2. 应用像素化管线（调色板映射 + 边缘修复 + 像素化）
      3. 保存到 output_dir
    """
    if not input_dir.exists():
        logger.error(f"输入目录不存在: {input_dir}")
        return []

    # 收集所有 PNG
    image_paths = list(input_dir.glob("*.png")) + list(input_dir.glob("*.jpg"))
    if not image_paths:
        logger.warning(f"输入目录中没有图片: {input_dir}")
        return []

    logger.info(f"找到 {len(image_paths)} 张图片, 开始像素化处理...")

    # 加载调色板
    palette = load_palette(palette_path)
    pipeline = PixelatePipeline()
    pipeline._palette = palette
    pipeline.config.target_size = target_size

    # 处理并保存
    ensure_dir(output_dir)
    saved_paths: list[Path] = []

    for img_path in image_paths:
        try:
            img = load_image(img_path)
            result = pipeline.process(img)
            out_path = output_dir / f"{img_path.stem}.png"
            save_image(result, out_path)
            saved_paths.append(out_path)
            logger.info(f"  ✓ {img_path.name} → {out_path.name}")
        except Exception as e:
            logger.error(f"  ✗ {img_path.name}: {e}")

    logger.info(f"处理完成: {len(saved_paths)}/{len(image_paths)} 张图片")
    return saved_paths


# ── 生成模式（需要本地模型） ──────────────────────────────────────────────


def check_model_available() -> bool:
    """检查本地模型是否可用。"""
    try:
        import torch
        if torch.cuda.is_available():
            logger.info(f"CUDA 可用: {torch.cuda.get_device_name(0)}")
            return True
        logger.warning("CUDA 不可用")
        return False
    except ImportError:
        logger.warning("PyTorch 未安装，无法使用本地模型")
        return False


def generate_with_sd(
    icon_name: str,
    prompt_template: dict,
    output_dir: Path,
    palette: Palette,
    target_size: int = 64,
) -> Optional[Path]:
    """
    使用 Stable Diffusion 生成图标（需要 diffusers + GPU）。

    当前为占位实现，安装依赖后可启用。
    """
    logger.warning(
        "本地模型生成功能需要安装: pip install diffusers transformers accelerate"
    )
    logger.info(f"  图标 '{icon_name}' 的 SD 生成已跳过")

    # TODO: 实际 SD 生成代码
    # from diffusers import StableDiffusionPipeline
    # pipe = StableDiffusionPipeline.from_pretrained("...")
    # pipe.to("cuda")
    # image = pipe(prompt).images[0]
    # result = pixelate_image(image, palette, target_size)
    # save_image(result, output_dir / f"{icon_name}.png")

    return None


def generate_all_icons(
    output_dir: Path = DEFAULT_OUTPUT,
    palette_path: Path = DEFAULT_PALETTE,
) -> None:
    """生成所有定义在模板中的图标。"""
    if not check_model_available():
        logger.error(
            "无法使用本地模型。请先安装依赖或使用 --process 模式处理现有图像。\n"
            "  pip install diffusers transformers accelerate xformers"
        )
        return

    prompts = load_json(ICON_PROMPTS_FILE)
    palette = load_palette(palette_path)
    ensure_dir(output_dir)

    total = 0
    for category, icons in prompts.items():
        if category.startswith("_"):
            continue
        cat_dir = output_dir / category
        ensure_dir(cat_dir)

        for icon_name, template in icons.items():
            logger.info(f"生成: {category}/{icon_name}")
            path = generate_with_sd(
                icon_name, template, cat_dir, palette
            )
            if path:
                total += 1

    logger.info(f"生成完成: {total} 个图标")


# ── 状态报告 ──────────────────────────────────────────────────────────────────


def print_status() -> None:
    """打印当前环境和输出状态。"""
    print("=" * 60)
    print("  GridAndTools — BlockPart 图标生成器")
    print("=" * 60)

    # 环境检查
    print("\n📦 环境检查:")
    print(f"  Python:      {sys.version.split()[0]}")
    try:
        import torch
        print(f"  PyTorch:     {torch.__version__}")
        print(f"  CUDA 可用:   {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU:         {torch.cuda.get_device_name(0)}")
            print(f"  VRAM:        {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    except ImportError:
        print(f"  PyTorch:     ❌ 未安装")
    try:
        from PIL import Image
        print(f"  Pillow:      {Image.__version__}")
    except ImportError:
        print(f"  Pillow:      ❌ 未安装")

    # 检查本地模型依赖
    sd_available = False
    try:
        import diffusers
        print(f"  Diffusers:   {diffusers.__version__}")
        sd_available = True
    except ImportError:
        print(f"  Diffusers:   ❌ 未安装 (pip install diffusers)")

    # 模板状态
    print("\n📋 模板:")
    if ICON_PROMPTS_FILE.exists():
        prompts = load_json(ICON_PROMPTS_FILE)
        count = sum(
            len(v) for k, v in prompts.items() if not k.startswith("_")
        )
        print(f"  图标模板:    {count} 个定义")
        for category in prompts:
            if category.startswith("_"):
                continue
            print(f"    {category}: {len(prompts[category])} 个")
    else:
        print(f"  提示词模板:  ❌ 未找到")

    if DEFAULT_PALETTE.exists():
        palette = load_palette(DEFAULT_PALETTE)
        print(f"  调色板:      {palette.name} ({palette.flat_count} 色)")
    else:
        print(f"  调色板:      ❌ 未找到")

    # 输出目录
    print("\n📁 输出目录:")
    for d in [OUTPUT_DIR, DEFAULT_OUTPUT]:
        if d.exists():
            pngs = list(d.rglob("*.png"))
            print(f"  {d.relative_to(PROJECT_ROOT)}/  ({len(pngs)} 个文件)")
        else:
            print(f"  {d.relative_to(PROJECT_ROOT)}/  (空)")

    # 模式提示
    print("\n🚀 可用命令:")
    if sd_available:
        print("  生成新图标:  python generate_blockpart_icons.py --generate --all")
    else:
        print("  生成新图标:  ❌ 需要安装 diffusers")
    print("  处理现有图:  python generate_blockpart_icons.py --process --input <dir>")
    print("  查看帮助:    python generate_blockpart_icons.py --help")
    print()


# ── CLI ───────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="GridAndTools — BlockPart 图标生成器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 对现有图像做像素风格转换（无需 GPU）
  python generate_blockpart_icons.py --process -i ./raw_icons/ -o ./output/blockpart/

  # 生成所有图标（需要本地模型）
  python generate_blockpart_icons.py --generate --all

  # 查看状态
  python generate_blockpart_icons.py --status
        """,
    )

    # 模式
    parser.add_argument(
        "--process", "-p",
        action="store_true",
        help="后处理模式：对现有图像做像素风格转换（无需 GPU）",
    )
    parser.add_argument(
        "--generate", "-g",
        action="store_true",
        help="生成模式：使用 Stable Diffusion 生成新图标（需 GPU + diffusers）",
    )
    parser.add_argument(
        "--status", "-s",
        action="store_true",
        help="打印环境状态和可用命令",
    )

    # 后处理参数
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=None,
        help="输入目录（现有图像）",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"输出目录（默认: {DEFAULT_OUTPUT}）",
    )
    parser.add_argument(
        "--palette",
        type=Path,
        default=DEFAULT_PALETTE,
        help=f"调色板 JSON 路径（默认: {DEFAULT_PALETTE}）",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=64,
        help="目标像素尺寸（默认: 64）",
    )
    parser.add_argument(
        "--no-dither",
        action="store_true",
        help="禁用抖动",
    )

    # 生成参数
    parser.add_argument(
        "--all",
        action="store_true",
        help="生成所有模板中定义的图标",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="仅生成指定分类（attack/defense/utility/special）",
    )
    parser.add_argument(
        "--icon",
        type=str,
        default=None,
        help="仅生成指定图标名称",
    )

    args = parser.parse_args()

    # ── 状态模式 ──
    if args.status:
        print_status()
        return

    # ── 后处理模式 ──
    if args.process:
        if not args.input:
            logger.error("后处理模式需要 --input 参数")
            sys.exit(1)

        process_existing_images(
            input_dir=args.input,
            output_dir=args.output,
            palette_path=args.palette,
            target_size=args.target_size,
        )
        return

    # ── 生成模式 ──
    if args.generate:
        generate_all_icons(
            output_dir=args.output,
            palette_path=args.palette,
        )
        return

    # ── 无参数 → 打印帮助 ──
    parser.print_help()


if __name__ == "__main__":
    main()
