"""
GridAndTools — 后处理管线
==========================
包含调色板映射、像素化、边缘修复、帧对齐、精灵表拼接等模块。
所有代码不依赖 GPU/深度学习库。
"""

from .palette import (
    load_palette,
    flatten_palette,
    quantize_to_palette,
    color_distance,
    nearest_color,
    Palette,
)

from .pixelize import (
    pixelate_image,
    pixelate_batch,
    PixelatePipeline,
)

from .edge_fix import (
    detect_edges,
    clean_isolated_pixels,
    median_filter,
    EdgeFixPipeline,
)

from .animation_align import (
    align_frames,
    compute_centroid,
    normalize_frames_size,
    AnimationAlignPipeline,
)

from .sprite_sheet import (
    frames_to_sprite_sheet,
    extract_frames,
    SpriteSheetLayout,
    SpriteSheetMetadata,
    SpriteSheetBuilder,
    save_sprite_sheet,
)
