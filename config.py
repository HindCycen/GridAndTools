"""
GridAndTools — 配置加载系统
============================
从 config.json 加载所有生成器配置，
提供类型安全的配置访问。
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from utils import logger, PROJECT_ROOT, load_json, CONFIG_FILE


# ── 数据类 ────────────────────────────────────────────────────────────────────


@dataclass
class ModelConfig:
    """本地模型配置。"""

    enabled: bool = False
    model_id: str = ""
    dtype: str = "fp16"
    vram_usage_gb: float = 0.0
    controlnet: list[str] = field(default_factory=list)
    loras: list[str] = field(default_factory=list)


@dataclass
class PostProcessConfig:
    """后处理管线配置。"""

    target_size: int = 64
    palette_path: str = "templates/palette_32.json"
    edge_fix_enabled: bool = True
    dither_enabled: bool = True
    align_frames: bool = True
    remove_isolated_pixels: bool = True


@dataclass
class OutputConfig:
    """输出配置。"""

    blockpart_dir: str = "output/blockpart"
    stat_dir: str = "output/stat"
    enemy_dir: str = "output/enemy"
    player_dir: str = "output/player"
    background_dir: str = "output/background"
    sprite_sheet_layout: str = "horizontal"  # horizontal | vertical | grid
    metadata_filename: str = "metadata.json"


@dataclass
class GenerationConfig:
    """生成器配置。"""

    use_local_model: bool = False
    use_remote_api: bool = False
    remote_api_type: str = ""  # "midjourney" | "openai" | "replicate"
    remote_api_key: str = ""
    batch_size: int = 4
    seed: int = 42
    default_negative_prompt: str = (
        "oversaturated, photorealistic, smooth gradient, 3D render, "
        "soft shadows, blur, noise, text, watermark, signature, "
        "realistic, high resolution, complex background"
    )


@dataclass
class AppConfig:
    """顶层配置。"""

    model: ModelConfig = field(default_factory=ModelConfig)
    postprocess: PostProcessConfig = field(default_factory=PostProcessConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    godot_project_path: str = ""
    verbose: bool = False


# ── 加载器 ────────────────────────────────────────────────────────────────────


def _get_config_path() -> Path:
    """优先使用环境变量覆盖。"""
    env_path = os.environ.get("GRID_AND_TOOLS_CONFIG")
    if env_path:
        return Path(env_path)
    return CONFIG_FILE


def load_config() -> AppConfig:
    """
    从 config.json 加载配置；文件不存在时返回默认值。
    """
    config_path = _get_config_path()
    if not config_path.exists():
        logger.warning(f"配置文件不存在: {config_path}，使用默认配置")
        return AppConfig()

    raw = load_json(config_path)
    cfg = AppConfig()

    # model
    m = raw.get("model", {})
    cfg.model.enabled = m.get("enabled", False)
    cfg.model.model_id = m.get("model_id", "")
    cfg.model.dtype = m.get("dtype", "fp16")
    cfg.model.vram_usage_gb = m.get("vram_usage_gb", 0.0)
    cfg.model.controlnet = m.get("controlnet", [])
    cfg.model.loras = m.get("loras", [])

    # postprocess
    pp = raw.get("postprocess", {})
    cfg.postprocess.target_size = pp.get("target_size", 64)
    cfg.postprocess.palette_path = pp.get("palette_path", "templates/palette_32.json")
    cfg.postprocess.edge_fix_enabled = pp.get("edge_fix_enabled", True)
    cfg.postprocess.dither_enabled = pp.get("dither_enabled", True)
    cfg.postprocess.align_frames = pp.get("align_frames", True)
    cfg.postprocess.remove_isolated_pixels = pp.get("remove_isolated_pixels", True)

    # output
    o = raw.get("output", {})
    cfg.output.blockpart_dir = o.get("blockpart_dir", "output/blockpart")
    cfg.output.stat_dir = o.get("stat_dir", "output/stat")
    cfg.output.enemy_dir = o.get("enemy_dir", "output/enemy")
    cfg.output.player_dir = o.get("player_dir", "output/player")
    cfg.output.background_dir = o.get("background_dir", "output/background")
    cfg.output.sprite_sheet_layout = o.get("sprite_sheet_layout", "horizontal")
    cfg.output.metadata_filename = o.get("metadata_filename", "metadata.json")

    # generation
    g = raw.get("generation", {})
    cfg.generation.use_local_model = g.get("use_local_model", False)
    cfg.generation.use_remote_api = g.get("use_remote_api", False)
    cfg.generation.remote_api_type = g.get("remote_api_type", "")
    cfg.generation.remote_api_key = g.get("remote_api_key", "")
    cfg.generation.batch_size = g.get("batch_size", 4)
    cfg.generation.seed = g.get("seed", 42)
    cfg.generation.default_negative_prompt = g.get(
        "default_negative_prompt",
        cfg.generation.default_negative_prompt,
    )

    # misc
    cfg.godot_project_path = raw.get("godot_project_path", "")
    cfg.verbose = raw.get("verbose", False)

    # 解析相对路径
    _resolve_paths(cfg)

    logger.info(f"配置已加载: {config_path}")
    if cfg.verbose:
        logger.debug(f"配置详情: {raw}")
    return cfg


def _resolve_paths(cfg: AppConfig) -> None:
    """将相对路径解析为相对于 PROJECT_ROOT 的绝对路径。"""
    root = PROJECT_ROOT

    if cfg.postprocess.palette_path and not os.path.isabs(cfg.postprocess.palette_path):
        cfg.postprocess.palette_path = str(root / cfg.postprocess.palette_path)

    for attr in ("blockpart_dir", "stat_dir", "enemy_dir", "player_dir", "background_dir"):
        val = getattr(cfg.output, attr)
        if val and not os.path.isabs(val):
            setattr(cfg.output, attr, str(root / val))


def save_config(cfg: AppConfig, path: Optional[Path] = None) -> Path:
    """将当前配置保存为 JSON。"""
    path = path or CONFIG_FILE
    raw = {
        "model": {
            "enabled": cfg.model.enabled,
            "model_id": cfg.model.model_id,
            "dtype": cfg.model.dtype,
            "vram_usage_gb": cfg.model.vram_usage_gb,
            "controlnet": cfg.model.controlnet,
            "loras": cfg.model.loras,
        },
        "postprocess": {
            "target_size": cfg.postprocess.target_size,
            "palette_path": cfg.postprocess.palette_path,
            "edge_fix_enabled": cfg.postprocess.edge_fix_enabled,
            "dither_enabled": cfg.postprocess.dither_enabled,
            "align_frames": cfg.postprocess.align_frames,
            "remove_isolated_pixels": cfg.postprocess.remove_isolated_pixels,
        },
        "output": {
            "blockpart_dir": cfg.output.blockpart_dir,
            "stat_dir": cfg.output.stat_dir,
            "enemy_dir": cfg.output.enemy_dir,
            "player_dir": cfg.output.player_dir,
            "background_dir": cfg.output.background_dir,
            "sprite_sheet_layout": cfg.output.sprite_sheet_layout,
            "metadata_filename": cfg.output.metadata_filename,
        },
        "generation": {
            "use_local_model": cfg.generation.use_local_model,
            "use_remote_api": cfg.generation.use_remote_api,
            "remote_api_type": cfg.generation.remote_api_type,
            "remote_api_key": cfg.generation.remote_api_key,
            "batch_size": cfg.generation.batch_size,
            "seed": cfg.generation.seed,
            "default_negative_prompt": cfg.generation.default_negative_prompt,
        },
        "godot_project_path": cfg.godot_project_path,
        "verbose": cfg.verbose,
    }
    from utils import save_json as _save_json

    return _save_json(raw, path)


# ── 快捷方式 ──────────────────────────────────────────────────────────────────

_config_cache: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """获取缓存的配置（单例）。"""
    global _config_cache
    if _config_cache is None:
        _config_cache = load_config()
    return _config_cache


def reload_config() -> AppConfig:
    """重新加载配置。"""
    global _config_cache
    _config_cache = load_config()
    return _config_cache
