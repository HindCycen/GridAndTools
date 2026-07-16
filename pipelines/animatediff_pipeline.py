"""
AnimateDiff 管线封装
======================
生成时序一致的动画序列（多帧）。
用于敌人/玩家的动画帧生成。

安装依赖:
  pip install diffusers transformers animatediff

使用:
  from pipelines.animatediff_pipeline import AnimateDiffPipeline

  pipe = AnimateDiffPipeline()
  pipe.load()
  frames = pipe.generate_animation(prompt, num_frames=8)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from utils import logger


@dataclass
class AnimateDiffConfig:
    """AnimateDiff 配置。"""

    model_id: str = "guoyww/animatediff-motion-adapter-v1-5-2"
    base_model: str = "runwayml/stable-diffusion-v1-5"
    num_frames: int = 8
    fps: int = 8
    guidance_scale: float = 7.5
    num_inference_steps: int = 25
    seed: int = 42


class AnimateDiffPipeline:
    """
    AnimateDiff 管线封装。
    当前为占位实现；安装依赖后自动启用。
    """

    def __init__(self, config: Optional[AnimateDiffConfig] = None):
        self.config = config or AnimateDiffConfig()
        self._pipe = None
        self._loaded = False

    def load(self) -> bool:
        """加载 AnimateDiff 模型。"""
        try:
            from diffusers import AnimateDiffPipeline as ADP
            from diffusers import MotionAdapter, DDIMScheduler
            import torch

            logger.info(f"正在加载 AnimateDiff: {self.config.model_id}")

            adapter = MotionAdapter.from_pretrained(
                self.config.model_id,
                torch_dtype=torch.float16,
            )

            self._pipe = ADP.from_pretrained(
                self.config.base_model,
                motion_adapter=adapter,
                torch_dtype=torch.float16,
                safety_checker=None,
            )
            self._pipe.scheduler = DDIMScheduler.from_pretrained(
                self.config.base_model,
                subfolder="scheduler",
                clip_sample=False,
                timestep_spacing="linspace",
                beta_schedule="linear",
                steps_offset=1,
            )
            self._pipe.to("cuda")
            self._pipe.enable_vae_slicing()
            self._loaded = True
            logger.info("AnimateDiff 加载完成")
            return True

        except ImportError as e:
            logger.warning(f"AnimateDiff 依赖未安装: {e}")
            return False
        except Exception as e:
            logger.warning(f"AnimateDiff 加载失败: {e}")
            return False

    def generate_animation(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        num_frames: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> list["PIL.Image.Image"]:
        """生成动画帧序列。"""
        if not self._loaded:
            logger.error("AnimateDiff 未加载")
            return []

        import torch

        generator = torch.Generator(device="cuda")
        generator.manual_seed(seed or self.config.seed)

        result = self._pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or "",
            num_frames=num_frames or self.config.num_frames,
            guidance_scale=self.config.guidance_scale,
            num_inference_steps=self.config.num_inference_steps,
            generator=generator,
        )

        return result.frames[0]

    def unload(self):
        """卸载模型释放显存。"""
        import torch
        import gc

        self._pipe = None
        self._loaded = False
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("AnimateDiff 已卸载")
