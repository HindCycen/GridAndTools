"""
Stable Diffusion 管线封装
============================
当本地模型可用时，提供统一的 SD 生成接口。

安装依赖:
  pip install diffusers transformers accelerate xformers safetensors

使用:
  from pipelines.sd_pipeline import SDPipeline

  pipe = SDPipeline(model_id="runwayml/stable-diffusion-v1-5")
  pipe.load()
  image = pipe.generate("pixel art sword icon, ...")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from utils import logger


@dataclass
class SDConfig:
    """Stable Diffusion 配置。"""

    model_id: str = "runwayml/stable-diffusion-v1-5"
    dtype: str = "fp16"
    device: str = "cuda"
    width: int = 512
    height: int = 512
    num_inference_steps: int = 30
    guidance_scale: float = 7.5
    negative_prompt: str = (
        "oversaturated, photorealistic, smooth gradient, 3D render, "
        "soft shadows, blur, noise, text, watermark, signature"
    )
    seed: int = 42
    batch_size: int = 4
    enable_xformers: bool = True
    enable_vae_slicing: bool = True
    enable_cpu_offload: bool = False


class SDPipeline:
    """
    Stable Diffusion 管线封装。
    当前为占位实现；安装 diffusers 后自动启用真实管线。
    """

    def __init__(self, config: Optional[SDConfig] = None):
        self.config = config or SDConfig()
        self._pipe = None
        self._loaded = False

    def load(self) -> bool:
        """加载模型。"""
        try:
            import torch
            from diffusers import StableDiffusionPipeline

            dtype = torch.float16 if self.config.dtype == "fp16" else torch.float32

            logger.info(f"正在加载模型: {self.config.model_id} ({self.config.dtype})")
            self._pipe = StableDiffusionPipeline.from_pretrained(
                self.config.model_id,
                torch_dtype=dtype,
                safety_checker=None,  # 禁用安全检查（加速）
            )

            if self.config.device == "cuda" and torch.cuda.is_available():
                self._pipe.to("cuda")
                if self.config.enable_xformers:
                    try:
                        self._pipe.enable_xformers_memory_efficient_attention()
                    except Exception:
                        logger.warning("xformers 不可用，跳过")
                if self.config.enable_vae_slicing:
                    self._pipe.enable_vae_slicing()

            self._loaded = True
            logger.info("模型加载完成")
            return True

        except ImportError as e:
            logger.error(f"缺少依赖: {e}")
            logger.error("请安装: pip install diffusers transformers accelerate xformers")
            return False
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            return False

    def generate(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        seed: Optional[int] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: Optional[int] = None,
    ) -> Optional["PIL.Image.Image"]:
        """
        生成单张图像。

        返回 PIL Image 或 None（失败时）。
        """
        if not self._loaded:
            logger.error("模型未加载，请先调用 load()")
            return None

        import torch
        from PIL import Image

        generator = torch.Generator(device=self.config.device)
        generator.manual_seed(seed or self.config.seed)

        result = self._pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or self.config.negative_prompt,
            width=width or self.config.width,
            height=height or self.config.height,
            num_inference_steps=steps or self.config.num_inference_steps,
            guidance_scale=self.config.guidance_scale,
            generator=generator,
            num_images_per_prompt=1,
        )

        return result.images[0]

    def generate_batch(
        self,
        prompts: list[str],
        **kwargs,
    ) -> list:
        """批量生成。"""
        results = []
        for i, prompt in enumerate(prompts):
            logger.info(f"生成中: {i + 1}/{len(prompts)}")
            img = self.generate(prompt, **kwargs)
            if img:
                results.append(img)
        return results

    def unload(self):
        """卸载模型释放显存。"""
        import torch
        import gc

        self._pipe = None
        self._loaded = False
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("模型已卸载，显存已释放")
