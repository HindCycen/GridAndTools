"""
ControlNet 管线封装
======================
为生成提供结构控制（边缘图、骨架等），
确保动画帧间一致性。

安装依赖:
  pip install controlnet-aux

使用:
  from pipelines.controlnet_pipeline import ControlNetPipeline

  pipe = ControlNetPipeline()
  pipe.load()
  image = pipe.generate_with_canny(prompt, condition_image)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from utils import logger


@dataclass
class ControlNetConfig:
    """ControlNet 配置。"""

    model_id: str = "lllyasviel/control_v11p_sd15_canny"
    condition_scale: float = 0.8
    low_threshold: int = 100
    high_threshold: int = 200


class ControlNetPipeline:
    """
    ControlNet 管线封装。
    当前为占位实现；安装依赖后自动启用。
    """

    def __init__(self, config: Optional[ControlNetConfig] = None):
        self.config = config or ControlNetConfig()
        self._pipe = None
        self._loaded = False

    def load(self) -> bool:
        """加载 ControlNet 模型。"""
        try:
            from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
            import torch

            logger.info(f"正在加载 ControlNet: {self.config.model_id}")
            controlnet = ControlNetModel.from_pretrained(
                self.config.model_id,
                torch_dtype=torch.float16,
            )

            self._pipe = StableDiffusionControlNetPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                controlnet=controlnet,
                torch_dtype=torch.float16,
                safety_checker=None,
            )
            self._pipe.to("cuda")
            self._loaded = True
            logger.info("ControlNet 加载完成")
            return True

        except ImportError as e:
            logger.warning(f"ControlNet 依赖未安装: {e}")
            logger.warning("需要: pip install diffusers transformers controlnet-aux")
            return False
        except Exception as e:
            logger.warning(f"ControlNet 加载失败: {e}")
            return False

    def preprocess_canny(self, image: "PIL.Image.Image") -> "PIL.Image.Image":
        """提取 Canny 边缘图作为 ControlNet 条件。"""
        try:
            import cv2
            import numpy as np
            from PIL import Image

            img = np.array(image.convert("L"))
            edges = cv2.Canny(
                img,
                self.config.low_threshold,
                self.config.high_threshold,
            )
            return Image.fromarray(edges, mode="L")
        except ImportError:
            logger.error("需要 opencv-python: pip install opencv-python")
            raise

    def generate_with_control(
        self,
        prompt: str,
        condition_image: "PIL.Image.Image",
        negative_prompt: Optional[str] = None,
        seed: int = 42,
    ) -> Optional["PIL.Image.Image"]:
        """根据 ControlNet 条件生成图像。"""
        if not self._loaded:
            logger.error("ControlNet 未加载")
            return None

        import torch

        generator = torch.Generator(device="cuda")
        generator.manual_seed(seed)

        result = self._pipe(
            prompt=prompt,
            image=condition_image,
            negative_prompt=negative_prompt or "",
            num_inference_steps=20,
            generator=generator,
            controlnet_conditioning_scale=self.config.condition_scale,
        )
        return result.images[0]

    def generate_with_canny(
        self,
        prompt: str,
        image: "PIL.Image.Image",
        **kwargs,
    ) -> Optional["PIL.Image.Image"]:
        """从图像提取 Canny 边缘并生成。"""
        condition = self.preprocess_canny(image)
        return self.generate_with_control(prompt, condition, **kwargs)
