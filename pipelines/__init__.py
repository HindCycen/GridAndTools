"""
GridAndTools — 生成引擎管线
============================
封装 Stable Diffusion、ControlNet、AnimateDiff 等模型调用。
需要 GPU 和深度学习库（diffusers + torch）。
当无本地模型时，这些模块会提供明确的错误提示和降级方案。
"""
