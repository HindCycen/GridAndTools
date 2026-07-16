# GridAndGroves 美术资源自动生成计划

> 工作目录：`c:\Workspace\GridAndTools\`
> 目标游戏：GridAndGroves（Godot 4.6 C# Roguelike Deckbuilder，像素艺术风格）

---

## 1. 环境与 GPU 评估

### 硬件规格

| 项目 | 值 |
|------|-----|
| **独立显卡** | NVIDIA GeForce RTX 4060 Laptop GPU |
| **显存** | **8 GB GDDR6**（可用约 5.6 GB） |
| **CUDA 核心** | 3072 |
| **CUDA 版本** | 12.6 |
| **驱动版本** | 560.94 |
| **集成显卡** | Intel UHD Graphics（备用） |
| **系统内存** | 待确认（建议 ≥ 16 GB） |
| **磁盘剩余** | C: 盘约 **289 GB** 可用 |

### Python 环境

| 包 | 版本 |
|---|------|
| Python | 3.14.6 |
| PyTorch | 2.12.1+cu126 ✅（CUDA 可用） |
| torchvision | 0.27.1+cu126 ✅ |
| Pillow | 12.3.0 ✅ |
| NumPy | 2.5.0 ✅ |

### 可支持的本地模型分析（8 GB VRAM）

基于 8 GB VRAM（实际可用 ~5.6 GB），可运行的本地模型如下：

| 模型 | 参数量 | 量化级别 | 能否运行 | 说明 |
|------|--------|----------|----------|------|
| **Stable Diffusion 1.5** | 0.9B | fp16 | ✅ 流畅 | 主力模型，适合像素风 |
| **Stable Diffusion 2.1** | 0.9B | fp16 | ✅ 流畅 | 备用 |
| **SDXL** | 2.6B | fp16 | ✅ 可运行 | 需约 7-8 GB，可用 fp16 |
| **SDXL-Turbo** | 2.6B | fp16 | ✅ 流畅 | 4 步推理，速度快 |
| **SSD-1B** | 1.3B | fp16 | ✅ 流畅 | SDXL 的轻量版 |
| **LCM-LoRA** | - | - | ✅ 流畅 | 加速推理（4-8 步） |
| **AuraFlow** | 0.7B | fp16 | ✅ 流畅 | 替代方案 |
| **FLUX.1-dev** | 3.5B | fp8 | ⚠️ 勉强 | 需 fp8 量化，约 6-7 GB |
| **FLUX.1-schnell** | 3.5B | fp8 | ⚠️ 勉强 | 更快但质量略低 |
| **AnimateDiff** | - | - | ✅ 可运行 | 生成动画序列，需额外 2-3 GB |
| **PixelArt Diffusion** (wav2pixel) | - | - | ✅ 推荐 | 专门生成像素艺术 |
| **ComfyUI** | - | - | ✅ 推荐 | 工作流节点式管理 |
| **Llama 3.2 7B**（辅助） | 7B | 4-bit | ❌ 不够 | 可用 API 替代 |
| **Qwen2.5 7B**（辅助） | 7B | 4-bit | ❌ 不够 | 可用 API 替代 |

> **结论**：本地主力使用 **Stable Diffusion 1.5 / SDXL-Turbo** + **AnimateDiff**（动画帧生成）。像素艺术专用模型优先。控制/辅助用远程 API（如 Claude/GPT-4o）生成提示词和脚本。

### 推荐本地模型清单

| 用途 | 模型 | HuggingFace ID | 大小 |
|------|------|----------------|------|
| 像素风图标 | pixel-art-diffusion | `hanspeter/pixel-art-diffusion` | ~2 GB |
| 像素风角色 | anything-v5-pixel | `stablediffusionapi/anything-v5` + pixel LoRA | ~5 GB |
| 通用像素 | 8bit-diffusion | `alibaba-pai/8bit-diffusion` | ~2 GB |
| 动画帧生成 | AnimateDiff | `guoyww/animatediff-motion-adapter-v1-5-2` | ~1.5 GB |
| 控制网络 | ControlNet (canny/lineart) | `lllyasviel/control_v11p_sd15_canny` | ~1.5 GB |
| 上采样 | ESRGAN / 4x-UltraSharp | `bdsqlsz/4x-UltraSharp` | ~200 MB |

---

## 2. 核心问题与对策

### 问题 1：AI 各帧独立，不能构成连续动画

**现象**：Stable Diffusion 逐帧生成时，每帧角色姿态、大小、位置不一致，拼成精灵表后闪烁抖动。

**对策 — 六层保障**：

```
层 1：ControlNet 约束
  └─ 首帧生成后提取 lineart/canny → 作为后续帧的控制条件
  └─ 使用 openpose 固定骨架位置

层 2：AnimateDiff 时序建模
  └─ 原生支持运动模块（Motion Module）
  └─ 一次生成 8-24 帧，保持时序一致性

层 3：Seed 级联
  └─ 首帧 seed = S
  └─ 第 n 帧 seed = S + n × 1000（确定性变化）
  └─ 固定 latent 噪声分布

层 4：IP-Adapter 风格锁定
  └─ 用首帧作为 reference image
  └─ 后续帧通过 IP-Adapter 保持风格完全一致

层 5：后处理对齐
  └─ 逐帧计算质心位移 → 平移对齐
  └─ 所有帧缩放到同一 bounding box
  └─ 边缘裁剪到统一尺寸

层 6：Aseprite 补间精修
  └─ AI 生成关键帧（idle 首/末、attack 起始/命中/结束）
  └─ Aseprite 自动补间中间帧（Sprite Sheet 或手动）
  └─ 最终人工检查每帧
```

### 问题 2：AI 选择诡异配色

**现象**：模型生成的图像饱和度异常、颜色跳脱、与现有资源不协调。

**对策 — 调色板锁定策略**：

```
1. 建立项目调色板（~32 色）
   └─ 基于现有资源的颜色分析提取主色调
   └─ 从知名像素游戏（StS、Hyper Light Drifter、Celeste）提取参考
   └─ 手工定义：肤色 4 色、金属 4 色、布料 6 色、魔幻 6 色、UI 8 色、阴影 4 色

2. 生成后调色板替换
   └─ 步骤 A：AI 生成全彩图像
   └─ 步骤 B：用 Pillow + K-Means 量化到 256 色
   └─ 步骤 C：将每个像素映射到预定义调色板中最接近的颜色
   └─ 步骤 D：Dithering（Floyd-Steinberg）避免色带

3. 提示词约束
   └─ 在 prompt 中显式指定：["pixel art", "limited palette", "retro game style"]
   └─ 使用 negative prompt 排除：["oversaturated", "photorealistic", "smooth gradient"]

4. 自动化校验
   └─ 生成后脚检查：颜色数 > 64 则报警
   └─ 检查主色调偏离度（与调色板平均色差 > 阈值则重生成）
```

### 问题 3：Pillow 拼接后边缘像素化问题

**现象**：AI 图像缩小到像素尺寸再放大时，边缘锯齿、混叠伪影。

**对策 — 三阶段抗锯齿管线**：

```
阶段 1：智能降采样
  └─ 不使用简单 NEAREST 或 BILINEAR
  └─ 用 LANCZOS 降采样到目标尺寸的 2x（如目标 64×64 → 降采样到 128×128）
  └─ 再 NEAREST 缩放到最终尺寸（1x）
  └─ 原理：LANCZOS 保留边缘信息，NEAREST 最后一步保证硬边缘

阶段 2：边缘检测与修复
  └─ 用 Sobel/Canny 检测边缘
  └─ 对边缘像素执行子像素抗锯齿（Sub-pixel AA）
  └─ 孤立像素清理（去除 1×1 噪点）

阶段 3：调色板映射后的 Dithering
  └─ 量化到调色板后，用 Floyd-Steinberg 误差扩散
  └─ 可选：使用 Bayer 有序抖动（更干净）
  └─ 最后用 3×3 中值滤波平滑孤立噪点

Pipeline 伪代码：
  def process_ai_image(img, target_size=64, palette):
      # 1. 放大 4x 做中间处理
      img = img.resize((target_size * 4, target_size * 4), Image.LANCZOS)
      # 2. 调色板映射 + 抖动
      img = quantize_to_palette(img, palette, dither=Image.FLOYDSTEINBERG)
      # 3. 降采样到 2x 尺寸
      img = img.resize((target_size * 2, target_size * 2), Image.LANCZOS)
      # 4. 边缘修复
      img = fix_edges(img)
      # 5. 最终最近邻缩放到目标
      img = img.resize((target_size, target_size), Image.NEAREST)
      return img
```

---

## 3. 整体管线架构

```
┌─────────────────────────────────────────────────────┐
│                  提示词工程层                          │
│  GPT-4o / Claude → 生成结构化 prompt → 模板库        │
└─────────────────────┬───────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────┐
│                  生成引擎层                           │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────┐   │
│  │ SD1.5    │  │ SDXL-    │  │ AnimateDiff      │   │
│  │ (本地)   │  │ Turbo    │  │ (动画序列)       │   │
│  └──────────┘  └──────────┘  └──────────────────┘   │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────┐   │
│  │ Control- │  │ IP-      │  │ LoRA (风格)+     │   │
│  │ Net      │  │ Adapter  │  │ Pixel LoRA       │   │
│  └──────────┘  └──────────┘  └──────────────────┘   │
└─────────────────────┬───────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────┐
│                  后处理管线（Python）                  │
│  ┌──────────┐ → ┌──────────┐ → ┌───────────────┐   │
│  │ 调色板   │    │ 边缘修复  │    │ 精灵表拼接   │   │
│  │ 映射     │    │ 抗锯齿   │    │ + 元数据导出 │   │
│  └──────────┘    └──────────┘    └───────────────┘   │
│  ┌──────────┐ → ┌──────────┐ → ┌───────────────┐   │
│  │ 动画帧   │    │ 帧对齐   │    │ 导出为 .png  │   │
│  │ 一致性   │    │ 裁剪缩放 │    │ + .tres 引用 │   │
│  └──────────┘    └──────────┘    └───────────────┘   │
└─────────────────────┬───────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────┐
│                  输出层                               │
│  GridAndGroves/resources/ 对应子目录                  │
│  自动生成 .import 文件 + 更新 .tres 引用              │
└─────────────────────────────────────────────────────┘
```

---

## 4. Phase 1：BlockPart 图标生成器

### 目标

为当前 9 个 BlockPart 贴图生成统一风格的高质量替代品，并扩展至 20+ 个图标。

### 工作流

```
1. 定义图标模板（模板.py）
   - 攻击类: Strike, Slash, Pierce, Fire, Ice, Poison
   - 防御类: Shield, Armor, Wall, Regen
   - 功能类: Move, Draw, Discard, Energy, Heal
   - 特殊类: Random, Copy, Destroy, Upgrade
   
2. 每个模板指定:
   - SD prompt 模板（含 {icon_name}, {color_scheme}, {style}）
   - ControlNet 条件图（简单几何轮廓）
   - 期望输出尺寸: 64×64（像素艺术）
   
3. 批量生成管线:
   for each icon in ICON_LIST:
       prompt = PROMPT_TEMPLATE.format(icon_name=icon.name, ...)
       image = sd_pipeline(prompt, controlnet=icon.control, ...)
       image = postprocess_pipeline(image, target_size=64, palette=GAME_PALETTE)
       image.save(f"output/{icon.category}/{icon.name}.png")
```

### 输出

| 输出目录 | 文件数 | 说明 |
|----------|--------|------|
| `output/blockpart/attack/` | 6 | 各攻击类型图标 |
| `output/blockpart/defense/` | 5 | 各防御类型图标 |
| `output/blockpart/utility/` | 5 | 各功能类型图标 |
| `output/blockpart/special/` | 4 | 特殊效果图标 |
| `output/blockpart/` + `metadata.json` | 1 | 图标名称→GamePaths 映射 |

### 代码结构

```
c:\Workspace\GridAndTools\
├── generate_blockpart_icons.py   ← 主入口
├── pipelines/
│   ├── sd_pipeline.py            ← Stable Diffusion 封装
│   └── controlnet_pipeline.py    ← ControlNet 条件生成
├── postprocessing/
│   ├── palette.py                ← 调色板定义与映射
│   ├── edge_fix.py               ← 边缘修复
│   ├── pixelize.py               ← 像素化管线
│   └── animation_align.py        ← 动画帧对齐
├── templates/
│   ├── icon_prompts.json         ← 图标 prompt 模板
│   └── palette_32.json           ← 32 色项目调色板
├── output/                       ← 生成产物
└── requirements.txt              ← 依赖清单
```

---

## 5. Phase 2：Stat 图标生成器

### 目标

将现有的 3 个 Stat 图标扩展至 10+ 个，保持与 BlockPart 图标一致的风格。

### 新增 Stat 列表（建议）

| Stat 名称 | 效果 | 图标概念 |
|-----------|------|----------|
| Growing | 每回合增长 | 🌱 嫩芽 |
| Shooting | 附加伤害 | 🏹 箭矢 |
| Vulnerable | 易伤 | 💔 碎裂心 |
| Strength | 力量 | 💪 肌肉/拳头 |
| Weak | 虚弱 | 下垂的剑 |
| Poison | 中毒 | ☠️ 骷髅/毒液 |
| Regeneration | 再生 | ❤️‍🩹 心跳 |
| Thorns | 荆棘 | 🌵 尖刺 |
| Burn | 灼烧 | 🔥 火焰 |
| Slow | 迟缓 | 冰晶/雪花 |

### 方法

与 Phase 1 共用同一管线，仅更换 prompt 模板和输出目录。

---

## 6. Phase 3：敌人精灵生成器

### 目标

将现有的 10 个敌人静态 PNG 升级为带 idle/attack 双态动画的像素精灵表。

### 挑战

这是最困难的部分，因为：
- 10 个敌人风格需统一
- 每个需要至少 2 种动画状态
- 各帧一致性要求高

### 方案 — AnimateDiff + ControlNet 管线

```
每个敌人：
┌─ 步骤 1: 用 Midjourney/SDXL 生成概念图（全彩，非像素）
├─ 步骤 2: 用 ControlNet (canny) 提取线稿约束
├─ 步骤 3: 用 AnimateDiff 生成 8 帧动画序列（idle: 4 帧循环）
├─ 步骤 4: 提取最佳帧，再生成 attack 序列（4-6 帧）
├─ 步骤 5: 后处理管线（调色板映射 + 边缘修复 + 像素化）
├─ 步骤 6: 帧对齐（质心对齐 + 尺寸归一化）
├─ 步骤 7: 拼接为精灵表（SpriteSheet 布局）
└─ 步骤 8: 生成 .tres 引用元数据
```

### 敌人动画帧规划

| 敌人 | Idle 帧 | Attack 帧 | 特殊帧 |
|------|---------|-----------|--------|
| Goblin | 4 | 4 | 受击 2 |
| Slime | 4 | 3（伸缩） | 分裂 4 |
| Bat | 4（飞） | 3（俯冲） | 受击 2 |
| Orc | 4 | 6（挥砍） | 受击 2 |
| Skeleton | 4 | 4（射箭） | 散架 4 |
| Wolf | 4 | 4（扑咬） | 受击 2 |
| Gonh (精英) | 6 | 6（双阶段） | - |
| Demon (Boss) | 6 | 8（多阶段） | 变身 6 |
| Dragon (Boss) | 6 | 8（吐息） | 受伤 4 |
| King (Boss) | 6 | 6（召唤） | 护盾 4 |

---

## 7. Phase 4：玩家动画精灵生成器

### 目标

解决当前 `Player-export.png` 缺失问题，生成完整的玩家精灵表，支持：

- 待机 idle（4-6 帧呼吸循环）
- 行走（6-8 帧循环）
- 攻击（4-6 帧，含武器轨迹）
- 受击（2-3 帧）
- 胜利（4 帧）

### 方案

与 Phase 3 类似，但使用更严格的 ControlNet 约束（openpose 固定骨架），确保不同动作间角色比例一致。

### 与现有代码的对接

`ActorSprite.gd` 当前调用 `play("default")`。新精灵表需要：

1. 统一的 sprite sheet 布局（约定：每行一个动画，帧宽等高）
2. 更新 `ActorSprite.gd` 中的动画帧定义
3. 或使用 Godot `SpriteFrames` 资源（推荐）

---

## 8. Phase 5：背景与 UI 元素生成器

### 目标

- 生成 2-3 层 parallax 战斗背景（森林/地下城/火山主题）
- 替换当前纯色 MainMenu/GameOver 背景
- 生成事件场景插图

### 方法

使用 SDXL-Turbo（4 步推理）批量生成大尺寸背景（1920×1080），然后后处理调色板映射到像素风格。

---

## 9. 使用方式

### 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 生成 BlockPart 图标
python generate_blockpart_icons.py --all

# 3. 生成 Stat 图标
python generate_stat_icons.py --all

# 4. 生成敌人精灵（逐个）
python generate_enemy_sprites.py --enemy goblin --animations idle,attack

# 5. 生成玩家精灵
python generate_player_sprites.py --animations idle,walk,attack,hurt,win
```

### 配置文件

每个生成器读取 `config.json` 获取：
- 模型路径和参数
- 输出目录映射到 Godot 资源路径
- 调色板文件路径
- ControlNet 配置

---

## 10. 附录：推荐本地模型与远程服务

### 本地模型（全部在 8 GB VRAM 内运行）

| 优先级 | 模型 | 用途 | 显存占用 | 速度 |
|--------|------|------|----------|------|
| ⭐1 | **SD 1.5 + Pixel LoRA** | BlockPart/Stat 图标 | ~3 GB | 快 |
| ⭐2 | **AnimateDiff + SD 1.5** | 敌人/玩家动画帧 | ~5 GB | 中 |
| ⭐3 | **SDXL-Turbo** | 背景/插图快速生成 | ~6 GB | 极快 |
| ⭐4 | **ControlNet (canny/lineart)** | 动画帧一致性控制 | ~4.5 GB | 中 |
| ⭐5 | **IP-Adapter** | 风格迁移锁定 | ~4 GB | 中 |

### 远程 API（辅助）

| 服务 | 用途 | 成本 |
|------|------|------|
| **Midjourney V6** | 概念设计、风格参考 | $10-30/月 |
| **GPT-4o / Claude** | 提示词工程、脚本辅助 | API 按量 |
| **Replicate** | 云上跑 SD/FLUX 模型 | ~$0.01/张 |

### 不建议本地运行的模型

| 模型 | 原因 |
|------|------|
| FLUX.1-dev fp16 | 需要 12+ GB VRAM |
| SDXL fp16 全精度 | 刚好在边界，影响其他工具使用 |
| 7B+ LLM 本地运行 | VRAM 不够，可用 API 替代 |
| Video Diffusion（如 Stable Video） | 需要 12+ GB VRAM |
