# HD-2D 像素与 3D 混合美术工业化管线 (`hd2d-art-pipeline`)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

[English](README.md) | [简体中文](README.zh-CN.md)

**一套经过完整独立游戏实战打磨、生成器无关（Generator-Agnostic）的 HD-2D 全品类美术生产规则、离线处理与质检工具箱、4 份自包含 Godot 4 参考着色器及双端 Agent Skill（原生适配 Antigravity、OpenAI Codex 及兼容开放 Agent Skills 规范的非受限客户端）。**

这套工具包把独立开发者做 HD-2D 游戏（2D 立体像素角色 + 2.5D 分层风吹植被 + 3D 像素化古建与耦合气象世界）最容易踩坑、最烧预算的工艺细节沉淀为三层结构：
- **渐进披露 Agent Skill（`skills/hd2d-art-pipeline/SKILL.md` + 8 份按需参考手册）**：让 AI 在开工前先报「高效 / 高质 / 混搭」三档预算并单张试样，严守真八向手性零镜像、绿幕/暮紫分治无损顺序、12 条 HD-2D 世界工艺视觉宪法（`V01–V12`）、5× 胸肩解剖防反手检查与配额异常立即硬停。
- **100% 离线零云端成本的统一 CLI 工具箱（`scripts/hd2d_art.py`，15 条命令）**：无论你的原图/视频来自官方 Gemini API、Google Flow、Veo、Kling、Wan、ComfyUI、Midjourney、Meowa 还是 Aseprite 纯手绘，都能直接接入本地抠底、B2 去溢色、OKLab 四重保护稳色、SHA-256 断点重放 `replay`、V2 软法线烘焙、视频转盘/连招编译、3D GLB 水密/UV2/R13 体检与确定性质检。
- **4 份单文件自包含 Godot 4 参考着色器（`shaders/godot4/`）**：零外部 `#include` 与项目全局变量依赖，覆盖 AgX 校准 `M3-ZeroRim` 体积角色光（含可选 `sharp_cell_enabled` 与单次刀锋掠光）、无开孔柔边 `6.5 FPS` 风草、3D 建筑表面像素化以及 Godot 4.5+ 模板单层锁定屋盖平滑淡出。

---

## 核心管线总览

```mermaid
flowchart LR
    A["任意 AI 生图/视频工具 或 内置 Gemini 2D<br/>(2K 格图 / 绿幕 MP4 / 高模 GLB / 手绘)"] --> B["离线统一 CLI 工具箱<br/>scripts/hd2d_art.py (15条命令)"]
    M["Blender 无头解耦白模<br/>10头型 × 8身型 × 5体型<br/>双套 1A 炭黑勾边奔跑引导"] -->|姿态引导图| A
    B --> C["2D 人形序列帧工坊<br/>绿幕/暮紫 B2 · OKLab 四护稳色<br/>SHA-256 断点重放 · V2 软法线"]
    B --> D["视频转盘/连招编译器<br/>180°/90° 转盘 · N1 相位重定时<br/>G1 回架势 IoU · 双缝跳变门禁"]
    B --> E["3D GLB 与世界工艺<br/>UV2/几何/R13 体检 · 保子网瘦身<br/>Godot VRAM BC7/BC5/BC1"]
    C & D --> F["确定性 QA 哨兵门禁<br/>腾空奔跑 · 浅衣空气隙反差<br/>破洞逆映射 · 五官零改"]
    C & E & F --> G["4 份独立 Godot 4 着色器<br/>M3 AgX · 实体风草 · 3D像素化<br/>防叠黑模板屋盖淡出"]
```

---

## Blender 无头解耦白模姿态引导（实渲效果展示）

以下展示图均由本仓库自带的 `scripts/mannequin/mannequin_guide_driver.py` 在 `12°` 正交仰角下直接渲染（**右肢 = 珊瑚橙 `#F97316`**、**左肢 = 天青蓝 `#06B6D4`**），用于在送入任意 AI 生图工具前锁死 3D 体积、头身比例与前后肢遮挡关系：

### 1. 三轴解耦（`10 头型 × 8 身型 × 5 体型`）与绿/紫双底色分治
头饰、衣形与体型骨架完全正交组合；默认输出 `#00B140` 绿幕，遇到鲜绿衣饰可切换 `#6A359C` 暮紫底防止抠图吃色，帷帽预设自带 `veil_gate` 眼部留存率硬检：

![Blender 解耦白模头型衣形体型组合展示](docs/assets/mannequin_decoupled_presets.png)

### 2. 双套 `1A` 炭黑勾边奔跑引导（`qinggong_c1m` 轻功跑 vs `sprint_a_smooth` 疾跑）
采用裸关节骨架配 `1 px` `#232024` 炭黑轮廓及 `> 0.08 m` 肢体交叠描线，同排共享踩地基线（白色虚线对应 `tier_128` `y = 180` 地面线；腾空帧在 `152..180` 内合法浮空，确保周期内必有真实踩地帧）：

![双套 1A 炭黑勾边奔跑白模对比](docs/assets/mannequin_run_1a_comparison.png)

### 3. 真八向手性（零水平镜像）、兵器防穿地与礼仪道具引导
对比上方东向（`E`）与西向（`W`）：持剑右臂始终保持真实物理手性而非简单镜像翻转，且逐帧通过 `world_tip_min_z >= 0` 防穿地硬检；下方同时展示正面挥剑与 `scholar_tea_4f` 宽袖奉茶引导：

![真八向手性与挥剑奉茶白模展示](docs/assets/mannequin_actions_and_handedness.png)

---

## 首次装完如何生图？（内置 Gemini API vs 任意工具接驳）

本 Skill 的核心设计是**生成器无关**，绝不绑死单一云端服务：
1. **方式一 · 直接调用内置官方 Gemini API（`hd2d_art.py gemini-2d`）**：
   - 安装可选 SDK（`pip install -e ".[gemini]"`），在当前终端注入 `GEMINI_API_KEY`，默认 `[DRY-RUN]` 零扣费先核对提示词和底色排格：
     ```bash
     # 2K #00B140 绿幕 4x2 角色序列帧（鲜绿衣改用 --bg-mode twilight_purple）
     python -B skills/hd2d-art-pipeline/scripts/hd2d_art.py gemini-2d generate \
       --preset custom --job-id hero_walk_vol1 --bg-mode chroma_green --grid 4x2 \
       --aspect-ratio 16:9 --image-size 2K --prompt "Crisp HD-2D pixel-art swordsman..."
     ```
   - 核对无误后再显式追加 `--confirm-spend --max-calls 1` 实跑，产出原图直接交给 `cutout` / `keyframes` / `replay` 本地后处理。
2. **方式二 · 接驳任意外部生图工具或手绘原图**：
   - 用网页版 Gemini、Google Flow、Midjourney、ComfyUI、GPT Image 或 Aseprite（可配合 `mannequin` 渲染的姿态引导图）生成 `#00B140` 绿幕或 `#6A359C` 暮紫 2K 格图，存到仓外短英文目录后直接喂给 `cutout` / `keyframes` / `replay` → `normals` → `qa`。

---

## 包含内容一览

### 1. 渐进披露 Agent Skill（`skills/hd2d-art-pipeline/`）
- [`SKILL.md`](skills/hd2d-art-pipeline/SKILL.md)：精炼顶层路由（≤120 行），承载分类路由表、6 条不可违背的铁律与 14 个子命令速查，最小化常驻上下文开销。
- [`agents/openai.yaml`](skills/hd2d-art-pipeline/agents/openai.yaml)：OpenAI Codex 自动触发配置。
- `references/01~08.md`（英文主文档，跨模型遵循度最高，仅在对应任务分支按需加载）：
  1. `01-asset-taxonomy-and-budget.md`：HD-2D 三分法（3D 硬质构筑 / 2.5D 植被 / 2D 角色与交互靶）、双层像素密度标尺（前景 `135.16 px/m` vs 环境 `~68 px/m`）、包容靴底基线与三档预算报批机制。
  2. `02-character-4station-pipeline.md`：四站人形工作流——高密排格（`2×2`/`4×2`/`4×4`）、`10×8×5` Blender 解耦白模与双套 `1A` 炭黑勾边奔跑白模（`qinggong_c1m` / `sprint_a_smooth`）、绿幕 `#00B140` vs 暮紫 `#6A359C` 分治 B2 去溢、四重保护 OKLab 稳色、离线 SHA-256 断点重放 `replay`、V2 软法线与 LA8 深度遮罩。
  3. `03-video-turntable-and-combat.md`：两段 `180°` vs 四段 `90°` 转盘路由、高肩对称长柄端点物理镜像锁、`prep-v2v-base` 收招预处理、N1 命中相位重定时与 G1 回架势 `IoU >= 0.85` 门禁。
  4. `04-props-foliage-beasts-vfx.md`：2.5D 柔边风草（禁 `2×` 粗黑边与树冠开孔）、2×2 道具图标、四足野兽与分离式骑乘架构、动态 WebP 转无损 PNG 图集及独立像素特效。
  5. `05-3d-glb-blender-pipeline.md`：防 3D 塑料割裂 6 条铁律、`glb-check` UV2/几何/R13 离线体检、保子网/保 UV 高模瘦身（AABB 漂移 `<0.015m`）及 Godot 4 贴图 VRAM 策略。
  6. `06-qa-sentinels-and-review.md`：真 `\x89PNG` 文件头、洋红泄露、同排共享基线腾空奔跑（`152..180` + 行内踩地 `180`）、浅衣灰蓝描边空气隙反差规则、`hole_review` 破洞逆映射、三哨兵与 5× 胸肩解剖打卡。
  7. `07-generator-adapters.md`：官方 Gemini API 适配器（`white`/`chroma_green`/`twilight_purple` 与 `1x1..4x4`）、可插拔视频 Runner 配置、仓外短英文路径防 Windows `MAX_PATH` 与限速 `HARD STOP` 规范。
  8. `08-hd2d-world-craft-lighting-weather.md`：12 条 HD-2D 视觉宪法（`V01–V12`）、26° 离线灰模试走法、`1H=0.9472 m`/R13 六类家具上限、7 类建筑反偷懒原型、`2048²` 四族像素图集与 UV2 保护、波次 1A AgX/协议 A 模板屋盖淡出、协议 B/C 耦合气象与 3/7/9 FPS 水钟、8 帧同机位消融验收。

### 2. 离线统一工具箱（`scripts/hd2d_art.py`）
| 子命令 | 核心能力 | 依赖 |
| :--- | :--- | :--- |
| `doctor` | 零副作用检查当前 Python 包与可选外部程序（ffmpeg/blender/node/godot） | 仅标准库 |
| `cutout` | 绿幕 `#00B140` / 暮紫 `#6A359C` / 白底向量化抠图、2K 切格与逻辑格 B2 去溢色 | `Pillow`, `numpy`, `opencv` |
| `cutout-white` | 2.5D 植被、道具、图标纯白底洪水抠图与外缘白晕净化 | `Pillow`, `numpy` |
| `keyframes` | 2K 静态关键帧四站处理（自动择高、B2、OKLab、冻结 `standard.png`、整数平移 `final.png`、`hole_review`） | `Pillow`, `numpy`, `opencv` |
| `replay` | 100% 离线 SHA-256 断点重放与单格补丁引擎（未改帧 0 字节变动，`actual_calls=0`） | `Pillow`, `numpy`, `opencv` |
| `normals` | V2 逐格立体软法线烘焙（`A = 128 + (rim_q << 3) + spec_q`、布料防塑料高光、刃芯豁免、2×2 自动对齐） | `Pillow`, `numpy`, `opencv` |
| `mask` | 模块化角色 RGBA8 或 2 通道无损 LA8 纯深度遮罩烘焙 | `Pillow`, `numpy` |
| `head-offsets` | 逐动作抗举剑/马尾干扰的贴地头心 `[dx, dy]` 提取（默认 `tier_128` 并硬检图幅尺寸） | `Pillow`, `numpy` |
| `mannequin` | Blender 4.5–5.3+ `10×8×5` 无头解耦白模驱动（含双套 `1A` 奔跑、取景门禁与帷帽面部留存硬检） | Blender 4.5–5.3+ |
| `video` | 视频绿幕 `prepare` / `prep-v2v-base` / 可插拔 `run` & `video-edit` / 离线 `compile` 抽帧编译 | `Pillow`, `numpy`, `scipy`, `ffmpeg` |
| `qa` | 确定性质检（`inspect-cutout`、三哨兵、`airborne_run`、`check-consistency`、`face-parity`、`check-robe`、`check-spear`、`audit-delivery`） | `Pillow`, `numpy`, `opencv` |
| `gemini-2d` | 可选官方 `google-genai` 2D 生图（支持 `white`/`chroma_green`/`twilight_purple` 及 `1x1..4x4`；默认 `[DRY-RUN]`；实跑须 `--confirm-spend --max-calls <N>`） | 可选 `google-genai` |
| `glb-check` | 只读 3D GLB 面数、世界 AABB、法线偏角（`>1.5°`）、`--check-uv2`、`--check-geometry`、`--r13-category` 与脱敏 `--json` 体检 | `Pillow`, `numpy` |
| `glb-slim` | 保牌匾/保子网（`prim >= 1`）与保 UV 的百万面 GLB 离线瘦身（自动备份原模并校验 AABB 漂移） | Node.js 18+（`scripts/glb/` 下 `npm install`） |
| `glb-vram` | Godot 4 GLB 配套贴图显式 BC7/BC5/BC1 `.import` 压缩策略校验与写入 | 仅标准库 |

### 3. 4 份自包含 Godot 4 参考着色器（`shaders/godot4/`）
零外部 `#include` 与 `global uniform` 依赖，直接拖入工程即可使用：
- [`hd2d_character_volume_m3.gdshader`](shaders/godot4/hd2d_character_volume_m3.gdshader)（AgX 柔肩 `M3-ZeroRim` 体积角色光 + 可选 `sharp_cell_enabled` + 单次刀锋掠光）
- [`hd2d_foliage_wind.gdshader`](shaders/godot4/hd2d_foliage_wind.gdshader)（`6.5 FPS` 阶梯风场 + 柔边抗摩尔纹 + 无树冠角色开孔的纯净实体裁切）
- [`hd2d_surface_pixel.gdshader`](shaders/godot4/hd2d_surface_pixel.gdshader)（3D 建筑/道具表面像素量化 + 接地 AO）
- [`hd2d_roof_smooth_alpha.gdshader`](shaders/godot4/hd2d_roof_smooth_alpha.gdshader)（Godot 4.5+ 模板 `231` 防重檐叠黑平滑屋盖淡出 + `dFdx/dFdy` 无切线法线重建）

---

## 快速上手

### 1. 安装依赖
```bash
# 核心 + OpenCV + SciPy（覆盖全部离线 2D/断点重放/视频/法线/QA 工具）
pip install -e ".[dev]"

# 可选：额外安装官方 Google Gemini SDK（仅用于 gemini-2d generate）
pip install -e ".[all]"

# 可选：安装 Node 依赖以启用 3D GLB 高模瘦身
cd skills/hd2d-art-pipeline/scripts/glb && npm install
```

### 2. 环境自检与离线测试
```bash
python -B skills/hd2d-art-pipeline/scripts/hd2d_art.py doctor
python -B skills/hd2d-art-pipeline/tests/run_all.py
```

### 3. 安装为 Agent Skill（Antigravity / OpenAI Codex / 项目级）

**方式 A · 全局共享目录（`~/.agents/skills/`，Antigravity 与 OpenAI Codex 自动共读）：**
- Windows PowerShell：
  ```powershell
  pwsh -NoProfile -File scripts/install_local.ps1
  ```
- macOS / Linux：
  ```bash
  bash scripts/install_local.sh
  ```

**方式 B · 仅在单个游戏仓库启用：**
将 `skills/hd2d-art-pipeline/` 拷贝到 `<你的游戏仓库>/.agents/skills/hd2d-art-pipeline/`。

---

## 欢迎贡献与社区反哺

非常欢迎各位独立开发者提交 Issue 与 PR，尤其期待以下方向的共建：
- 更多 Blender 解耦白模兵器预设（长枪、长棍、禅杖、弓箭等）；
- Unity URP / Unreal / GameMaker 等其他引擎的 `M3-ZeroRim`、2.5D 柔边风草与防叠黑屋盖淡出 Shader 移植；
- 更强的绿幕/暮紫去溢算法、反白边策略与合成质检用例。

提 PR 前请跑通全量离线测试与开源卫生门禁：
```bash
python -B skills/hd2d-art-pipeline/tests/run_all.py
```

如何把开源底座与私有游戏仓库优雅分层、并在未来把社区改进无痛反哺回自己的游戏项目，请参考 [docs/UPSTREAM_FEEDBACK_GUIDE.md](docs/UPSTREAM_FEEDBACK_GUIDE.md)。

---

## 开源协议

本仓库采用 **MIT + NO CLAUDE License（`MITNC-1.0`，SPDX：`LicenseRef-MITNC-1.0`）**，详见 [`LICENSE`](LICENSE)。
