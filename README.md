# ComfyUI ColorTransfer Pro (v2.0)

高性能、全向量化 PyTorch 色彩迁移与风格锁色节点，专为 ComfyUI 高精插画与视频工作流打造。
High-precision vectorized PyTorch CIE-LAB & OKLab color transfer nodes for ComfyUI.

## ✨ 核心亮点 / Features
- **真 32-bit 浮点色域数学**：严格遵循 IEC 61966-2-1 sRGB ↔ Linear RGB ↔ CIE-LAB / OKLab，零 8-bit 色阶断层。
- **全新 `oklab_chroma_only` 模式**：仅迁移感知色度，100% 锁定原图明暗光影与对比度，无蓝紫/绿发色偏。
- **高光/暗部柔化保护 + Soft Gamut 色域安全映射**：防止高饱和边缘死白或色块溢出。
- **可选源/参考遮罩 + 视频时序防闪（EMA Temporal Smooth）**：原生支持批处理与 Wan2.2 等视频工作流防闪烁。

## 🧩 包含节点 / Nodes
| 节点类名 | 显示名称 | 说明 |
| :--- | :--- | :--- |
| `ColorTransferReinhard` | 色彩迁移到参考图 (真CIE-LAB极速版) | 极简三输入，100% 向后兼容旧工作流 |
| `ColorTransferPro` | ★ 大师级色彩迁移 Pro v2 | 支持 OKLab / 纯色度 / 高光保护 / 遮罩 / 视频防闪 |

## 📦 安装 / Installation
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/AndreHallfes974/ColorTransfer.git
```
重启 ComfyUI 即可使用（零额外依赖，仅需 ComfyUI 自带 PyTorch）。
