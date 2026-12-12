# V1 / A2 与 full_local 的对齐实验

2026-12-08。新实验配置：`configs/relation_v1_aligned.json`、`configs/relation_v1_a2_aligned.json`。

## 已统一

| 设置 | 新 V1 / A2 | full_local |
| --- | --- | --- |
| 主干 base / 全局注意力深度 | 64 / 3 | 64 / 3 |
| 细化位置与次数 | /8、/4，各 3 次 | /8、/4，各 3 次 |
| 参数量 | V1 11,279,673；A2 11,062,953 | 10,758,512 |
| 输入 / batch / 梯度累计 | 1024 / 16 / 1 | 1024 / 16 / 默认 1 |
| AdamW 初始 LR / weight decay | 3e-4 / 1e-4 | 3e-4 / 1e-4 |
| 训练轮数 / 余弦最低 LR | 100 / 0 | 100 / 默认 0 |
| 缩放 | upscale=false，Lanczos | 相同 |
| 数据增强 | 完整采用 full_local 保存的增强字典 | 相同 |
| 分割、粗分割、边界权重 | 1 / 0.4 / 0.2 | 相同 |
| 中间粗分割监督 | /8、/4 粗分割损失取平均 | 相同 |
| seed / 数据划分 / AMP | 42 / artifacts/splits / FP16 | 相同 |

**按用户要求保留：前 15 轮跳过细化分支，第 16～25 轮 alpha 从 0.1 增至 1，边界损失同步渐进。** A2 使用相同日程。full_local 没有这个日程，因此与历史 full_local 的比较仍包含此项差异。

V1 与 A2 新配置逐项对比，只允许 `out` 和 `model.relation.enabled` 不同。V1 启用两层关系注意力；A2 用普通卷积混合替代。蛇形卷积、主干、辅助监督和训练配方相同。两者参数量不完全相等；不能声称是严格等参数量实验。

## 实现

- 新增 Relation V1 的双尺度支持：`/8` 使用 dim=128、FFN=512，`/4` 使用 dim=64、FFN=256。两个尺度参数独立；同尺度三步共享权重，每步消费前一步输出。
- 同一尺度内 coarse 几何固定，不在三步之间重预测，与旧细化的 coarse 使用方式一致。下一尺度的 coarse 从经过中间细化后的解码特征预测。
- `intermediate_coarse` 输出上采样到训练画布，复用现有损失的两尺度粗分割监督。
- 预热时两个细化模块都跳过，但仍训练两个 coarse 头；渐进阶段两个尺度使用相同 alpha。
- 新配置启用 `checkpoint_refinement=true`，按细化步重计算以降低激活显存；关系层继续按窗口组 checkpoint，分组 512。此设置影响显存和运行耗时，不改变预期算子。
- 未启用新选项的旧模型仍按原单尺度、一步运行；旧 state_dict 键名及形状兼容。

## 仍存在的有意差异

1. V1/A2 与旧模型的实际细化算子不同，包括门控、特征投影、角色/距离编码、窗口大小和边界头。不能通过配置把替换模块的每个结构都变成相同。
2. V1/A2 的 global attention 屏蔽无效画布 token；旧 legacy 路径没有该屏蔽。此处保留现有 V1 的有效视野处理，避免为追求表面相同重新引入 padding 上的注意力。
3. 中间尺度当前边界头没有独立边界监督，最终尺度边界损失承担监督；这与旧训练损失结构一致。
4. 同一个 seed 不保证不同架构的所有公共参数初始化逐位相同；结论需要多 seed 验证。历史 full_local 也不是同一运行时状态下的严格配对实验。
5. 历史实验的训练环境/随机性可能不同；新实验不要与旧 checkpoint 续训混用。

## 运行

在项目根目录执行以下命令，从头训练两组模型。

```bash
python -u train.py --config configs/relation_v1_aligned.json --device cuda
```

```bash
python -u train.py --config configs/relation_v1_a2_aligned.json --device cuda
```

输出分别为 `runs/relation_v1_aligned`、`runs/relation_v1_a2_aligned`。不覆盖旧运行目录和旧配置。不要把新结构续训到原 base32 的 checkpoint。

已有训练中断后才使用该新运行目录的 `config.json`、`last.pt` 恢复。最佳模型仍按验证 Dice 保存，同时报告同一 checkpoint 的 IoU、Boundary F1、HD95；不单独拼接各指标最佳值。

## 验证

云端暂存目录完整回归：53 项全部通过，包含 CUDA FP16 新旧注意力数值比较与嵌套 checkpoint 梯度比较。CPU 本地 53 项中 51 项通过、2 项 CUDA 测试跳过。

云端验证目录为 `artifacts/alignment_20261208/`；`validation.log`、`validation_status.json`、`profile_v1.json`、`profile_a2.json` 保存合成基准与真实数据小批训练记录。测试真实训练各 2 批、验证各 1 批，独立 smoke 配置临时关闭预热以覆盖完整分支；正式配置始终保留 15+10 日程。小批运行不提供任何正式精度结论，不读取测试集图像做评估。
