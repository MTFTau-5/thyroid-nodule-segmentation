# 当前增强版模型结构

本图依据 `configs/full.json` 与 `models/` 实现绘制，不代表未传配置时的构造函数默认结构。
输入为 `B × 1 × 1024 × 1024`，`base=64`、全局注意力深度 3、注意力头数 4、
蛇形卷积核大小 9、局部窗口 9、多尺度上下文开启、每个尺度细化 3 步。

## 图文件

- `model_architecture.svg` / `model_architecture.png`：完整网络与四个输出分支。
- `boundary_refinement.svg` / `boundary_refinement.png`：单步细化内部结构及三步展开。
- 同名 `.dot` 文件为可编辑的 Graphviz 源文件。

## 特征尺寸

| 阶段 | 通道数 | 特征网格 | 连接 |
| --- | ---: | --- | --- |
| 输入 | 1 | 1024×1024 | 灰度图 |
| Stem | 32 | 512×512 | 3×3 stride-2 卷积 + SiLU |
| Encoder 1 | 64 | 256×256 | skip → Decoder 3 |
| Encoder 2 | 128 | 128×128 | skip → Decoder 2 |
| Encoder 3 | 256 | 64×64 | skip → Decoder 1 |
| Encoder 4 | 512 | 32×32 | /32 瓶颈 |
| GlobalAttention | 256 | 32×32 | 1024 tokens，Transformer ×3 |
| Decoder 1 | 256 | 64×64 | 上采样 + E3 concat + ConvBlock |
| Decoder 2 | 128 | 128×128 | 上采样 + E2 concat + ConvBlock |
| 中间尺度细化 | 128 | 128×128 | 独立 coarse 头 + 三步细化 |
| Decoder 3 | 64 | 256×256 | 上采样 + E1 concat + ConvBlock |
| 末端细化 | 64 | 256×256 | 独立 coarse 头 + 三步细化 |
| 四个输出 | 各 1 | 各 1024×1024 | 各自 logits 经双线性上采样 |

## 连接与监督的关键区别

1. `intermediate_coarse` 和 `coarse` 分别来自两个尺度**细化前**的特征。
2. 每个尺度的三步细化共享权重，coarse 角色图不更新；每一步的特征和蛇形偏移会更新。
3. 两个尺度之间不共享细化参数。中间尺度细化结果进入最后一层 decoder。
4. `segmentation` 来自末端第 3 步的残差更新特征；`boundary` 来自该步的交叉注意力边界特征，
   不来自 segmentation 头，也不是直接由 segmentation 计算得到。
5. `detach_roles=true` 仅切断角色图支路的梯度；两个 coarse 头仍由 Dice+BCE 直接监督。
6. 训练损失为 `Lseg + 0.4 × (Lcoarse + Lmid) / 2 + 0.2 × Lboundary`，屏蔽 padding；
   边界目标由真值 mask 生成，边界 BCE 使用正样本权重。
7. 数据增强和可选 TTA 均在模型外部。TTA 平均还原方向及尺寸后的 sigmoid 概率，不平均 logits。
8. 没有拓扑约束损失；不将本网络描述为完整 DSCNet 复现。

## 重新渲染

在项目根目录执行（Graphviz 只用于绘图，不是分割模型运行依赖）：

```bash
dot -Tsvg docs/model_architecture.dot -o docs/model_architecture.svg
dot -Tpng -Gdpi=150 docs/model_architecture.dot -o docs/model_architecture.png
dot -Tsvg docs/boundary_refinement.dot -o docs/boundary_refinement.svg
dot -Tpng -Gdpi=150 docs/boundary_refinement.dot -o docs/boundary_refinement.png
```

图中中文字体使用 `Noto Sans CJK SC`；其它机器缺少该字体时需安装或替换为可用中文字体。
