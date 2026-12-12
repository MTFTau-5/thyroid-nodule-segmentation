# 甲状腺超声：结节—周围环境关系建模 V1 实现说明

更新：2026-12-03。目标：在现有 CNN/U-Net + DSConv 分割工程中，实现具有区域身份、相对距离和局部/全局上下文的边界关系模块。

> **性能更新（2026-12-04）：** 大输入下原 chunk=4 实现开销较高，源码已改为批量窗口计算及一次写回，新配置默认 chunk=64。下方 chunk=4 为原规格值；已有实验使用 `--window-chunk-size 64` 续训，云端 RTX 6000D 已通过 CUDA FP16 对比并实测分组 1024 续训；不同显卡应自行测速选组，详见 `docs/relation_v1_performance.md`。

> **源码实施更新（2026-12-03）：** 当前仓库已实现 V1 主链路、训练/推理、A0—A8 消融配置与离线上下文干预，并执行新增算子/梯度测试、真实 batch 及小样本过拟合。具体命令、结果和未完成项见 `docs/relation_v1.md`。下方原“待实现”说明保留为规格编写时的历史状态；CUDA 与正式多 seed 对照训练尚未完成，不宣称已验证精度收益。

> **文档状态：实现规格，新增模块待编码与验证。** 本次仅修改 README，未获得或修改项目源码，也未运行模型训练。上传版本记载旧工程已实现三层全局注意力、双尺度三步细化、增强/TTA 与 24 项测试；这些属于原文提供的历史状态，本次未独立复核，不能作为新增 V1 已实现的证据。本文的张量契约、配置、伪代码和验收要求是本次新增内容。
>
> **V1 核心：四类软区域 + 距离/区域编码 + 局部组织及全局摘要交叉注意力 + 边界监督。** 普通 CNN 保留区域语义，DSConv 提供连续采样的形状偏置，关系 Transformer 将内外组织信息用于分割细化。是否改善精度是待验证假设。

## 0. 实现范围与旧工程迁移

### 0.1 本轮先完成什么

1. 用预测粗 mask 构造内部、内侧边界、外侧边界、远处背景四类软权重。
2. 构造预测边界的带符号距离和有效性标志。
3. 在 /4 解码特征上保留空间 token；建立带区域身份的局部 Key/Value，以及少量全局区域摘要。
4. 以 CNN + DSConv 融合特征为 Query，经两层交叉注意力读取内外环境。
5. 把关系结果门控融合回解码特征，输出精分割和边界。
6. 实现患者级数据划分、无真值输入泄漏的训练/推理，以及逐项消融。

暂不把自由文本生成、强化学习、直接由上下文预测 DSConv offset、血管/肌肉多类分割作为 V1 必需项。已有属性标签可在主链路稳定后接入辅助头；结构化事实和文本扩展见第 15 节。

### 0.2 配置与兼容性原则

| 项目 | 上传 README 记载的旧增强配置 | 本文 `relation_v1` 首轮配置 |
| --- | --- | --- |
| 输入 | 1024×1024 | 512×512，保持纵横比 letterbox |
| base 通道 | 64 | 32 |
| 瓶颈全局自注意力 | 3 层 | 1 层，单独可关闭 |
| 上下文位置 | /8、/4 | 先只放 /4 |
| 蛇形细化迭代 | 每尺度 3 次 | 1 次蛇形特征提取 |
| 交叉注意力 | 9×9 不重叠窗口、三类重叠提示 | 两层 8×8 窗口，第二层移位 4 格；增加 64 个全局摘要 |
| 区域提示 | 内部/边界/外围 | 四类分区 + 距离 + 有效性 |
| 属性/文本 | 规划 | 继续分阶段接入 |

这里减少通道和尺度是为了先验证新增关系机制、降低调试开销，不代表原增强配置无效。所有新旧对照必须采用相同输入分辨率、骨干、训练预算，不能用两种默认配置的分数直接归因于关系模块。

- 保留旧 `configs/full.json` 和旧运行目录；新增 `configs/relation_v1.json`，不要覆盖已有实验。
- 原 1024/base64 网络也可接入同一模块，配置为 `relation_dim=64` 先控制注意力开销；恢复双尺度/三步应作为后续独立实验。
- 模型 checkpoint 保存 `model_version`、完整配置、标签字典与数据划分哈希。
- 旧 checkpoint 只加载键名及形状完全匹配的参数；打印实际加载/跳过列表。512/base32 和旧 base64 不直接兼容，不能把 `strict=False` 当作成功迁移。
- 文中路径、类名和 CLI 是目标接口，需按现有源码适配；本次不声称这些新命令已经可以运行。

## 1. 数据与任务定义

V1 每个样本对应一个明确目标结节，输出二值 mask。若一张图有多个结节，仅有单个目标的真值且无定位提示，模型可能无法确定目标；应提供病灶 ROI/目标提示或扩展实例分割。不要把一张二值 mask 自动解释成多个已匹配实例。

### 1.1 样本清单

建议 `manifest.csv` 每行一个切面，字段如下：

| 字段 | 必需性 | 约定 |
| --- | --- | --- |
| `image_path, mask_path` | 必需 | 原图和目标结节 mask 一一对应 |
| `patient_id, lesion_id, image_id` | 必需 | 患者/病灶/图像独立 ID；多个切面保持病灶一致 |
| `split` | 必需 | train/val/test，由患者组划分产生 |
| `center_id, device_id` | 建议 | 跨中心或设备评估使用 |
| `margin_clarity, shape_regularity` | 可选 | 两个不同属性；缺失用空值或 -1 |
| `malignancy_label, label_source, certainty` | 可选 | 0/1 仅用于确定且正确匹配病灶的标签 |
| `spacing_x_mm, spacing_y_mm` | 可选 | 原图像素标定，没有就不输出毫米值 |
| `view, laterality, report_id` | 可选 | 来自元数据，不从界面文字猜测 |

每张图保存 `original_hw, resized_hw, pad_ltrb, crop_xyxy, scale_xy`。先按患者划分再拟合归一化参数/选择增强和阈值。同患者的左右叶、重复图像、视频邻帧不能跨集合。

若没有可靠 patient_id，先核查来源；不得把随机图像划分包装成患者独立结果。

### 1.2 保留真实上下文

- 优先使用无标尺、测量点、文字叠加的原始帧。固定界面裁剪规则应与诊断标签无关。
- 输入完整有效超声视野，或由实际推理可获得的检测框/人工提示生成扩大 ROI。
- 不能训练时用真值框精准裁剪，测试时却假定该框自动存在。使用人工 ROI 时明确这是有提示任务。
- 不把 mask 外像素置零，不只裁结节本身；否则无法学习周围关系。
- 确定性缩放加 letterbox 到 512×512；图像双线性、离散 mask 最近邻。有效视野 `valid` 与 padding 分开记录。
- 空白 UI 区、扇形外区域和 letterbox padding 不参与监督与 token 汇聚；视野 mask 不能由结节真值生成。
- 旋转等几何增强同步作用于 image/mask/valid；图像强度增强不改变 mask。
- V1 默认水平翻转和 ±10° 旋转、轻度增益/散斑。先不启用强弹性形变，避免轮廓属性监督与增强后形状矛盾。若预测侧别，翻转必须同步更新侧别或关闭。

## 2. 总体网络与张量契约

### 2.1 主网络

```mermaid
flowchart TD
    X["超声图像与有效视野"] --> E["CNN 编码器 F1—F4"]
    E --> G["瓶颈全局自注意力"]
    G --> D["U-Net 解码至 /4 特征 U"]
    E -->|"多尺度跳跃连接"| D
    D --> P["粗分割 P0"]
    P --> R["四类软区域与距离图"]
    D --> C["普通 CNN 区域特征"]
    D --> S["DSConv x/y 形状特征"]
    C --> Q["边界候选 Query"]
    S --> Q
    C --> KV["局部 tokens 与全局区域摘要"]
    R --> KV
    R --> Q
    Q --> T["两层区域交叉注意力"]
    KV --> T
    T --> F["门控残差融合"]
    D --> F
    F --> O["精分割头"]
    T --> B["边界辅助头"]
```

U-Net 是多尺度组织骨架；瓶颈自注意力提供整体语义，区域交叉注意力专门用于细化。注意力权重是模型内部相关性，不等于解剖邻接事实或因果关系。

### 2.2 默认 512 配置

设 `B` 为 batch size，`C=32`，关系维度 `D=64`。

| 名称 | 尺寸 | 运算 |
| --- | --- | --- |
| image | `[B,1,512,512]` | 灰度输入 |
| stem | `[B,16,256,256]` | stride2 卷积 |
| F1 | `[B,32,128,128]` | ConvBlock，stride2 |
| F2 | `[B,64,64,64]` | ConvBlock，stride2 |
| F3 | `[B,128,32,32]` | ConvBlock，stride2 |
| F4 | `[B,256,16,16]` | ConvBlock，stride2 |
| bottleneck tokens | `[B,256,128]` | 1×1 投影、位置编码、自注意力 |
| decoder1 | `[B,128,32,32]` | 上采样、拼接 F3、ConvBlock |
| decoder2 | `[B,64,64,64]` | 上采样、拼接 F2、ConvBlock |
| U | `[B,32,128,128]` | 上采样、拼接 F1、ConvBlock |
| coarse_low | `[B,1,128,128]` | 1×1 coarse head，logits |
| roles | `[B,4,128,128]` | 四类区域权重 |
| distance, distance_valid | 各 `[B,1,128,128]` | 带符号距离及其可靠性开关 |
| R, Sx, Sy | 各 `[B,32,128,128]` | 普通卷积与蛇形分支 |
| boundary_query_map | `[B,64,128,128]` | Concat 后 1×1 投影 |
| global tokens | `[B,64,64]` | 4×4 空间网格 × 4 个区域 |
| relation_map | `[B,64,128,128]` | 两层交叉注意力结果 |
| U_refined | `[B,32,128,128]` | 门控残差融合 |
| segmentation, boundary, coarse | 各 `[B,1,512,512]` | logits 上采样回输入网格 |

`ConvBlock` 约定两层 `3×3 Conv + GroupNorm + SiLU`，组数应整除通道数（如 8）。上采样到目标 skip 的实际 H/W，避免奇数尺寸误差。最终 sigmoid/阈值化属于推理后处理，不写进 logits 输出头。

瓶颈层：128 维、4 heads、FFN=512、1 层 pre-norm；位置编码按实际网格插值。关闭该层时仍保留通道投影，确保其他形状不变。

## 3. 四类软区域：互斥语义、软权重分配

粗概率：`P = sigmoid(coarse_low).detach()`。先取预测而非真值；detach 仅切断区域构造支路，coarse head 仍直接接受辅助损失。

在 /4 网格上使用半径 `r=2`（核宽 5），定义有效邻域内最大值 `D_r(P)` 和最小值 `E_r(P)`：

$$
w_0=E_r(P),\quad w_1=P-E_r(P),\quad
w_2=D_r(P)-P,\quad w_3=1-D_r(P).
$$

依次为：内部、内侧边界、外侧边界、远处背景。由于邻域包含自身，四项非负且总和为 1；乘 `valid_low` 后，无效位置全零。它们是软几何角色，不是血管/肌肉等组织类别。粗图不确定时，多种角色可同时具有权重。

默认半径对应输入约 8 像素，并非固定毫米，也不是精确解剖宽度。不同分辨率比较时应匹配输入尺度或物理尺度；病灶大小差异明显后再研究多半径策略。

### 3.1 可直接实现的核心函数

```python
import torch
import torch.nn.functional as F

@torch.no_grad()
def build_roles(coarse_logits, valid_low, radius=2):
    # logits 和 valid_low: [B,1,h,w]；valid_low 为 bool
    p = coarse_logits.float().sigmoid()
    valid = valid_low.bool()
    k = 2 * radius + 1
    # 无效邻域在 max 中记为 -1，在 min 中记为 +1。
    # 处理 padding 时不能把人工零背景当成真实组织。
    hi_input = p.masked_fill(~valid, -1.0)
    lo_input = p.masked_fill(~valid, 1.0)
    hi = F.max_pool2d(F.pad(hi_input, (radius,)*4, value=-1), k, 1)
    lo = -F.max_pool2d(F.pad(-lo_input, (radius,)*4, value=-1), k, 1)
    roles = torch.cat([lo, p-lo, hi-p, 1-hi], dim=1)
    roles = roles.clamp(0, 1) * valid.float()
    roles = roles / roles.sum(1, keepdim=True).clamp_min(1e-6)
    return roles
```

输入视野下采样采用保守规则：`valid_low = avg_pool2d(valid.float(), 4, 4) >= 1-1e-6`；只让覆盖范围全部有效的单元成为 token。小尺寸有效区可导致 token 较少，需记录有效比例。

### 3.2 为什么不用旧三类提示

旧 `band = dilate-erode` 与 `outside = dilate-P` 有重叠，难以区分某个 token 位于边界哪一侧。V1 将内外环分开，四类和为 1，便于区域汇聚、角色编码与消融。这是表示方式变更，不表示新分区一定优于旧提示。

## 4. 距离与空间编码

### 4.1 预测带符号距离

由 `P>=0.5` 得到预测二值图 `M`，只在有效视野内寻找不同类别像素：

$$
d_i=\begin{cases}
+\min_{j\in\text{有效背景}}\|i-j\|_2,&M_i=1,\\
-\min_{j\in\text{有效前景}}\|i-j\|_2,&M_i=0.
\end{cases}
$$

这是以像素中心定义的离散带符号距离，边界内外首层像素通常为 ±1，不强称为亚像素精确距离。裁剪到 `[-dmax,dmax]` 再除以 `dmax=16`；单位为 /4 特征网格像素。

- 前景或背景在有效区为空：`d=0, distance_valid=0`，不能伪造边界。
- 两类均存在：有效位置 `distance_valid=1`，padding 置零。
- 空预测仍保留内部/外部软权重与残差通路，不根据粗 mask 硬裁掉所有 Query。
- 初版可用 SciPy EDT 的 CPU 实现，逐样本处理，明确其同步开销；无梯度且输入来自预测，不能预缓存真值距离来替代。

实现 EDT 时不要把 padding 当成背景零点。前景到背景距离输入为 `~((~M) & valid)`，背景到前景距离输入为 `~(M & valid)`；两者只在相应有效像素读取。输入数组外围再 pad 一圈 `True` 后求 EDT 并裁回；事先检查两类存在，避免空集合的库默认行为。V1 不通过阈值或 EDT 传播梯度。

### 4.2 token 身份

局部 token 元数据保存：`xy`、`roles[4]`、`d`、`distance_valid`、`valid`。坐标统一归一化到 padded 特征图 `[-1,1]`，无效位置被 mask。

$$
e_i=W_r w_i+\mathrm{MLP}_{pos}(x_i,y_i)
+\mathrm{MLP}_{dist}(d_i,\mathrm{distance\_valid}_i).
$$

局部 Key 使用 `ProjK(R_i)+e_i`，Value 使用 `ProjV(R_i)`；Query 使用边界状态加同一位置的元数据嵌入。坐标和角色可参与表示，但 Value 主体保留图像内容。

Attention logits 另外使用相对偏置。对每对 Query/Key，输入七维：

`[dx, dy, d_query, d_key, distance_valid_query, distance_valid_key, is_global_key]`

通过 `Linear(7,32) → SiLU → Linear(32,heads)` 生成每头 bias。这里 `d` 已裁剪归一化，`dx,dy` 是归一化坐标差。明确不要把全局区域摘要的平均 d 当成某个真实像素的精确距离。

## 5. CNN 与 DSConv 分支

$$
R=\mathrm{ConvBlock}(U),\quad S_x=\mathrm{DSConv}_x(U),\quad S_y=\mathrm{DSConv}_y(U),
$$
$$
B_0=\mathrm{Conv}_{1\times1}([R,S_x,S_y])\in\mathbb R^{B\times64\times h\times w}.
$$

`B0` 是候选形状特征，不是已确定的边缘。初版每个位置都计算 Query，边界监督促使其学习轮廓；不使用粗 band 作为硬选择条件，以保留修正漏分的机会。

### 5.1 DSConv 算子合同

优先适配已有 `models/dsconv.py`；如果重新实现，先核对作者代码的连续累计偏移定义。下列是本项目 V1 约定，不声称复现 DSCNet 的完整拓扑网络。

- 奇数核 `K=9`，中心 `m=4`。offset head 零初始化，`delta=tanh(raw)*1.0`，单位是本层特征像素。
- x 分支基础采样点沿 x 方向展开，累计 y 向偏移；y 分支沿 y 展开，累计 x 向偏移。
- 中心偏移固定 0；从中心向左右独立累计：`a[m+j]=a[m+j-1]+delta[m+j]`，`a[m-j]=a[m-j+1]+delta[m-j]`，`j=1..4`。两侧偏移可为正或负。
- 像素坐标转 `grid_sample` 归一化坐标时固定 `align_corners=False`，例如 `gx=2*(x+0.5)/W-1`；双线性采样。
- 明确边界模式，V1 用 `padding_mode='border'`；有效视野外仍由 valid 控制监督/token。贴近视野边缘的病例单独分析，边界延拓不是真实组织。
- 将采样轴 K 聚合成输出 C 通道，再接 GroupNorm/SiLU。offset 用 float32 累计，AMP 下检查溢出与梯度。
- 必须检查 x/y、H/W、中心点及正负方向，零偏移应退化为规则的水平/垂直采样。

本版 offset 只由 U 预测。关系模块在 DSConv 之后影响分割特征；不要把它写成“Transformer 直接控制蛇形采样轨迹”。后续若要控制 offset，应新增闭环更新与单独消融。

## 6. 上下文 Key/Value：局部密集 + 全局区域摘要

### 6.1 局部 tokens

/4 网格每个位置对应一个 CNN 特征 token，感受野可重叠，不要求重新切原始图像。以 8×8 窗口组织：一个窗口 64 个 Query，局部最多 64 个 Key/Value。

区域划分是软元数据，不对局部 token 硬分组；一个窗口内没有病灶内部时，仍能读取邻近组织和全局摘要。

### 6.2 全局 64 tokens

把整个 /4 特征图划分为 4×4 个空间格，每格按四类 role 分别做加权汇聚，最多 `4×4×4=64` tokens。保留网格位置，不把全图压成单一背景向量。

对第 k 类区域、第 c 个空间格：

$$
a_i=w_k(i)\,valid(i),\quad m_{ck}=\sum_{i\in c}a_i,
\qquad g_{ck}=\frac{\sum_{i\in c}a_iR_i}{m_{ck}+\epsilon}.
$$

同时汇聚 `xy` 与 d。全局 token 的 role 使用类别 k 的 one-hot；其距离有效性由参与像素的 distance_valid 加权平均得到。`m_ck<1.0`（等效 1 个特征像素质量）则屏蔽该 token，阈值属于可调超参数。

内部细小区域可能不足以形成全局摘要；局部 token 仍保留它，不因全局摘要为空而丢弃。全局摘要没有与局部窗口去重，V1 允许两种分辨率同时读取同一区域，并用 `is_global_key` 区分。

对每个窗口，最终 Key/Value 数为 `64 local + 64 global = 128`，其中无效项在 softmax 前屏蔽。

## 7. 两层区域交叉注意力

```mermaid
flowchart TD
    U["U 与固定预测区域元数据"] --> R["普通 CNN：局部组织特征 R"]
    U --> S["CNN + DSConv：候选边界 B0"]
    R --> L["8×8 局部 tokens"]
    R --> G["4×4 网格 × 四区域摘要"]
    L --> KV["局部与全局 K/V"]
    G --> KV
    S --> A["交叉注意力层 1：shift 0"]
    KV --> A
    A --> B["交叉注意力层 2：shift 4"]
    KV --> B
    B --> C["关系特征 B2"]
    C --> H["边界头"]
    C --> F["门控残差融合"]
    U --> F
    F --> O["精分割头"]
```

两个层参数独立，`heads=4, head_dim=16, model_dim=64, ffn_dim=256`，pre-norm，初版 dropout=0。两层均读取固定 R 及本次 coarse 元数据；第二层 Query 来自第一层输出。不是再次预测 P0，也不是再次运行 DSConv。

单层表示：

$$
Q=\mathrm{LN}(B+E_q)W_Q,\quad
K=\mathrm{LN}(T_{ctx}+E_k)W_K,\quad
V=\mathrm{LN}(T_{ctx})W_V,
$$
$$
A=\mathrm{softmax}(QK^T/\sqrt{16}+b_{rel}+M),\quad
B'=B+W_O(AV),\quad B''=B'+\mathrm{FFN}(\mathrm{LN}(B')).
$$

`Tctx` 已投影到 D=64；上式的 W 为每层多头投影。代码中不要先生成完整 K/V 又重复叠加角色两次。M 对无效 key 为负无穷；先在 float32 中计算 softmax。

### 7.1 窗口移位与 padding

V1 使用非循环的左/上 padding 实现移位：第一层左上偏移 0；第二层左上 pad 4 格，再补右/下到 8 的倍数，分窗计算后裁掉新增 padding。这样跨越上一层窗口边界，又不会让最左和最右像素因 roll 意外相邻。

图像特征、坐标、roles、d 和 valid 必须一致 pad/分窗/还原。全局摘要来自原始未移位网格，两层共享摘要内容但使用不同注意力投影。

- 无效 Query 的输出更新置零，padding 不能产生有效特征。
- 若一个窗口所有 Query 无效，直接跳过该窗口。
- 若全部 key 被屏蔽：临时解屏蔽一个值为零的哨兵 key，注意力输出再显式置零，防止全负无穷 softmax 导致 NaN。
- 正常有效 Query 本身有对应局部有效 Key；异常回退仍需实现以覆盖空视野输入测试。
- 不在正式训练全量保存 attention 矩阵；仅对抽样病例调试导出。

### 7.2 显存预算

512 输入对应 /4 网格 128×128，未移位共 256 窗口；概念注意力分数为 `[B,256,4,64,128]`。B=1 时约 839 万元素，FP32 单份约 32 MiB，尚未包括梯度、相对 bias、两层及 backbone。第二层 pad 后窗口数略增。

禁止构造 `[B,4,16384,16384]` 的全局密集矩阵。相对 bias 的七维两两输入也要按窗口分块生成；否则 MLP 中间激活会显著增加内存。

建议一次处理 4 个窗口，必要时为关系层启用 gradient checkpointing。分块循环只降低峰值临时工作区，不会自动消除所有为反向保留的激活；应结合 checkpoint 实测。1024 输入在 /4 上有四倍位置数，不能假设原 batch size 仍可用。

## 8. 门控融合与输出

$$
z=\mathrm{Conv}_{1\times1}(B_2)\in\mathbb R^{B\times C\times h\times w},
\quad g=\sigma(\mathrm{Conv}_{1\times1}([U,z])),
$$
$$
U_{refined}=U+g\odot z.
$$

门控输出 C 通道、初始 bias=-2，让网络起步主要保留 U；不要同时把 z 投影权重全部置零，否则第一步前面的关系分支拿不到梯度。无需强制 g 仅在粗边界非零，避免锁死漏分区域。

- `seg_head(U_refined)` 输出精分割 logits。
- `edge_head(B2)` 输出边界 logits。
- `coarse_head(U)` 保留粗分割 logits。
- 三者双线性上采样到输入网格，`align_corners=False`。

目标返回接口：

```python
outputs = {
    'segmentation': seg_logits,  # [B,1,H,W]
    'boundary': edge_logits,     # [B,1,H,W]
    'coarse': coarse_logits,     # [B,1,H,W]
    'attributes': {},            # 可选；未启用时为空
}
# debug=True 才附加 roles、distance、gate、offset、抽样 attention。
```

若为兼容旧训练器保留 `intermediate_coarse`，设为 None 并显式过滤，不复制末端 coarse 冒充中间监督。

## 9. 前向伪代码与文件接口

以下是实现流程伪代码，不是已经存在的可运行类。所有 `.shape`、mask 语义应由单元测试核对。

```python
class RelationV1Model(nn.Module):
    def forward(self, image, valid, debug=False):
        skips, deep = self.encoder(image)
        deep = self.global_context(deep)  # 可配置关闭
        u = self.decoder_to_quarter(deep, skips)
        coarse_low = self.coarse_head(u)
        valid_low = conservative_downsample(valid, u.shape[-2:])

        with torch.no_grad():
            roles = build_roles(coarse_low, valid_low, radius=2)
            distance, distance_valid = predicted_signed_distance(
                coarse_low.sigmoid(), valid_low, clip=16)
            meta = build_token_metadata(roles, distance, distance_valid, valid_low)

        r = self.region_conv(u)
        b0 = self.boundary_proj(torch.cat([
            r, self.ds_x(u), self.ds_y(u)], dim=1))
        global_context = self.pool_global_by_role(r, meta, grid=(4, 4))
        b1 = self.relation_layers[0](b0, r, meta, global_context, shift=0)
        b2 = self.relation_layers[1](b1, r, meta, global_context, shift=4)
        z = self.relation_proj(b2)
        gate = torch.sigmoid(self.gate(torch.cat([u, z], dim=1)))
        refined = u + gate * z
        return package_logits(
            self.seg_head(refined), self.edge_head(b2), coarse_low,
            target_hw=image.shape[-2:], debug=debug)
```

| 文件 | 目标职责 / 核心接口 |
| --- | --- |
| `models/region_geometry.py` | `build_roles`、`predicted_signed_distance`、有效视野处理 |
| `models/region_tokens.py` | 局部 metadata、全局加权摘要、窗口分块/还原 |
| `models/relation_attention.py` | `RegionCrossAttentionBlock`、相对 bias、移位/mask |
| `models/context_refinement.py` | CNN/DSConv 与两层关系模块组合、门控 |
| `models/unet.py` | 选择 legacy/relation_v1，返回稳定字典 |
| `models/dsconv.py` | 复用或适配已有连续偏移采样 |
| `models/attribute_heads.py` | 可选属性头与缺失掩码 |
| `losses.py` | 有效区域分割、coarse、边界、属性损失 |
| `data/dataset.py` | manifest、letterbox、valid、属性字典 |
| `engine.py` | warm-up、AMP、梯度裁剪与 checkpoint |
| `evaluation/context_probe.py` | 环带遮挡/匹配扰动与结果导出 |
| `configs/relation_v1.json` | 本文配置，独立于旧 full.json |
| `tests/test_region_geometry.py` | 分区/距离/空预测契约 |
| `tests/test_relation_attention.py` | padding、移位、梯度与全屏蔽回退 |

## 10. 损失：区域正确与边界准确同时监督

默认：

$$
\mathcal L=\mathcal L_{seg}+0.4\mathcal L_{coarse}
+0.2\mathcal L_{edge}+\lambda_a\mathcal L_{attr}.
$$

`lambda_a=0` 为首轮分割实验；有可靠属性标签后从 0.1 起试。所有权重是初始工程选择，不是已验证最优值。

### 10.1 分割与粗分割

两者都采用 `BCEWithLogits + soft Dice`；先对每个样本有效像素归一化，再对 batch 平均，避免大视野样本支配损失。

$$
L_{Dice}=1-\frac{2\sum vpy+\epsilon}{\sum vp+\sum vy+\epsilon},\quad p=\sigma(l).
$$

BCE 先逐像素计算再乘 valid 并除以有效像素数。无有效像素的样本跳过或报数据错误，不能除零。粗 logits 上采样后直接用同一个真值 mask 监督。

### 10.2 边界辅助监督

在输入 512 网格由真值 mask 构造 `Yedge = dilate(Y, r=2)-erode(Y, r=2)`。这里半径 2 是输入像素，与角色图半径 2 个 /4 单元不同，分别设置参数。

构造边界时忽略有效视野外邻居；损失视野再对 valid 向内腐蚀 2 像素，避免图像裁切边被当成病灶边界。接触裁切边病例另行标记，其不可观察轮廓不应被强制补全。

边界使用 soft Dice + 加权 BCE，`pos_weight=clip(n_neg/max(n_pos,1),1,20)` 在当前有效 batch 统计且 detach。没有正边界时 Dice 跳过，BCE 仍抑制伪边；正权重设 1。记录边界正样本比例，防止标签为空却长期不被发现。

边界头不是直接使用距离积分形式的 Boundary Loss；本版不加拓扑损失或强曲率平滑，以免把真实不规则边缘抹平。

### 10.3 属性监督（可选）

从 refined 特征对预测内部、内外环及背景分别加权池化。轮廓规则性头读取内/外环，清晰度头读取两侧与差分；良恶性头如启用，读取各区域汇聚特征。实际维度在配置中固定。

互斥标签 CE，可共存标签 BCE；每个属性仅在已标注且有效样本上计算，按该属性有效样本数归一化，再对本 batch 可用任务取平均。完全缺标注任务不贡献 loss，不把空值当阴性。

几何 mask 能监督轮廓位置，不自动提供回声、清晰度或病理侵犯标签。良恶性仅用于匹配病灶且确定的病例；恶性潜能未定保留单独状态，不能强行映射 0/1。

## 11. 训练配方与配置

### 11.1 建议 JSON

```json
{
  "model_version": "relation_v1",
  "input_size": 512,
  "base_channels": 32,
  "global_attention": {"enabled": true, "dim": 128, "heads": 4, "depth": 1},
  "relation": {
    "enabled": true,
    "scales": [4],
    "refinement_steps": 1,
    "dim": 64,
    "heads": 4,
    "layers": 2,
    "ffn_dim": 256,
    "window_size": 8,
    "shifts": [0, 4],
    "global_grid": [4, 4],
    "region_count": 4,
    "role_radius": 2,
    "distance_clip": 16,
    "distance_backend": "scipy_cpu",
    "detach_geometry": true,
    "global_min_mass": 1.0,
    "relative_bias_hidden": 32,
    "window_chunk_size": 4,
    "checkpoint_attention": true,
    "gate_bias": -2.0
  },
  "dsconv": {"enabled": true, "kernel_size": 9, "offset_step_scale": 1.0},
  "loss": {"coarse": 0.4, "edge": 0.2, "attribute": 0.0, "edge_radius_input": 2},
  "train": {
    "epochs": 150,
    "warmup_epochs": 15,
    "relation_ramp_epochs": 10,
    "batch_size": 2,
    "accumulate_steps": 4,
    "optimizer": "AdamW",
    "lr": 0.0001,
    "weight_decay": 0.0001,
    "scheduler": "cosine",
    "min_lr": 0.000001,
    "grad_clip_norm": 1.0,
    "amp": true,
    "seed": 42
  },
  "attributes": {"enabled": false},
  "inference": {"threshold": 0.5, "tta": false}
}
```

这些值用于开始实验，显存与收敛均须实测。不要为获得高分反复查看测试集调参。依赖建议沿用项目已验证环境；新增 SciPy 后冻结环境清单，不在文档臆造特定包版本兼容性。

### 11.2 三段训练

**阶段 A：epoch 1—15。** 仅 encoder/global/decoder/coarse/seg 分支训练；精分割读 U，不运行关系与 DSConv，边界权重为 0。损失为 seg+0.4coarse。目的是使几何提示不完全随机。

**阶段 B：epoch 16—25。** 启用完整关系链路。残差改为 `U + alpha*g*z`，`alpha=(epoch-15)/10`，边界损失权重为 `0.2*alpha`，coarse 权重不变。几何始终由该次预测产生，不使用真值替代。新增分支随机初始化，优化器从建模时包含全部参数或在此显式添加参数组，避免漏优化。

**阶段 C：epoch 26—150。** alpha=1，按完整损失联合训练；验证集固定监控 Dice、边界 F1、HD95 及失败比例。不要只依据 coarse 的精度选择 checkpoint。

若启用属性头，建议另开同骨干的多任务实验，先冻结视觉训练属性头，再以较低视觉学习率联合微调；不能与无属性 baseline 同时改增强/分辨率后宣称属性有效。

AMP 使用 GradScaler（FP16 时），梯度累计末尾不足 4 个 batch 时按实际累计数归一化并 step；裁剪前先 unscale。seed、优化器、scheduler、scaler、epoch、数据划分一起保存以支持续训。

### 11.3 目标命令（接口实现后）

```bash
python train.py --config configs/relation_v1.json --device cuda --batch-size 2
python evaluate.py --checkpoint runs/relation_v1/best.pt --split test --device cuda
python predict.py --checkpoint runs/relation_v1/best.pt --input data/images --device cuda
```

需在现有入口加入 `model_version`、manifest、valid、warm-up 和新配置解析后才能运行。V1 默认关闭 TTA；TTA 作为固定 checkpoint 上的独立评估，不混入结构收益。

## 12. 推理、坐标还原与导出

推理链路与训练完整阶段保持一致：预处理 → U → coarse → 预测区域/距离 → DSConv/关系模块 → segmentation。函数签名仅接收 image、valid 和可用元数据，不接收 ground-truth mask。

1. 对输入网格 logits 求 sigmoid。
2. 删除 letterbox padding，再插值回原始有效图像或 ROI 尺寸。
3. 若用了 ROI，按保存的 crop 坐标贴回原图；ROI 外为未预测区域，不能自动当作已确认阴性。
4. 最后使用验证集固定的阈值生成二值 mask，初始阈值 0.5。
5. 导出原图概率图、二值 mask、边界概率图、轮廓叠加图和逐病例指标。
6. debug 仅保存抽样病例的四区域图、预测距离、gate、offset 轨迹及 attention 摘要；记录坐标与分辨率。

不默认保留最大连通域，因为它可能删除真实分叶/多灶区域；若后处理有益，需独立验证并在配置中声明。尺寸恢复只能依靠可靠原图标定；单张二维图不能产生第三正交径线。

如果模型输出全空，不自动编造“正常”，返回 `segmentation_status=empty_prediction`，并保留置信度/质量信息供后续判断。

## 13. 实验设计：证明关系模块有效，而不是只展示热图

### 13.1 核心对照

所有实验使用相同患者划分、512/base32、增强、优化步数、最终分割/粗分割/边界监督。无 DSConv 版本仍保留同输入输出形状的普通卷积分支，避免同时去掉边界辅助任务。

| ID | 配置 | 要回答的问题 |
| --- | --- | --- |
| A0 | U-Net，无全局/区域 attention；普通边界分支 | 多头监督基线 |
| A1 | A0 + 瓶颈全局自注意力 | 一般长距离语义收益 |
| A2 | A1 + DSConv；候选特征直接投影门控，不用区域 attention | 连续形状采样贡献 |
| A3 | A2 + 普通交叉注意力 | 一般注意力容量贡献 |
| A4 | A3 + 四区域角色 | 区域身份贡献 |
| A5 | A4 + 距离编码/相对距离偏置 | 内外距离关系贡献，即完整 V1 |
| A6 | A5 去全局摘要 | 远处上下文是否有额外价值 |
| A7 | A5 第二层不移位 | 窗口边界交互是否重要 |
| A8 | A5 DSConv 换等预算普通卷积/一般可变形卷积 | 是否必须使用蛇形连续约束 |
| A9 | A5 + 有标注的轮廓属性监督 | 描述标签是否帮助分割 |

A3 的 64 个全局 token 使用固定 8×8 空间网格的普通池化；A4/A5 使用 4×4×4 区域摘要，保持 token 数一致。A3/A4/A5 相对 bias MLP 输入维度都为 7；关闭的距离分量与有效性分量置零，角色嵌入置零，避免随开关改变主干容量。记录仍存在的有效 token 数差异。

A2 无交叉注意力时保留普通空间混合投影作近似参数/计算预算对照；无法完全匹配时报告实际参数量和 FLOPs/耗时，不把容量差异藏掉。还应补充分割单头 U-Net 作为通用参考，但其与多头版本之差包含监督变化。

最低可先跑 A1、A2、A3、A5，确认完整模型有收益后再补 A4/A6/A7/A8；发表级结论不能只保留有利的消融。

### 13.2 指标与失败规则

| 项目 | 规定 |
| --- | --- |
| 区域 | 原图坐标 Dice、IoU，先逐图再按病灶/患者汇总 |
| 边界 | Boundary F1、HD95；有标定则 mm，无标定则明确原图 pixel |
| 容差 | Boundary F1 初始使用原图 2 pixel，仅作工程约定；跨分辨率数据报告统一物理或归一化容差 |
| 困难分层 | 小结节、医生标注的模糊边界、贴近视野边缘、不同中心/设备 |
| 稳定性 | 至少 3 个 seed，患者级配对 bootstrap 估计差值区间 |
| 资源 | 相同设备测峰值显存、batch1 latency、CPU EDT 占比 |

HD95 采用预测与真值表面双向最近距离合并后的 95 分位，并固定实现。真值非空而预测为空时，HD95 记为无穷/失败，不能丢弃后只汇报成功病例平均值；同时报告失败率和有限病例分布。两者都空时 Dice=1、HD95 不适用；只要任一非空且另一空，Dice=0。

不以当前模型的高不确定性定义“模糊边界真值组”，否则会产生循环评价；优先使用预先固定的医生标签或盲法分层。

### 13.3 上下文干预实验

目的：检查模型是否依赖外部信息、依赖范围多大、这种依赖是否伴随更准确的边界。依赖强并不自动代表依赖正确。

- 固定 checkpoint，在完整输入上得到原始输出。
- 使用真值仅在离线评估脚本中定义外侧环带，分别扰动 0—8、8—24、24—48 输入像素范围；这里的距离以模型输入尺度计，不与原图指标混用。
- 对同一环带分别做平滑模糊、匹配局部统计的噪声填充；补充面积相同但远离病灶的随机区域作为控制。
- 尽量不改变真值内部像素；原始与干预后的输入分别重新运行全链路，不把原始模型内部 token 当真值固定。
- 同时做内部区域扰动作为比较，记录 ΔDice、ΔBoundaryF1、预测边界位移及分层差异。
- 修改图像可能造成分布外伪影；不同干预应结合分析，不凭一次遮挡得出“学习了生理机制”的结论。

真值定义干预区域属于带真值的评估工具，不属于部署推理输入。该脚本与 `predict.py` 分离，防止无意泄漏。

可视化至少同时展示原图、GT、coarse、final、四区域权重和 gate。若 attention 指向文字/标尺，优先查数据捷径；若仅看内部 token，则检查全局有效性与门控是否关闭，而非先增加 Transformer 层数。

## 14. 实现验收与调试顺序

### 14.1 算子级验收（新增功能必须完成）

| 检查 | 通过条件 |
| --- | --- |
| 四区域代数 | 有效像素 roles 非负、和≈1；无效像素全零 |
| 极端概率 | P 全 0/全 1/全 0.5、不规则 valid 均无 NaN；P=0 时有效区域 w3=1，P=1 时 w0=1 |
| 距离 | 合成矩形内正外负，距离裁剪正确；全空/全满 distance_valid=0；padding 不成为最近背景 |
| 真值泄漏 | inference forward 无 mask 参数；损失外无法读取 GT 构造 roles/distance |
| 全局汇聚 | 常量输入的每个有效摘要仍为该常量；空 role 被 mask；padding 不改变结果 |
| 分窗恢复 | shift0/4 的 partition→reverse 等于原张量，覆盖非 8 整除尺寸 |
| padding mask | 改变已屏蔽 Key/Value 的数值不改变有效 Query 的输出 |
| 全屏蔽 | 全无效输入回退有限值，注意力输出零；不会 softmax 全负无穷 |
| DSConv | 零偏移匹配规则采样；x/y 正确；偏移头收到有限非零梯度 |
| 反向传播 | 非退化 batch 下 CNN/DSConv/QKV/relative-bias/gate 都有有限梯度 |
| detach 路径 | 单独对 relation loss 反向时 coarse head 不经 geometry 得梯度；coarse loss 能更新它 |
| AMP/设备 | CPU 几何与 CUDA feature 设备对齐；FP32/AMP 无 NaN，结果差异在记录容差内 |
| 图像恢复 | letterbox/crop 还原与合成标记位置一致 |

### 14.2 冒烟与训练验收

1. 使用合成圆、椭圆和不规则轮廓验证算子；这些检查不证明临床有效性。
2. 单个真实 batch 前向、损失、反向、更新、保存与重载；关闭增强保证可比较。
3. 在 4—8 个训练样本上尝试过拟合，确认 mask 对齐和优化链路工作；不要将其当作泛化结果。
4. 统计一个 epoch 内空粗预测率、各区域质量、全局 token 有效率、distance_valid 比例、gate 均值、offset 幅度与 NaN 次数。
5. 固定验证集比较 A1/A2/A3/A5，再决定是否恢复 1024、双尺度或三步细化。

原文的 24 项旧测试不能替代上述新增验收。README 中只有真正执行并记录命令、环境、结果后，才把状态从“待实现”改成“已通过”。

### 14.3 常见故障

| 现象 | 优先检查 |
| --- | --- |
| loss 很快下降但测试很差 | 患者泄漏、测量点捷径、mask 对应错误 |
| coarse 一直全空 | mask 是否 0/255 正确二值化、损失有效区域、学习率、类别比例 |
| 关系模块几乎无梯度 | gate 饱和、Proj 权重为零、无效 key 过多、误把 R 也 detach |
| DSConv 采样异常 | x/y 对调、align_corners、特征像素与归一化坐标混用 |
| 边缘被抹平 | 过强形变/平滑、边界目标过厚、输出分辨率不足 |
| 加 distance 后不稳定 | coarse 太差、空集合 EDT、训练时错误使用真值距离 |
| 全局摘要全空 | mass 阈值过高、valid 下采样过严、图像/mask 空间映射错误 |
| 显存超限 | 完整全局矩阵、相对 bias MLP 全量展开、保存全量 attention、未 checkpoint |
| 训练很慢 | 每步 GPU→CPU EDT 同步、全局 token 重复拷贝、窗口分块过小 |

## 15. 属性、结构化事实与文本：保留原项目后续目标

本节不属于 V1 分割验收的前置条件。先完成真实关系收益验证，再按标签可用性扩展。

### 15.1 属性头与事实接口

属性/风险头必须从视觉特征预测，不将真实属性或病理标签作为推理输入。每个字段保存对象、来源、状态；空预测、低置信度、未知、明确阴性是不同状态。

```json
{
  "patient_id": "example_001",
  "lesion_id": "R1",
  "site": {"value": "右叶", "source": "exam_metadata", "status": "provided"},
  "shape": {"value": "不规则", "source": "model_prediction", "confidence": 0.88, "status": "candidate"},
  "margin_clarity": {"value": "欠清", "source": "model_prediction", "confidence": 0.84, "status": "candidate"},
  "size": {"value": null, "unit": "mm", "status": "missing_calibration"},
  "pathology": {"diagnosis": null, "certainty": "not_provided"}
}
```

上例是虚构接口示例，不是对用户病例的判断，置信度不是预设报告阈值。阈值与校准在验证集确定。

### 15.2 文本生成阶段

先用确定性模板，将允许报告字段按“部位—尺寸—内部表现—轮廓/边界—风险”组织；未知字段省略或明确缺失。上述例子可输出“右叶见结节，轮廓不规则，边界欠清”，不能添加未提供尺寸或病理诊断。

有足够逐病灶配对文本后，再训练 `事实序列 → 文本解码器`，交叉熵训练起步。第一版文本模块只读结构化事实，不读原始视觉 token，方便核对事实来源。尺寸/数量/侧别优先槽位复制。

生成后重新解析事实，检查对象归属、数值、否定、不确定性与新增内容；失败回退模板。解析器也需评估，不认为它绝对可靠。语言相似度指标只能补充，重点统计事实正确率、覆盖率、侧别/数值错误与无依据新增。

视觉预测事实与文本训练配对时，使用独立集或 out-of-fold 预测；不要把错误预测字段与矛盾的正确报告强行配对，让生成器学会绕过输入。强化学习在模板和监督生成可靠之后才考虑，不属于当前实现要求。

### 15.3 超声与术后病理边界

- 影像分支输出影像属性与风险；既有病理报告中的亚型、显微侵犯及淋巴结阳性/送检比例保存在独立外部信息命名空间。
- “疑似”“考虑”“恶性潜能未定”必须保留，不能自动变成确诊。
- 左右叶不同病灶分别绑定，整份患者病理报告不能直接作为每张超声图的目标文本。
- “甲状腺被膜”与“肿瘤包膜”保留不同字段。
- 只有患者级多切面配对、标定或外部可靠测量齐全时才输出相应维度的尺寸。

## 16. 参考来源与创新表述

本文是拟议实现规格，不是已发表方法复现或实测结果。保留下列已有参考入口用于核对算子与对照设计；新增关系模块公式以本文定义为准。

| 参考 | 用途 | 链接 |
| --- | --- | --- |
| Dynamic Snake Convolution，ICCV 2023 | 连续偏移采样；其管状结构假设不能直接视为结节收益证据 | [论文](https://openaccess.thecvf.com/content/ICCV2023/html/Qi_Dynamic_Snake_Convolution_Based_on_Topological_Geometric_Constraints_for_Tubular_ICCV_2023_paper.html) · [作者代码](https://github.com/YaoleiQi/DSCNet) |
| TransUNet，2021 | CNN token 与 U-Net 解码结合的参考 | [论文](https://arxiv.org/abs/2102.04306) |
| Gated-SCNN，ICCV 2019 | 语义与形状特征门控的参考 | [论文](https://openaccess.thecvf.com/content_ICCV_2019/html/Takikawa_Gated-SCNN_Gated_Shape_CNNs_for_Semantic_Segmentation_ICCV_2019_paper.html) |
| TRFE+，2023 | 甲状腺区域先验的对照方向 | [论文](https://doi.org/10.1016/j.compbiomed.2022.106389) |
| BPAT-UNet，2023 | 甲状腺边界监督的对照方向 | [论文](https://pubmed.ncbi.nlm.nih.gov/37244233/) |
| Spatial Prior-Guided Dual-Path Network，2025 | 解剖先验和交叉注意力的对照方向 | [论文](https://pubmed.ncbi.nlm.nih.gov/40794498/) |
| TAZD-Net，2026 | 内部、环带、上下文的区域交互参考 | [论文](https://link.springer.com/article/10.1007/s44163-026-02434-2) |
| Concept Bottleneck Models，2020 | 可核对中间属性的设计参考 | [论文](https://proceedings.mlr.press/v119/koh20a.html) |
| R2Gen，2020 | 条件文本生成参考，原任务为胸片 | [论文](https://aclanthology.org/2020.emnlp-main.112/) |
| RadGraph reward，2022 | 文本事实关系评价/奖励参考 | [论文](https://aclanthology.org/2022.findings-emnlp.319/) |

不把“CNN 与 DSConv 混用”“加入 Transformer”“分割加分类生成文本”直接写成首次创新。需要证明的具体贡献是：明确的内外区域与距离编码，是否使上下文交互更有效地修正连续形状特征，并在患者独立、跨设备等评估下保持收益。未增加腺体/血管/肌肉标签时，模型学习的是结节周边几何与外观关系，不能宣称已学习完整生理解剖图谱。

## 17. 可执行开发清单

原开发建议：按以下顺序逐项完成并打勾，每一步在 git 中独立提交，方便消融与定位问题。当前勾选表示代码与 CPU 验收已执行，未创建 git 提交；GPU 与正式实验状态以 `docs/relation_v1.md` 为准。

- [ ] 固定患者级 split、manifest 与 image/mask/valid 预处理。
- [x] 复制旧配置新增 `relation_v1.json`，保留旧模型运行路径。
- [x] 按表 2.2 跑通普通 U-Net 的 shape 和 coarse 输出。
- [x] 实现四区域与预测距离，完成极端输入/padding 检查。
- [x] 复用 DSConv，完成零偏移和梯度验证。
- [x] 实现全局四区域摘要及位置/距离元数据。
- [x] 实现单层窗口交叉注意力与全屏蔽回退。
- [x] 实现第二层非循环移位与分窗还原。
- [x] 加入门控、精分割/边界头和损失。
- [x] 实现 warm-up、ramp、checkpoint 与配置恢复。
- [x] 完成小批量前后向、原图恢复与资源记录。
- [ ] 完成 A1/A2/A3/A5 初轮正式训练。
- [ ] 补充区域/距离/全局摘要消融和上下文干预。
- [ ] 有收益且标签可靠后，加入属性头与模板报告。

**V1 的交付判定：实现完整、无真值输入泄漏、几何/注意力/梯度验收通过，并提供相同实验条件下的基线与关系模块结果。模型变复杂、热图看起来合理或训练集拟合更好，都不单独构成关系建模有效的证据。**

### 文档校验记录（2026-12-03）

本次已检查 Markdown 代码块闭合、JSON 配置可解析、Python 示例可进行语法解析，以及章节/尺寸约定。当前文档编写环境没有 PyTorch，因此未执行示例张量函数、模型前后向、Mermaid 图像渲染或任何训练实验；这不影响它作为实现规格交付，但上述实现验收项仍全部待完成。
