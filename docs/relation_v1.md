# Relation V1 使用与验收记录

更新日期：2026-12-03。实现依据：项目根目录 `README  V1.md`。


2026-12-04 已补充窗口批量与梯度复制优化，旧 checkpoint 的续训参数和实测方法见 [性能修复说明](relation_v1_performance.md)。原配置中的 chunk=4 不会自动被覆盖，恢复时使用 `--window-chunk-size 64`。

## 实现范围

新增独立 `configs/relation_v1.json` 和 `model_version=relation_v1`，保留 `configs/full.json` 及旧运行目录。默认 512/base32、瓶颈一层自注意力、/4 单次 DSConv、两层 8×8 交叉注意力（shift 0/4）、64 个全局区域摘要、门控残差及分割/粗分割/边界头。

- 几何仅来自 detach 后的粗预测：四类软分区、有效区内带符号 EDT、距离可靠性；全空/全满预测不伪造距离。
- Query 使用 CNN/DSConv 融合；局部与全局 Key 带角色、位置、距离编码及七维相对偏置。每次默认处理 64 窗（2026-12-04 性能更新），支持 activation checkpoint；第二层使用非循环 padding。
- valid 同步经过翻转、旋转、弹性增强和 letterbox。瓶颈注意力及关系注意力屏蔽无效 token。分割损失按样本有效像素归一化；边界监督排除视野裁切边。
- 三阶段训练、AMP、尾批次梯度累计、unscale 后裁剪；checkpoint 保存完整配置、版本、标签字典、split 哈希、优化器/scheduler/scaler、随机状态和当前 alpha。`best.pt` 从 alpha=1 的完整阶段开始选择；warm-up 阶段只有 `last.pt`。
- 推理导出原图大小 mask、16-bit 概率图、边界图、valid 图、叠加图和元数据；空预测明确标记。debug 可保存区域、距离、gate、offset 和每层首个有效窗口的前 4 个 Query 注意力（不代表整图）。
- A0—A8 配置、离线上下文干预、原图指标与患者配对 bootstrap 已提供。A8 是普通卷积替换，参数预算并不完全相同，比较时必须报告参数/耗时。

配置沿用现有工程扁平训练字段与 `model`/`loss` 字典，而非直接使用规格文档的嵌套 JSON。属性头、模板报告和文本生成仍为后续范围。

## 数据条件

默认复用 `artifacts/splits/{train,val,test}.jsonl`，启动训练时检查三份清单的患者/group/image 互斥并保存内容哈希。不要重新随机划分已固定的实验。

也支持 `--manifest manifest.csv`：至少包含 `image_path,mask_path,patient_id,split`，建议同时提供经核验的 `image_id,lesion_id,center_id,valid_path`。路径相对于 `--data-root`；`split` 为 train/val/test。缺失病灶 ID 时仅进行图像与患者汇总，不伪造病灶配对。`valid_path` 必须是独立视野标注，不能是结节真值 mask。

当前数据的患者 ID 来自中心名与图像父目录；跨中心患者身份尚未核实，现有清单也没有可靠病灶 ID、物理像素间距或独立视野 mask。未提供 `valid_path` 时默认整幅原始矩形有效，仅剔除 letterbox/增强空白；不会自动识别 UI、标尺或扇形外区域。正式患者独立实验前需核查这些元数据与视野规则。当前采用完整帧，不使用 GT 框裁剪；距离指标统一输出原图 pixel，不声称毫米精度。

## 运行

```bash
python train.py --config configs/relation_v1.json --device cuda --batch-size 2
python evaluate.py --checkpoint runs/relation_v1/best.pt --split test --device cuda
python predict.py --checkpoint runs/relation_v1/best.pt --input data/待预测图像目录 --device cuda
```

有独立视野 mask 时，预测增加 `--valid 视野mask文件或同结构目录`。`--debug-limit 1` 为首张图导出 `.debug.npz`。probability 在无效位置不是有效预测，读取导出结果时同时使用 `.valid.png`。

恢复训练使用运行目录保存的配置；初始化旧权重与续训是两个入口：

```bash
python train.py --config runs/relation_v1/config.json --resume runs/relation_v1/last.pt --device cuda
python train.py --config configs/relation_v1.json --init-checkpoint runs/full_enhanced/best.pt --out runs/relation_v1_init
```

初始化只加载名称和形状相同的参数，终端与 `migration.json` 列出加载、跳过和新初始化参数。不同 base 不保证语义兼容，应查看清单，不能将部分加载当作完成迁移。

```bash
python -m evaluation.context_probe --checkpoint runs/relation_v1/best.pt --split val --limit 8
python profile_model.py --config configs/relation_v1.json --device cuda --rounds 20 --out artifacts/profile_v1.json
python -m evaluation.compare --baseline artifacts/a1/per_image.json --candidate artifacts/a5/per_image.json
```

上下文干预脚本单独读取 GT 定义输入尺度 0—8/8—24/24—48 外环，使用模糊/匹配区域统计噪声，另做内部与等面积远处控制。无法找到足够远处有效像素时不生成该控制；输出记录实际区域面积。所有变体重跑完整模型，指标在原图坐标计算，不能据此直接推断生理机制。配对比较要求两份逐图结果的患者/图像集合完全一致。

正式对照使用 `configs/relation_v1_a1.json`、`a2`、`a3`、`a5` 等，相同 split/输入/训练预算，每个模型至少 3 个 seed，并为每次运行指定独立 `--out`。现阶段没有正式对照结果。

## 已执行验收

本机环境：PyTorch 2.14.1+cu130、SciPy 1.15.3；CUDA 不可用。结果文件位于 `artifacts/relation_v1_validation/`（被 gitignore 排除）。

```bash
python -m unittest discover -s tests -v
python scripts/make_relation_smoke_config.py
python train.py --config artifacts/relation_v1_validation/smoke_config.json --out runs/relation_v1_smoke_final --device cpu --max-train-batches 3 --max-val-batches 2 --no-progress
PYTHONPATH=. python scripts/check_relation_batch.py
PYTHONPATH=. python scripts/check_relation_overfit.py
```

执行内容：

| 项目 | 结果/证据 |
| --- | --- |
| 回归与新增单元测试 | 40 项，包含全部 A0—A8 前后向、CSV/valid、空视野、角色/距离、移位、Key 屏蔽、detach、梯度、CPU BF16、checkpoint、干预与配对 bootstrap |
| 默认 512/base32 真实 batch | forward/loss/backward/AdamW 更新及保存重载一致性；`real_batch.json` |
| 3 epoch 真实数据冒烟 | 128/base8，1 epoch warm-up + 1 epoch ramp + 完整阶段；每 epoch 3 train batch，验证 2 batch；累计步数 4，覆盖不足整组尾批次；`smoke_final.log` |
| 四张训练图过拟合 | 128/base8，关闭增强，100 步；最终代码的训练 Dice 0.090→0.976，loss 2.643→0.439；逐段记录于 `overfit.json`；只用于检查优化链路 |
| 推理/评估/干预 CLI | 单图原图导出、2 张验证图评估、1 张验证图干预已执行；`prediction/`、`evaluation/`、`context_probe/` |
| 512/base32 CPU 资源 | 2,242,749 参数；一次测量约 218 ms/张（2 次计时，随机输入）；`profile.json`。EDT 数字为独立合成微基准，不是实际模型内耗时占比 |

2026-12-04 补充：云端 CUDA FP16 数值比较及峰值显存/完整模型性能测试已完成，详见 [性能修复记录](relation_v1_performance.md)。

还需执行：完整 epoch 统计、正式 A1/A2/A3/A5 多 seed 训练、患者级配对差值区间、跨设备/中心及困难病例分层。当前没有正式测试集分数或关系模块精度收益结论。上述小批量验收不满足规格中“证明关系收益”的最终科研判定。
