# Relation V1 窗口注意力性能修复

日期：2026-12-04。适用问题：前 15 轮 warm-up 正常，第 16 轮开启关系分支后训练突然变慢。

## 改动

1. 新实验默认每组窗口从 4 增至 64，仍以窗口组限制临时显存，不构造全图密集注意力。
2. 有效 Query/Context 只索引一次，再用一次 `split` 产生各组视图，避免逐组索引/切片的反向反复生成全尺寸梯度。
3. 各组结果先拼接，最后只进行一次 scatter；旧实现每处理一组都复制整幅窗口特征。
4. 全局 K/V 的重复展开移入 checkpoint 内部，减少为反向保存的重复输入。
5. 七维相对偏置 MLP 的第一层按 Query/Key 分解：`Linear([xq-xk,yq-yk,dq,dk,vq,vk,g]) = Qterm + Kterm`，再执行原来的 SiLU 和第二层 Linear。省去七维成对输入以及对每个像素对重复的第一层投影。

模型层数、角色/距离、全局摘要、权重名称和形状保持不变。分组与代数重排会产生浮点舍入差异，不承诺逐位复现旧训练轨迹。FP32 前后向及 CPU BF16 已做对比；2026-12-04 已在云端 RTX 6000D 上通过 CUDA FP16 输出与梯度对比，性能相关 6 项回归测试全部通过。

1024 输入、batch16、有效视野铺满时，两层分别有 16384/17424 个窗口。chunk4 共调用 8452 组；chunk64 共调用 529 组。实际有效视野较小时会跳过全无效窗口。调用数减少约 16 倍不等于整网加速 16 倍。

## 云端恢复已有训练

将压缩包内的新版源码更新到原云端项目目录；保留原 `runs/`、`data/` 与 `artifacts/splits/`。不能只修改旧代码的 JSON：否则旧版 resume 检查会因模型配置不同而报错，而且全尺寸复制问题仍存在。

```bash
python train.py \
  --config runs/relation_v1/config.json \
  --resume runs/relation_v1/last.pt \
  --out runs/relation_v1_fast \
  --window-chunk-size 64 \
  --device cuda
```

新目录保留原训练产物。这里只调整运行时窗口分组；优化器、scheduler、scaler、模型参数和轮次均从 checkpoint 恢复，不需要重做 warm-up。启动日志显示实际 `window_chunk_size` 和 `resume_next_epoch`。若 checkpoint 保存的是第 15 轮（内部 epoch=14），会继续第 16 轮；若保存了更晚轮次，则从那个轮次之后继续，不会自动回退。

保存的旧配置中 chunk=4 会被 CLI 覆盖为 64，并写入新运行目录的 config.json。输入大小、batch size、累计步数、学习率及模型结构仍严格校验，不能借此同时改动训练配方。若显存不足，可改 `--window-chunk-size 32`；不要未经实测直接把所有窗口一次展开。

新的 `best.pt` 仍只在 alpha=1 的完整阶段选择。日志中的 `grad=0.000` 在累计前几步可能只是尚未到 optimizer step，不表示该 batch 没有反向传播。

## 先测云端耗时和显存

以下仅使用合成输入进行前后向，不更新参数，不写训练 checkpoint，不读取测试集。`--scope model` 强制启用完整关系分支，即使所加载权重来自 warm-up。

```bash
python profile_relation.py \
  --config runs/relation_v1/config.json \
  --checkpoint runs/relation_v1/last.pt \
  --scope model --device cuda --chunks 32 64 128 \
  --warmup 1 --rounds 3 \
  --out artifacts/relation_performance/cloud_model.json
```

默认沿用保存配置中的输入大小与 batch size。报告包括前向、反向中位耗时及峰值 CUDA 已分配显存；合成输入整幅有效，开销不等于真实训练，不包含 DataLoader、optimizer 和每批诊断。显存不足的组合记录 `out_of_memory`；选择能容纳且实际最快的分组。

比较旧/新关系层（旧实现只保留在测试参考文件中）：

```bash
python profile_relation.py \
  --config runs/relation_v1/config.json \
  --scope relation --device cuda --include-reference --chunks 64 \
  --warmup 1 --rounds 3
```

旧参考在大输入下仍然很慢，可以先只测优化版。relation scope 不计 backbone 和 EDT；model scope 才测完整网络。

```bash
python -m unittest discover -s tests -p 'test_relation_performance.py' -v
```

该命令同时验证旧/新 FP32 前后向、CPU BF16、CUDA FP16（有 GPU 时）、空视野与旧 checkpoint 的完整续训路径。

## 本机已测结果

环境 PyTorch 2.14.1+cu130，实际执行设备 CPU，4 个计算线程。两层关系模块，合成 512 输入对应的 /4 特征，batch2、dim64，checkpoint 开启；1 次预热、3 次计时，取中位数。

| 实现 | 每组窗口 | 前向+反向 |
| --- | ---: | ---: |
| 旧参考 | 4 | 2454 ms |
| 优化版 | 4 | 1414 ms |
| 优化版 | 32 | 1427 ms |
| 优化版 | 64 | 1579 ms |
| 优化版 | 128 | 1589 ms |

另外，1024 输入对应的 /4 特征、batch1、两次计时中，旧参考前后向为 5966 ms，优化版 chunk64 为 3036 ms，约 1.97 倍。512/base32 全模型加载既有权重后的合成 batch1 前后向约 939 ms。

CPU 上并非分组越大越快。上述测试中 chunk64 相对旧参考约 1.55 倍；云端 GPU 的启动开销、吞吐和显存限制不同，不能据此承诺其耗时或加速倍数。

原始结果保存在 `artifacts/relation_performance/cpu_comparison_factored.json`；更大网格与全模型检查分别见 `cpu_1024.json`、`cpu_model.json`。这些本地结果不包含云服务器测量。

最终回归：46 项测试中 45 项通过，1 项 CUDA FP16 对比因本机无 CUDA 跳过；其中包含从模拟第 15 轮 checkpoint 恢复优化器并完成第 16 轮的 CLI 检查。

## 云端实测与部署（2026-12-04）

环境：RTX 6000D，PyTorch 2.8.0+cu128，FP16，1024×1024，batch16。完整模型加载第 15 轮权重，强制开启完整关系分支；合成输入全部有效，预热 1 次、计时 3 次取中位数。GPU 与其他任务共用，以下是当时负载下的结果。

| 窗口分组 | 前向+反向 / batch | 峰值已分配显存 |
| ---: | ---: | ---: |
| 32 | 16.35 s | 7.98 GiB |
| 64 | 8.69 s | 7.98 GiB |
| 128 | 4.81 s | 7.98 GiB |
| 256 | 3.04 s | 7.98 GiB |
| 512 | 2.85 s | 8.10 GiB |
| 1024 | 2.73 s | 9.01 GiB |

已将云端分组设为 1024，从原 `runs/relation_v1/last.pt`（内部 epoch=14）恢复第 16 轮，输出到 `runs/relation_v1_fast`。原源码备份位于 `artifacts/code_backups/relation_fast_20261204_213154`；原运行目录保留。1024 是这张卡上的实测选择；通用配置仍默认 64，其他显存条件应自行测量。

查看训练：

```bash
tail -f runs/relation_v1_fast/train.log
```

此次训练若之后中断，使用**新目录**中已经更新的 checkpoint 恢复：

```bash
python -u train.py \
  --config runs/relation_v1_fast/config.json \
  --resume runs/relation_v1_fast/last.pt \
  --device cuda
```

新目录的 `last.pt` 会在恢复后的第 16 轮训练与验证完成后首次生成。训练已在后台启动时，无需再次运行上述恢复命令。

原始报告与日志快照：`artifacts/relation_performance/cloud_deployment.json`（发行包中为 `validation/relation_performance/cloud_deployment.json`）。

真实训练日志快照：第 16 轮已运行 68/137 个 batch，累计 155 秒，约 2.28 秒/batch，峰值已分配显存 10.07 GiB；当前梯度范数 1.702，未出现非有限损失。整轮训练加验证尚未完成，不能把该阶段计时视为完整 epoch 实测。原日志的约 73 秒/batch 仅作为历史参考，并非同一负载下的配对基准。
