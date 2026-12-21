# RTX 4090 上的 Jittor 复现：MNIST 50 轮从零训练

实验使用单张 RTX 4090 24 GB、Jittor 1.3.11.0、Python 3.12.3、g++ 12.4.0 和 FP32，运行记录的 CPU 为 AMD EPYC 7402。Jittor 使用自带的 CUDA 12.2、cuDNN 8 环境，与系统 PyTorch 分开运行。

## MNIST 质量

测试集共 10,000 张图。给定首像素后，每图预测 783 个像素，按 7,830,000 个目标计算 bits/dim，越低越好。四组均从零训练 8 层模型，使用完整训练集 60,000 张、batch 10、RAdam、学习率 10⁻⁴，Softmax 与 Causal Linear 各使用种子 1229 和 3407。每组训练 50 轮，每轮更新 6,000 步，共 300,000 步。

| 模型 | 种子 | 第 1 轮测试 bpd | 第 50 轮测试 bpd | 第 50 轮训练 bpd | 最低测试 bpd（轮次） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Softmax | 1229 | 1.279628 | 0.864215 | 0.873631 | 0.821227（47） |
| Softmax | 3407 | 1.110239 | 0.832996 | 0.883323 | 0.832996（50） |
| Causal Linear | 1229 | 1.281087 | 0.907314 | 0.878781 | 0.845379（49） |
| Causal Linear | 3407 | 1.217460 | 0.857295 | 0.890852 | 0.857295（50） |

主结果固定取第 50 轮：Softmax 的两种子均值为 **0.848606 bits/dim**，样本标准差 0.022075；Causal Linear 的均值为 **0.882305 bits/dim**，样本标准差 0.035369。两个种子均为 Softmax 更低，双种子平均差值为 +0.033699 bpd（Linear 减 Softmax）。最后 10 轮（每模型两种子共 20 个测试值）均值为 0.858298 和 0.867235，差值为 +0.008937 bpd。最低测试值仅用于描述曲线；每轮均在测试集上评估，主结果不按最低点挑选检查点，保存的是第 50 轮的权重。

[完整质量：Softmax 1229](mnist_full_s1229/metrics.json) · [Softmax 3407](mnist_full_s3407/metrics.json) · [Causal Linear 1229](mnist_linear_s1229/metrics.json) · [Causal Linear 3407](mnist_linear_s3407/metrics.json) · [论文](https://proceedings.mlr.press/v119/katharopoulos20a.html)

## 与已有结果的比较

与原论文 Table 1 比较时，本次训练预算为 50 轮、双种子，论文为 250 轮：

| 来源 | 训练预算 | Softmax bpd | Causal Linear bpd | Linear − Softmax |
| --- | --- | ---: | ---: | ---: |
| 原论文 Table 1 | 250 轮 | 0.621 | 0.644 | +0.023 |
| 本组 Jittor 4090 | 50 轮，两种子均值 | 0.848606 | 0.882305 | +0.033699 |

两个种子的第 50 轮均为 Softmax bpd 低于 Linear，差值方向和量级与论文接近。本次结果比论文高约 0.228 bpd（Softmax）和 0.238 bpd（Linear），对应 50 轮缩减预算下的复现，未达到论文的绝对质量。论文使用 250 轮，本表用于比较两种注意力的相对关系，不能将两行的绝对差值当作同预算的复现误差。

本组开题阶段的 PyTorch A30 基线使用相同结构、batch、学习率和 RAdam 各训练 5 轮、两个种子。取双方都已完成的前 5 轮作同轮次对照：

| 第 5 轮测试 bpd | PyTorch A30 | Jittor RTX 4090 | Jittor − PyTorch |
| --- | ---: | ---: | ---: |
| Softmax | 0.956218 | 0.983086 | +0.026868 |
| Causal Linear | 0.980701 | 0.989794 | +0.009094 |

第 5 轮两者量级接近，Jittor 的 bpd 分别高 0.026868 和 0.009094，即同轮次时略高于 PyTorch A30 基线。本组 Jittor 最终 50 轮均值 0.848606 和 0.882305 低于 PyTorch 5 轮的 0.956218 和 0.980701，来自更多训练轮数，不是同预算的框架比较。PyTorch 基线中复评作者权重的 0.614203 和 0.637561 bpd 来自作者已训练 250 轮的权重，同样不是本组 PyTorch 从零训练 5 轮的结果。

## 曲线波动与记录完整性

测试 bpd 不是单调下降。例如 Softmax 1229 第 37 轮由 0.853859 升到 1.032179，下一轮回落到 0.878600；Linear 3407 第 35 轮由 0.890293 升到 1.106919，下一轮回落到 0.878957。这些回升出现在完整 10,000 张测试集上，分析和报告保留全部轮次。第 50 轮也不一定是各运行的最低点：Softmax 1229 和 Linear 1229 的最低值分别在第 47、49 轮，Softmax 3407 和 Linear 3407 的最低值在第 50 轮。

四份训练日志均为启动信息后接恰好 50 条逐轮 JSON，每条与对应 `metrics.json` 的 `history` 逐值一致；轮次连续 1–50，步数为 6,000 的倍数直至 300,000，训练和测试 bpd 均为有限值。日志中未发现 Traceback、异常中止或非有限损失。四个 `last.npz` 均可读取，每个含 134 个模型权重/缓冲区数组及优化器的一阶、二阶矩；全部浮点数组均为有限值。`steps=300000`、`lr=1e-4`，`meta.spec` 与对应目录的注意力、种子、数据量和 batch 一致，`meta.history` 与 `metrics.json` 完全一致。

## 原始结果

| 模型、种子 | 逐轮指标 | 第 50 轮权重与优化器状态 | 运行日志 |
| --- | --- | --- | --- |
| Softmax 1229 | [metrics.json](mnist_full_s1229/metrics.json) | [last.npz](mnist_full_s1229/last.npz) | [mnist-full-s1229.log](mnist_full_s1229/mnist-full-s1229.log) |
| Softmax 3407 | [metrics.json](mnist_full_s3407/metrics.json) | [last.npz](mnist_full_s3407/last.npz) | [mnist-full-s3407.log](mnist_full_s3407/mnist-full-s3407.log) |
| Causal Linear 1229 | [metrics.json](mnist_linear_s1229/metrics.json) | [last.npz](mnist_linear_s1229/last.npz) | [mnist-linear-s1229.log](mnist_linear_s1229/mnist-linear-s1229.log) |
| Causal Linear 3407 | [metrics.json](mnist_linear_s3407/metrics.json) | [last.npz](mnist_linear_s3407/last.npz) | [mnist-linear-s3407.log](mnist_linear_s3407/mnist-linear-s3407.log) |

## 从仓库根目录复跑

训练需在 Jittor 独立环境运行，以下例子假定 `MNIST` 指向 MNIST 原始数据目录。

```bash
export NVIDIA_TF32_OVERRIDE=0
python -m src.train --device cuda --dataset mnist --data "$MNIST" --attention full --batch 10 --epochs 50 --seed 1229 --run-dir runs/mnist-full-s1229
```

其余三组将 `--attention` 在 `full`、`causal-linear` 间切换，将 `--seed` 设为 1229 或 3407，并为每组使用独立的运行目录。本次完成的是训练质量与学习曲线；Jittor 的逐像素生成吞吐和 Figure 1 所需的注意力算子长度—时间/显存曲线需要各自的测速实验。
