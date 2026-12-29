# MNIST 50 轮训练记录

[MNIST 综合结果](../mnist-4090/README.md) · [50 轮曲线与统计脚本](../../analysis/mnist-50epoch-curves/README.md) · [复核与复跑](../../docs/reproduce.md)

本目录保存 [antisay12](https://github.com/antisay12) 在 [PR #5](https://github.com/sonderlz/linear-attention-jittor/pull/5) 提交的四次独立训练记录。每次从零训练 50 轮，使用与 [20 轮主实验](../jittor-4090-20epoch/) 不同的 RTX 4090 环境。两组的实验设置、逐轮表现、论文对照和生成速度已整理到 [MNIST 综合结果](../mnist-4090/README.md)。

## 逐轮指标与日志

| 模型、种子 | 逐轮指标 | 运行日志 |
| --- | --- | --- |
| Softmax 1229 | [metrics.json](mnist_full_s1229/metrics.json) | [mnist-full-s1229.log](mnist_full_s1229/mnist-full-s1229.log) |
| Softmax 3407 | [metrics.json](mnist_full_s3407/metrics.json) | [mnist-full-s3407.log](mnist_full_s3407/mnist-full-s3407.log) |
| Causal Linear 1229 | [metrics.json](mnist_linear_s1229/metrics.json) | [mnist-linear-s1229.log](mnist_linear_s1229/mnist-linear-s1229.log) |
| Causal Linear 3407 | [metrics.json](mnist_linear_s3407/metrics.json) | [mnist-linear-s3407.log](mnist_linear_s3407/mnist-linear-s3407.log) |

## 运行与归档

实验使用单张 RTX 4090 24 GB、Jittor 1.3.11.0、Python 3.12.3、g++ 12.4.0 和 FP32，运行记录的 CPU 为 AMD EPYC 7402。Jittor 使用自带的 CUDA 12.2、cuDNN 8 环境，与系统 PyTorch 分开运行。

四次运行均完成 300,000 步更新。每份日志包含 50 条逐轮 JSON 记录，与对应 `metrics.json` 的 `history` 逐值一致。训练和测试 bpd 均为有限值。[统计摘要](../../analysis/mnist-50epoch-curves/summary.json)保留原始输入文件的 SHA-256。

四份末轮 `last.npz` 单独归档。归档时已检查每份文件的 134 个模型参数及缓冲区数组、优化器的一阶和二阶矩、更新步数、学习率与训练历史。重新加载后的测试结果见[自训权重复评](../mnist-4090/evaluation.json)。
