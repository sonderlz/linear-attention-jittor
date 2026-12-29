# 用 Jittor 复现因果线性注意力

[MNIST 复现及生成](results/mnist-4090/README.md) · [50 轮收敛分析](analysis/mnist-50epoch-curves/README.md) · [性能分析与优化](results/profiling/README.md) · [复核与复跑](docs/reproduce.md) · [作者实现](https://github.com/idiap/fast-transformers)

本项目复现 [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://proceedings.mlr.press/v119/katharopoulos20a.html)。我们用 Jittor 实现因果线性注意力的训练和递推生成，在 MNIST 上与 Softmax 注意力比较，并分析序列长度、批量和算子实现对实际速度的影响。

## MNIST 复现

每预测一个像素，Softmax 需要访问过去的键和值，Linear 只更新一组固定大小的状态。这样能快多少？在 RTX 4090 上，用 20 轮权重逐张生成 MNIST 图像时，Linear 比使用 KV 缓存的 Softmax 略慢。批量增至 500 后，两者的吞吐分别达到 145.35 和 29.85 图/秒，Linear 的吞吐是后者的 4.87 倍。

| MNIST 测试 bpd ↓ | Softmax | Linear |
|---|---:|---:|
| 原论文，250 轮 | 0.621 | 0.644 |
| 作者权重，Jittor 复评 | 0.6142 | 0.6375 |
| 本组从零训练，20 轮 | 0.9031 | 0.9211 |
| 本组独立训练，50 轮 | 0.8486 | 0.8823 |

两组自训在不同的 RTX 4090 环境中独立进行，均取两个种子的末轮均值。20 轮是开题时确定的等轮数对照。50 轮组用于观察延长训练后的表现。两组末轮均为 Softmax 的测试 bpd 更低，两个模型的 bpd 仍高于论文报告值。

[MNIST 综合结果](results/mnist-4090/README.md)汇总 8 次训练的逐轮指标、两组权重的复评、生成样例和吞吐。原始数据见 [20 轮训练记录](results/jittor-4090-20epoch/)与 [50 轮训练记录](results/jittor-4090-50epoch/README.md)。

## 性能分析与优化

训练时，序列长度同样影响两种方法的表现。在长度 8,192 上，原始 Linear 注意力前后向只需 Softmax 约四分之一的时间。在较短的 MNIST 上，原始 Linear 的完整训练步反而更慢。针对外积和前缀和带来的开销，我们实现了流式和分块两种 CUDA 算子。流式实现将 MNIST 的每步用时从 96.17 ms 缩短至 36.02 ms，低于 Softmax 的 72.40 ms。

[性能实验](results/profiling/README.md)列出论文 Figure 1 的长度扫描、算子耗时与梯度核对、MNIST 与 CIFAR-10 训练步以及同卡同权重的框架对照。

## 移植验证

- [Jittor CPU 检查](results/jittor-cpu/README.md)覆盖注意力前向与梯度、因果掩码、递推状态、作者权重逐位置对照及短前缀训练与恢复。
- [Jittor GPU 检查](results/jittor-4090/README.md)包含作者权重的全测试集复评、首轮自训及正式尺寸训练步。四张图的逐像素对照中，Linear 有一个输出超过原容差，所有逐像素损失均在容差内。

## PyTorch 基线

[基线运行说明](baselines/pytorch/README.md)提供从安装、数据准备到训练、评估及测速的命令。只想看结果时，可直接打开[逐轮质量](results/mnist-a30/quality.json)、[逐次生成计时](results/mnist-a30/generation.json)和[长度扫描](results/mnist-a30/attention-scaling.json)。

| MNIST 指标 | Softmax | Causal Linear |
| --- | ---: | ---: |
| 原论文 Table 1，250 轮，bits/dim ↓ | 0.621 | 0.644 |
| 作者公开权重，本组复评，bits/dim ↓ | 0.6142 | 0.6376 |
| 本组训练 5 轮，双种子均值，bits/dim ↓ | 0.9562 | 0.9807 |
| 本组递推生成，batch 1，图/秒 ↑ | 0.644 | 0.565 |
| 本组递推生成，batch 500，图/秒 ↑ | 39.343 | 199.764 |

本组使用单张 A30 24 GB、PyTorch 2.7.1、FP32。质量评估覆盖一万张测试图，以首像素为条件，对其余 783 个预测像素归一。固定第 5 轮取种子 1229、3407 的均值。表中速度来自种子 1229 的第 5 轮权重，比较 Softmax KV cache 与 Linear RNN：每批从空状态开始，预热 3 次，每轮计时 10 次，两轮合并取中位数。batch 1 时 Softmax 略快，batch 500 时 Linear 的吞吐约为其 5.08 倍。

长度扫描中，序列长 8,192 时，Full 和 Linear 的前后向耗时分别为 99.365 和 11.506 毫秒/序列。Full 从 16,384 起超过本次显存预算，Linear 完成了 65,536。逐轮数据保留了全部结果，包括 Full 在种子 1229 第 4 轮的波动。

## 代码与复跑

- [复核与复跑命令](docs/reproduce.md)包含无需 GPU 的记录校验、MNIST 训练与生成、长度扫描及同卡测速。
- [src/](src/) 包含 Jittor 模型、注意力、CUDA 算子、图像数据接口、RAdam 和训练入口。
- [benchmarks/](benchmarks/) 包含 MNIST 复评与采样、注意力长度扫描、训练和生成计时。[tests/](tests/) 包含模型、算子和归档结果的检查。
- [baselines/pytorch/](baselines/pytorch/) 包含 PyTorch 对照程序，作者模型和算子从固定版本获取。[results/](results/) 保存实验记录，[analysis/](analysis/) 保存曲线及统计脚本。

本组代码使用 [MIT 许可证](LICENSE)。作者库沿用其[上游许可证](https://github.com/idiap/fast-transformers/blob/2ad36b97e64cb93862937bd21fcc9568d989561f/LICENSE)，作者 notebook、权重与数据分别由原发布方提供。
