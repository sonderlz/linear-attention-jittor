# RTX 4090 上的 Jittor 复现

实验使用单张 RTX 4090 24 GB、Jittor 1.3.11.0、CUDA Toolkit 12.2、Python 3.12.11 和 FP32，关闭 TF32。作者权重与此前 A30 基线使用同一份文件。

## MNIST 质量

测试集共 10,000 张图。给定首像素后，每图预测 783 个像素，按 7,830,000 个目标计算 bits/dim，越低越好。表中从零训练的两组都使用种子 1229、batch 10、8 层模型和 RAdam，第一轮各更新 6,000 步。首轮用时包括程序启动、训练、测试和写入检查点。

| 模型 | 论文 Table 1（250 轮） | 作者权重 PyTorch | 同权重 Jittor | 自训 1 轮 PyTorch | 自训 1 轮 Jittor | Jittor 首轮分钟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Softmax | 0.621 | 0.614203 | 0.614203 | 1.2346 | 1.2343 | 7.38 |
| Causal Linear | 0.644 | 0.637561 | 0.637494 | 1.2901 | 1.3111 | 9.82 |

两份作者权重在两框架间的绝对差分别为 0.00000015 和 0.00006702 bpd。逐项对照使用测试集头 4 张图。在每种模型的 93,960 个输出中，Softmax 全部符合原容差，Linear 有 1 个超出容差，最大绝对差为 0.00149。两种模型的全部逐像素损失、逐图平均损失以及 17 个递推位置均符合各自原容差。独立算子的输出与 Q/K/V 梯度最大绝对差为 3.58 × 10⁻⁷。MNIST 和 CIFAR-10 的两种小模型均完成参数更新和检查点恢复。

[完整质量与权重标识](quality.json) · [数值对照与超差计数](validation.json) · [PyTorch 原始结果](../mnist-a30/quality.json) · [论文](https://proceedings.mlr.press/v119/katharopoulos20a.html)

## 正式尺寸训练单步

每个配置独占同一张卡，在独立进程中读取真实训练图像。前 8 步用于预热并进入 RAdam 方差修正阶段，随后取 20 步中位数。每步含输入上卡、前向、损失读回、反向、参数更新和设备同步。显存为 nvidia-smi 在进程运行期间采到的最大占用，包含缓存。采样间隔为查询耗时加 100 毫秒。

| 数据集 | 注意力 | 层数 | batch | 每图目标 | ms/步 | 采样显存 MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MNIST | full | 8 | 10 | 783 | 72.7 | 6,906 |
| MNIST | causal-linear | 8 | 10 | 783 | 95.7 | 8,428 |
| CIFAR10 | full | 16 | 1 | 3,071 | 163.8 | 16,810 |
| CIFAR10 | causal-linear | 16 | 1 | 3,071 | 94.0 | 7,628 |

这个计时覆盖整个模型的一次训练更新。论文 Figure 1 单独测量注意力算子，Table 1 的图/秒衡量自回归生成。两项指标需要各自的测速实验。[各步耗时与采样次数](training-steps.json)

从仓库根目录运行。权重复评需要作者模型的 CPU 扩展，准备方法见 [CPU 对照实验说明](../jittor-cpu/README.md)。以下例子假定 `MNIST`、`CIFAR10` 和 `WEIGHTS` 分别指向原始数据与两份作者权重所在目录。

```bash
export NVIDIA_TF32_OVERRIDE=0
python -m benchmarks.evaluate_mnist_weights --device cuda --batch 10 --mnist "$MNIST" --weights "$WEIGHTS" --out runs/author-test.json
python -m src.train --device cuda --dataset mnist --data "$MNIST" --attention full --batch 10 --epochs 1 --seed 1229 --run-dir runs/mnist-full-s1229
python -m benchmarks.training_steps --dataset cifar10 --data "$CIFAR10" --attention causal-linear --batch 1 --out runs/cifar-linear-steps.json
```

MNIST 的另一组训练将 `--attention` 调为 `causal-linear` 并使用独立的运行目录。复测训练单步时，MNIST 用 batch 10，CIFAR-10 用 batch 1，两种注意力各运行一次。
