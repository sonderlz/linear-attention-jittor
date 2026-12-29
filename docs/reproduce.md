# 复核与复跑

[项目首页](../README.md) · [MNIST 综合结果](../results/mnist-4090/README.md) · [性能分析与优化](../results/profiling/README.md)

以下 Bash 命令从仓库根目录执行。环境和作者权重的准备方法见 [Jittor CPU 检查](../results/jittor-cpu/README.md)、[Jittor GPU 实验](../results/jittor-4090/README.md)与 [PyTorch 基线](../baselines/pytorch/README.md)。本组自训的 `last.npz` 由训练命令生成，仓库只保存小型结果文件。作者发布的 `.pt` 使用[作者权重复评入口](../benchmarks/evaluate_mnist_weights.py)。

## 1　无需 GPU 的数据核对

下列命令只需 Python 标准库。它核对两组训练、复评与生成记录的关联，并检查长度扫描、算子和跨框架计时的汇总值。

~~~bash
python -m tests.check_results
~~~

用仓库内的四份 50 轮训练记录重绘曲线时，按[曲线分析说明](../analysis/mnist-50epoch-curves/README.md)安装 NumPy 和 Matplotlib。以下命令将结果写入独立目录。

~~~bash
python analysis/mnist-50epoch-curves/analyze_curves.py --out-dir runs/curves-50
~~~

## 2　MNIST 训练、复评与生成

使用 Python 3.12、Jittor 1.3.11.0、NumPy 和 Pillow。设置 `MNIST` 指向包含四个解压后 IDX 文件的目录。以下示例使用 [PyTorch 基线](../baselines/pytorch/README.md)的默认数据路径。

~~~bash
export MNIST="$PWD/baselines/pytorch/data/mnist"
python -m baselines.pytorch.verify_mnist verify --data-dir "$MNIST"
~~~

### 从零训练

每次选择一个训练组。默认运行 20 轮组的两种模型、两个种子。复现独立 50 轮组时，在对应环境中将 `epochs=20` 改为 `epochs=50`，从空目录启动。两组分别保存检查点。20 轮环境设置了两个 CPU 线程并关闭 MKL，50 轮环境未显式设置这两项变量。

~~~bash
epochs=20
root="runs/mnist-$epochs"
export NVIDIA_TF32_OVERRIDE=0
if [ "$epochs" = 20 ]; then
  export OMP_NUM_THREADS=2 use_mkl=0
else
  unset OMP_NUM_THREADS use_mkl
fi

for kind in full causal-linear; do
  for seed in 1229 3407; do
    python -m src.train --dataset mnist --data "$MNIST" --device cuda \
      --attention "$kind" --epochs "$epochs" --batch 10 --seed "$seed" \
      --run-dir "$root/$kind-$seed"
  done
done
~~~

正式自训使用原始实现。单独试用 CUDA 内核时，在 `causal-linear` 的 GPU 训练命令增加 `--kernel stream`、`--kernel tile128` 或 `--kernel tile512`，并为每次运行选择新目录。

### 在同一环境中复评与测速

将两组训练输出分别放在测速机的 `runs/mnist-20` 和 `runs/mnist-50` 下，保留各模型和种子的子目录。以下命令一次处理一组。切换到 50 轮权重时只需将 `epochs` 改为 50。复评覆盖两个种子，测速固定使用种子 1229。

~~~bash
epochs=20
root="runs/mnist-$epochs"
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=2 use_mkl=0

for kind in full causal-linear; do
  for seed in 1229 3407; do
    dir="$root/$kind-$seed"
    python -m benchmarks.mnist --checkpoint "$dir/last.npz" --method evaluate \
      --data "$MNIST" --batch 10 --out "$dir/evaluation.json"
  done
done

for b in 1 10 128 500; do
  python -m benchmarks.mnist --checkpoint "$root/full-1229/last.npz" \
    --method full-kv --batch "$b" --out "$root/full-kv-$b.json" \
    --samples "$root/full-kv-$b.png"
  python -m benchmarks.mnist --checkpoint "$root/causal-linear-1229/last.npz" \
    --method linear-rnn --batch "$b" --out "$root/linear-rnn-$b.json" \
    --samples "$root/linear-rnn-$b.png"
done

for b in 1 10; do
  python -m benchmarks.mnist --checkpoint "$root/full-1229/last.npz" \
    --method full-uncached --batch "$b" --out "$root/full-uncached-$b.json"
done
~~~

## 3　长度扫描与算子正确性

以下命令需要 CUDA。核对梯度时还需可在 CPU 上运行的 PyTorch。先选两个长度核对输出，再按实际可用显存指定完整扫描预算。完整扫描会尝试接近显存容量的形状。示例预算为 24,564 MiB，运行完整扫描前按设备调整。

~~~bash
python -m tests.check_kernels --out runs/gradient-checks.json
python -m benchmarks.attention_gpu --figure1 --length 512 1024 --out runs/short.json
python -m benchmarks.attention_gpu --figure1 --budget-mib 24564 --out runs/scan.json
python -m benchmarks.attention_gpu --method tile128 --length 3071 --batch 1 --out runs/tile128.json
~~~

扫描由独立子进程逐项测量。若仅 Softmax 分数矩阵的估算大小已经超过预算，则提前跳过。实际显存不足另记为 `oom`。单形状的独立算子基准保留每批耗时和峰值显存，Figure 1 使用每序列数值。

## 4　性能分解与同卡对照

同一设备上串行运行。训练步默认 MNIST batch 10、CIFAR-10 batch 1。每个配置独立启动三次，保留三份输出。设置 `CIFAR10` 指向 Python 版 CIFAR-10 数据目录。以下示例测量 MNIST 的训练步，以及 CIFAR-10 优化前后的逐算子耗时。测量 CIFAR-10 训练步时，将 `--dataset mnist --data "$MNIST"` 改为 `--dataset cifar10 --data "$CIFAR10"`，输出文件使用独立前缀。

~~~bash
for variant in full original stream tile128 tile512; do
  for rep in 1 2 3; do
    python -m benchmarks.profile_model --mode train --dataset mnist --data "$MNIST" \
      --variant "$variant" --out "runs/initial-$variant-$rep.json"
  done
done
for variant in original stream; do
  python -m benchmarks.profile_model --mode operators --dataset cifar10 --data "$CIFAR10" \
    --variant "$variant" --out "runs/cifar-$variant-operators.json"
done
~~~

框架间对照使用相同的 Jittor 自训检查点。两个环境均可访问同一份数据和权重。PyTorch 端需先按作者基线说明准备锁定版本的源码和 GPU 扩展。示例中的 `original` 在 PyTorch 端表示作者的因果线性注意力。

~~~bash
CKPT=runs/mnist-20/causal-linear-1229/last.npz

# Jittor 环境
python -m benchmarks.profile_model --mode train --dataset mnist --data "$MNIST" \
  --checkpoint "$CKPT" --backend jt --variant stream --out runs/jt-step-1.json
python -m benchmarks.profile_model --mode gen --dataset mnist --batch 128 \
  --checkpoint "$CKPT" --backend jt --variant stream --out runs/jt-gen-128.json

# PyTorch GPU 环境
python -m benchmarks.profile_model --mode train --dataset mnist --data "$MNIST" \
  --checkpoint "$CKPT" --backend torch --variant original --out runs/torch-step-1.json
python -m benchmarks.profile_model --mode gen --dataset mnist --batch 128 \
  --checkpoint "$CKPT" --backend torch --variant original --out runs/torch-gen-128.json
~~~

切换到 Softmax 时，同时改用 `full` 权重和 `--variant full`。对照分块实现时，在 Jittor 训练步命令中使用 `--variant tile128`。重测训练步时分别更换输出文件名。生成命令内部已预热一次并完整计时三次。
