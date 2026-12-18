# CUDA 性能测试

CUDA engine benchmark 使用标签 `bench;performance;engine;cuda`。与 CPU 对比时应尽量复用相同 case 名称和模型。

Profiler 分工：

- Nsight Systems：检查时间线、launch 开销和 CPU/GPU 重叠；
- Nsight Compute：检查 kernel occupancy、访存和指令组成。

不要把 profiler 输出提交到 Git。临时采样放在 `benchmarks/results/`。

`nep_adapters_bench_cuda_batch` 接受 `--model radial|angular|q134`，可用同一 batch driver 比较纯 radial、常规 `L=4` angular 和更重的 high-body force 路径。Profiler 采样建议加 `--batch-only`，避免单结构循环主导时间线。

输出中的 `batched_vs_single_loop` 比较一次 batch 调用与使用同一 CUDA engine 逐结构重复调用。相对 baseline 的优化比例应从固定 baseline commit 的保存结果计算，不能把当前单结构循环临时当成历史 baseline。

## 普通 NEP 参数矩阵

在同一节点、同一块 GPU 上，分别构建基线与候选的 LAMMPS 插件。每个目录只放对应版本的 `nepadaptersgpuplugin.so`。在仓库根目录执行

```bash
OMP_NUM_THREADS=1 python benchmarks/cuda/bench_structure_shapes.py "$(command -v lmp)" /path/to/base /path/to/candidate
```

脚本用固定种子的双元素 NEP4、80 个隐层神经元和静态晶格，比较 Kokkos full list、Newton off 下的整步耗时。每组先预热 20 步，再计时 100 步，交替顺序运行 5 轮。结果列出每步毫秒数的中位数、绝对中位差（MAD）和基线时间除以候选时间。模型名依次给出径向和角向的 `n_max`、径向和角向的 `basis_size`、三体 `l_max`。

先用 `nep_adapters_cuda_cpu_triclinic_parity_test` 核对数值。静态矩阵适合检查参数和原子数边界，不能衡量运动中邻居表的重建开销。评估缓存优化还需用实际 MD 输入对照。
