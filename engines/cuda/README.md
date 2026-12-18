# CUDA 引擎

本目录包含 CUDA engine。CUDA 依赖只能存在于该 engine 和显式启用 CUDA 的包中；core 与 CPU-only Python wheel 必须能在没有 CUDA 时构建。

## 支持范围

CUDA 模型协议支持：

- 普通与 spin NEP4；
- 普通 NEP5；
- 已实现的 NEP4 charge 模式；
- qNEP calculation 和结构 descriptor 输出。

普通结构描述符接受 `n_max_radial=0..12`、
`n_max_angular=0..8`、`basis_size_radial=0..16`、
`basis_size_angular=0..12`、`num_types=1..118`。普通 NEP4 支持一层或
两层隐藏层；NEP5/qNEP 与 Spin Lite 保持各自现有 ANN 布局。结构
`l_max_3body=0..8` 均可推理；其中 GPUMD 当前训练接口使用 `2..8`，
`0/1` 仅为旧模型和 radial-only 模型保留。结构 angular descriptor
总数不得超过 90。

`l_max` 同时兼容旧的 `420/421` 编码、当前 0/1 flags，以及 GPUMD
现阶段仍会输出的 `q222=2` 加 `q112/q123/q233/q134` 混合格式。
支持按元素类型变化的 radial/angular cutoff、typewise ZBL cutoff 和
flexible ZBL；候选邻居 cutoff 与结构描述符 cutoff 独立保存。

CUDA 不接受 NEP3，返回 `NEPA_STATUS_UNSUPPORTED`，调用方不会被重定向到 CPU。

qNEP 默认使用 direct reciprocal-space。实验性单节点 PPPM 只有在 `NEP_ADAPTERS_CUDA_ENABLE_QNEP_PPPM=ON` 时才参与编译，也只有该构建链接 cuFFT。默认构建收到 `NEP_ADAPTERS_QNEP_KSPACE=pppm` 时会直接报错。

这一边界保证默认包不依赖 cuFFT，也避免在 PPPM 尚不适合多节点生产时静默切换算法。

## 代码边界

- `cuda_engine.cpp`：engine 接口和调用方特定 staging；
- `force_pipeline.*`：模型驱动的完整 force dataflow。调用方提供邻居来源和输出请求，后端决定计算顺序、ZBL 融合和 virial 写入方式。
- `device_operations.hpp`：device staging、邻居构建、descriptor、ANN、force 和输出的唯一私有接口。各 `.cu` 文件是独立 CUDA 编译单元，不是公共模块；
- `spin_density.cu`：密度描述符与反向力计算的调度；`spin_density_kernels.cuh` 和 `spin_density_md_layouts.cuh` 改编自 c516 的 generic/编译布局，常用 C3L2S2 使用四线程协作；
- `model_protocol.*`：模型协议解析与参数数量；
- `device_model.hpp`：device model 接口；`model_parameters.cpp` 和 `device_model.cu` 分别实现 host packing 与 device upload；
- `device_workspace.hpp`：workspace plan、allocation 与 view；`workspace_plan.cpp` 和 `device_workspace.cu` 实现规划和分配。

kernel 应依赖这些内部契约，不得重复解析模型文本或复制 buffer 尺寸计算。

普通 NEP4/NEP5 的 `nep.txt` 协议以 `torchnep/src/force/nep.cu` 为参考。descriptor dimension 根据 `n_max` 与 `l_max ... has_q_*` body-channel flag 计算，不能从 `ANN` 行反推。

参数布局为后续缓存局部性保留明确边界：

- `ann_type_major`：每个元素类型的 W0/B0/W1 连续存放；
- descriptor coefficient：radial 与 angular 区域分别连续；
- `q_scaler`：独立线性数组。

`device_model.cu` 参与每个 `NEP_ADAPTERS_ENABLE_CUDA=ON` 构建，负责上传参数并提供稳定 device pointer。`device_workspace.cu` 持有每次调用的 device memory，通过普通 `DeviceWorkspaceView` 暴露 buffer，kernel 不接触 allocation ownership。

## 调用模式

CUDA engine 有 2 种输入模式：

1. `find_force_batch` 接受坐标、盒子和结构 metadata，由 internal-neighbor workspace 构建邻居表；
2. 外部完整邻居表由 `find_force_lammps_neighbors` 或 `find_force_lammps_device_neighbors_ex` 提供。两者采用相同的中心和 ghost 归属，见[外部邻居约定](../../docs/design.md#lammps-kokkos-边界)。

batch box 使用 NEP/GPUMD 3×3 顺序：`ax,bx,cx, ay,by,cy, az,bz,cz`。Triclinic 路径直接使用该矩阵完成 fractional-to-Cartesian 转换。

### Host 数据准备

`host_staging.*` 负责：

- 将 batch AoS position 转为 SoA position 和 per-structure metadata；
- 将 LAMMPS 的类型映射到模型类型，按截断筛选邻居行，再由 `DeviceWorkspace::upload_lammps` 上传中心索引、SoA 数据和 slot-major 邻居数组。

### Device 数据准备

`device_staging.cu` 负责：

- direct batch：复制 raw host array，在 GPU 上执行 AoS-to-SoA 和 `atom_to_structure`；
- LAMMPS device 输入可按邻居代次缓存 row-major 候选行。缓存命中、重建和关闭缓存都用同一个 kernel 按当前距离筛选并转成 slot-major。

## 邻居表

`internal_neighbor_builder.cu` 使用面向大体系的 cell-list，不是 all-pairs 原型：

1. 统计每个 cell 的原子数；
2. prefix scan 构造 CSR cell offset；
3. scatter 原子到 cell-contiguous 存储；
4. 每个中心原子遍历相邻 cell，填充 radial 和 angular 邻居表。

两种调用模式都使用 `center + atom_capacity * slot` 的 slot-major 布局，使同一 slot 的 center thread 连续。

internal-neighbor builder 支持正交和 triclinic 全周期盒子。它在 fractional coordinate 中分 bin，保持生产路径为 cell-list；pair geometry 留给 descriptor core，避免邻居阶段生成下一阶段会覆盖的数据。

正确性测试使用独立 brute-force PBC oracle，包含倾斜 triclinic 盒子。all-pairs 只能作为小测试 oracle，不能进入生产 descriptor/force dataflow。

## Descriptor、ANN 与力

LAMMPS 使用外部全邻居表时，CUDA 后端会根据势文件、当前邻居行长度和输出请求自动选择计算方式。无需调整输入参数。临时设置 `NEP_ADAPTERS_PROFILE_PAIR=5` 可以查看前五次调用的分段计时。融合时看 `center_force_ms`，分阶段时看 `descriptor_ann_ms`、`radial_force_ms` 和 `angular_force_ms`。计时会引入同步，正式测速时请关闭。

| 计算方式 | 适用条件 |
|---|---|
| 按中心融合 | 普通单隐层 NEP4/5，无 ZBL、自旋和电荷，三体 L 为 1–4，径向 `n_max` 为 0–8，角向 `n_max` 为 6–8。外部中心列表非空，径向、角向邻居行长度上界分别为 128、64。支持总量和逐原子应力。 |
| 分阶段计算 | 其他受支持的模型、超出行长上限的步骤，以及多盒批处理。单盒、L ≤ 4 且中心数至少 16 时，描述符用四线程协作。高阶角向计算会根据线程块数量与 GPU 的 SM 数量选择并行方式。 |

`structure_dispatch.hpp` 集中处理模型能力、邻居行长和径向数组容量。三组容量包含零阶，按实际需求选择能容纳模型的最小一组。模型的系数偏移和循环边界始终使用势文件中的真实参数。径向和角向参数可以不同。

`force_request.hpp` 定义邻居来源和输出约定。`force_pipeline.cpp` 负责调用顺序。总 virial 按中心归约，逐原子 virial 按邻居累加，输出边界负责转换到公开顺序。

融合路径在 `center_force.cu` 中用一个线程块处理一个中心，复用邻居导数。多元素模型的中心列表覆盖所有本地原子时，复用已有的元素分组顺序。部分中心列表始终按 `ilist` 取索引。网络反向计算时，描述符维数不超过线程块大小的一半就由两组线程分别累加偶数和奇数编号的神经元，再合并导数。更宽的描述符由每个线程负责一列，一次算完。

`find_force_batch` 即使只有一帧也走多盒入口。修改调度时，用 `test_cuda_structure_dispatch.cpp` 核对边界，再用 `test_cuda_cpu_triclinic_parity.cpp` 对照同一构型的 CPU、批处理和外部邻居结果。

`angular_descriptor.cu` 提供普通、spin 和 charge 共用的结构 descriptor core：

- 直接读取 position 和 slot-major neighbor list；
- 在 per-block scratch 中计算 radial basis sum；
- 不使用 global radial/angular basis cache，直接累加 angular tile；
- descriptor 布局为 `atom + atom_capacity * descriptor_index`；
- force backprop 只保留 minimum-image pair vector、distance 和 `sum_fxyz`。

支持的 angular channel 包括普通 3-body `L=1..8`，以及 `q222`、`q1111`、`q112`、`q123`、`q233` 和 `q134`。

`ann_energy.cu` 处理打包后的 NEP4/NEP5 ANN 布局，包括普通 NEP4
双隐藏层，写入每原子 `potential`，并把 descriptor derivative 放入
`fp`。

`radial_force.cu` 完成 radial force。公共 `find_force_batch` 对正交和 triclinic 单结构 NEP4 执行完整 device pipeline：staging、internal cell-list、descriptor、ANN、force 和 host copyback。

`zbl_force.cu` 实现 universal、typewise cutoff 和 flexible ZBL。
只有 universal ZBL 且 `zbl_outer <= cutoff_radial` 时才与 radial force
融合；其他形状使用候选邻居表中的独立 ZBL kernel，并通过有限差分门禁。

`angular_force.cu` 实现 angular force。公共门禁覆盖常规 `L=1..8` 和全部已支持 high-body channel，并使用有限差分检查 energy/force。direct batch 与其他路径复用同一 batched workspace。

`device_output.cu` 在 GPU 上完成 batch 与 LAMMPS reduction/layout conversion：

- force 从 SoA 打包为公共布局；
- virial 在输出边界转换为对应公共顺序；
- total 在 copyback 前完成 reduction。

## LAMMPS Kokkos

本地 LAMMPS Kokkos 坐标使用 `X_FLOAT*[3]` view，通过 `x(i,0..2)` 访问；邻居使用 `neighbors(i,j)`。具体 layout 由 Kokkos/LAMMPS build macro 控制。

Kokkos frontend 可直接传 device view，但 host-neighbor API 仍应 stage 到 engine 自有执行布局。LAMMPS view 不能成为 core ABI。

普通与 spin 共用 `force_pipeline`，具体阶段保持私有。charge device operation 隔离在 `qnep_charge.cu`，后续 charge integration 应组合现有结构和 short-range 阶段，不修改调用方接口。

## 测试边界

测试按调用形状拆分：

- 普通 batch；
- LAMMPS host-neighbor simulation；
- LAMMPS Kokkos-style device staging。

Kokkos simulation 在公共 device-input ABI 冻结前只作为 workspace/layout 契约。未验证的普通 NEP 形状必须返回 `NEPA_STATUS_UNSUPPORTED`，不能使用隐藏 fallback。

可以从维护中的 NEP_GPU 路径复用经过测量的 kernel 思路，但 staging、batch 和 neighbor 契约必须由 NEPAdapters 自己拥有，不能重新暴露旧 LAMMPS bridge 形状。
