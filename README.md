# NEPAdapters

NEPAdapters 为 NEP 模型提供统一的推理运行时：同一个模型可以通过 Python、C/C++ 或 LAMMPS 调用，并显式选择 CPU 或 CUDA 后端。

如果选中的后端不可用，或该后端不支持当前模型，接口会明确报错，不会静默改用其他后端。普通 NEP、qNEP、spin NEP、dipole、polarizability 和 DFT-D3 使用各自明确的接口，避免输出含义或形状随模型类型悄悄变化。

## 项目来源与致谢

NEPAdapters 最初从 [NepTrainKit](https://github.com/aboys-cb/NepTrainKit) 内置的 NEP 运行时中拆分而来。拆分的目的不是重新包装 NEP，也不是替代 GPUMD，而是让计算后端能够脱离桌面应用独立维护、测试和发布，使 NepTrainKit 可以按需更新运行时，也让同一套能力能够被 Python、C/C++ 和 LAMMPS 复用。

各部分的来源和关系如下：

- **CPU 后端**以 Zheyong Fan、Junjie Wang、Eric Lindgren 等作者维护的 [NEP_CPU](https://github.com/brucefan1983/NEP_CPU) 独立 C++ 实现为基础，在保留原版权和 GPL 许可证声明的前提下，继续进行接口适配、正确性修复、OpenMP 并行和性能优化。
- **CUDA 后端**的普通 NEP 数据流由 NEPAdapters 实现；新的 spin 密度布局、系数表和 CUDA 核改编自 GPUMD-MagTheoryLab `c516@cd6ed6b9`，保留 LGPL 来源声明。CPU 的 spin 计算使用独立 FP64 实现，双方以独立 oracle 和导数检查约束正确性。
- **适配层与前端**源自 NepTrainKit 的实际使用需求，负责稳定 API、跨平台打包、运行时能力检查，以及 Python、C/C++ 和 LAMMPS 集成。

NEP 方法及其科学贡献来自 Zheyong Fan 等作者的原创工作，并在 GPUMD 中持续发展。NEPAdapters 的工作重点是工程实现与集成；它不是新的势函数方法，也不是 NEP_CPU 或 GPUMD 的官方发行组成部分。

感谢 NEP 与 GPUMD 作者和社区长期公开算法、代码、文档与验证工作。没有这些基础，NEPAdapters 和 NepTrainKit 都无从建立。GPUMD 的正式文档见 [gpumd.org](https://gpumd.org/)。

## 先选你要的入口

| 使用场景 | 从这里开始 |
|---|---|
| Python / NumPy / ASE | [Python 接口指南](docs/python.md) |
| CMake 构建、测试和安装 | [构建与安装](docs/build.md) |
| LAMMPS CPU 或 CUDA | [LAMMPS 前端指南](frontends/lammps/README.md) |
| C/C++ API | [公共头文件](include/nep_adapters/api.h) 与 [架构说明](docs/design.md) |
| 测试和正确性验证 | [测试说明](tests/README.md) |

## Python 快速开始

仅使用 NumPy 接口：

```sh
python -m pip install nep-adapters
```

同时使用 ASE：

```sh
python -m pip install 'nep-adapters[ase]'
```

使用 ASE 做一次普通 NEP 计算：

```python
from ase import Atoms
from nep_adapters.ase import NepAseCalculator

atoms = Atoms(
    "Fe2",
    positions=[[0.0, 0.0, 0.0], [1.43, 1.43, 1.43]],
    cell=[2.86, 2.86, 2.86],
    pbc=True,
)
atoms.calc = NepAseCalculator("nep.txt", backend="cpu")

print(atoms.get_potential_energy())
print(atoms.get_forces())
```

批量预测多结构 XYZ，并把结果作为 ASE 单点计算器挂回每个结构：

```python
from ase.io import read, write
from nep_adapters import NEPCalculator
from nep_adapters.ase import attach_single_point

structures = read("input.xyz", index=":")

calculator = NEPCalculator("nep.txt", backend="cpu")
attach_single_point(structures, calculator)
calculator.close()

write("predicted.xyz", structures, format="extxyz")
```

这里的 batch 是指一次把完整的 `structures` 列表传给计算后端。
`calculator.predict_structures([atoms])` 仍然只计算一帧，不会获得跨结构的 batch
收益；`attach_single_point(structures, calculator)` 会对完整列表执行一次
`predict_structures(structures)`，再为每个结构挂载 `SinglePointCalculator`。
写出的 extxyz 包含 `energy`、`forces` 和 ASE 约定的 `stress`；调用
`calculator.close()` 后这些结果仍可读取，不会再次调用 NEP 模型。
相比逐个结构挂载 `NepAseCalculator` 并分别触发计算，这种方式可以减少大量
结构的逐帧调用开销；小 batch 不保证更快，实际收益取决于结构数、每帧原子数
和后端。当前 batch 接口要求所有结构均为全周期。

### CPU batch 什么时候更快

如果已经拿到一个结构列表，不要在 Python 中逐帧调用：

```python
# 逐帧循环：每一帧都会重新进入 Python/native 边界
for atoms in structures:
    prediction = calculator.predict_structures([atoms])

# batch：一次提交完整列表
prediction = calculator.predict_structures(structures)
```

下面是 32 原子 BCC Fe、NEP89 模型的 CPU 实测结果。每个点取五组成对 A/B
的中位数；测试机器为 Intel Xeon Gold 6530，线程均绑定到同一个 CPU socket。
表中的倍数表示 batch 相对 Python 逐帧循环的加速比：

| CPU 核数 | 512 帧 | 2048 帧 |
|---:|---:|---:|
| 8 | 1.97× | 1.92× |
| 16 | 2.70× | 2.60× |
| 32 | 3.84× | 3.97× |

32 核预测 2048 帧时，逐帧循环约为 `4109 frame/s`，batch 约为
`16267 frame/s`。8–128 帧的小 batch 主要减少 Python 调用和数据组装开销，
本算例中通常只有 `1.02–1.14×`；结构数达到跨结构并行阈值后，收益才会明显。
这些数值用于说明趋势，不是所有模型和机器的固定加速比。测试中 energy 完全
一致，force 和 virial 的最大绝对差为 `9.44e-16`。

预编译 wheel 支持 CPython 3.10–3.14：

| 平台 | wheel 包含的后端 | 运行要求 |
|---|---|---|
| Linux x86_64 | CPU + CUDA | CPU 可直接使用；CUDA 需要 NVIDIA 驱动和受支持的 GPU |
| Windows x86_64 | CPU + CUDA | CPU 可直接使用；CUDA 需要 NVIDIA 驱动和受支持的 GPU |
| macOS x86_64 / arm64 | CPU | 不提供 CUDA 后端 |

Linux 和 Windows 的预编译 wheel 已包含 CUDA 运行时，不要求另外安装 CUDA Toolkit。普通 `import nep_adapters` 或选择 `backend="cpu"` 不会初始化 CUDA；只有显式选择 `backend="cuda"` 或检查 CUDA 状态时才会加载 GPU 扩展。CUDA 加载或计算失败时不会改用 CPU。

CUDA wheel 内置 `sm_60` 和 `sm_89` SASS，并保留 `compute_60` PTX。没有对应 SASS 的较新架构会在驱动支持时通过 PTX 即时编译运行，因此兼容范围更广，但可能增加首次加载时间或产生一定性能损失。

可以运行下面的命令检查扩展、驱动、设备，并实际完成一次 CUDA 内存分配、核函数启动、同步和结果回传：

```sh
python -c "from nep_adapters import backend_status; s=backend_status('cuda'); print(s); assert s.installed and s.available, s"
```

需要修改源码或只为本机 GPU 编译时，从仓库安装：

```sh
git clone https://github.com/MagTheoryLab/NEPAdapters.git
cd NEPAdapters
python -m pip install '.[ase]'
```

源码安装会依次查找 `CUDACXX`、`CUDAToolkit_ROOT`、`CUDA_PATH`、
`CUDA_HOME` 和 `PATH` 中的 NVCC。检测到 CUDA Toolkit 时自动构建
CPU+CUDA，否则只构建 CPU。不指定 `CMAKE_CUDA_ARCHITECTURES` 时使用
`native`，只为构建机器上的 GPU 编译。`NEP_CUDA=1` 和 `NEP_CUDA=0`
可分别强制启用或禁用 CUDA。

更多 NumPy batch、qNEP、spin、descriptor 和错误处理示例见 [Python 接口指南](docs/python.md)。

## CMake 快速开始

只构建 CPU core 和测试：

```sh
cmake -S . -B .build/release \
  -DCMAKE_BUILD_TYPE=Release \
  -DNEP_ADAPTERS_BUILD_TESTS=ON
cmake --build .build/release -j2
ctest --test-dir .build/release --output-on-failure
```

Python 源码安装会自动查找 NVCC；独立 CMake 和 LAMMPS 构建仍按目标显式
打开 CUDA，避免有 Toolkit 的机器意外改变 CPU-only 构建。完整组合、安装命令
和选项默认值见 [构建与安装](docs/build.md)。

### Intel oneAPI CPU 构建

使用 IntelLLVM `icpx` 并开启
`NEP_ADAPTERS_CPU_ENABLE_NATIVE_ARCH=ON`（即允许 `-march=native`）时，
建议在 Release 编译参数中加入 `-fno-vectorize`：

```sh
cmake -S . -B .build/intel-cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -fno-vectorize" \
  -DNEP_ADAPTERS_CPU_ENABLE_NATIVE_ARCH=ON \
  -DNEP_ADAPTERS_BUILD_TESTS=ON
cmake --build .build/intel-cpu -j2
ctest --test-dir .build/intel-cpu --output-on-failure
```

在 Intel Xeon CPU Max 9470C 与 IntelLLVM 2024.2.1 的组合上，`-march=native`
会触发 loop vectorizer 对 CPU 内部 cell list 索引更新的错误优化，进而破坏
batch、descriptor、dipole 和 polarizability 结果。源码已对已知的
loop-carried dependency 单独禁止向量化；保留全局 `-fno-vectorize` 是该环境下
经过正确性与性能测试的推荐配置。官方预编译 wheel 使用可移植构建配置，不使用
`icpx`，也不启用 CPU native architecture，因此无需追加该参数。

## LAMMPS 安装方式

LAMMPS 有两种支持的安装方式：

- **运行时插件（推荐）**：单独构建共享库，通过 `LAMMPS_PLUGIN_PATH` 加载，不需要重新编译 LAMMPS；
- **源码树内置**：运行 `tools/install_lammps_source.py`，把受管的 pair style 源文件复制到 `lammps/src/`，再通过随附的 CMake 配置把 core 和 engine 静态编入 `lmp`。运行时不需要设置插件环境变量。

不要手工只复制 `.cpp` 和 `.h` 文件；安装脚本还会写入连接依赖所需的 CMake 配置、记录文件哈希，并提供安全卸载。两种方式的完整命令见 [LAMMPS 前端指南](frontends/lammps/README.md)。

## 当前支持范围

模型读取兼容普通 `nep4`、`nep5`、charge、响应模型的原格式，以及
`nep ...` / `format_version 1` 块格式。块格式支持 `model nep`、`qnep1`、
`qnep2`、`nep_dipole`、`nep_polarizability`。

Spin 已切换到 GPUMD-MagTheoryLab `c516@cd6ed6b9` 的密度描述符，统一使用
`model nep_spin` / `spin_version 1`，由 `spin_soc 0/1` 选择非 SOC/SOC。
旧 Spin1/2/3 实现和模型读取已删除，包括旧块格式 `nep_spin3`；旧模型需要重新训练并按新格式导出，
不能只改版本号沿用权重。带 `spin_radial independent` 的 version 1 模型按有序元素对读取独立的
`c_spin[中心, 邻居, 通道, 基函数]`，其后依次为路径权重和中心混合参数。
未标记的 version 1 模型按原布局读取，将结构角向系数和径向混合矩阵相乘。迁移范围和验证见
[描述符迁移说明](docs/spin_density_migration.md)。

`spin_type Fe` 选择具有自旋自由度的元素；Fe 以外元素的有效自旋与返回磁力为零。
**所有几何原子仍是能量中心**，也仍作为几何邻居；非磁 Bi/O 中心的 spin 密度描述符可以非零，
并贡献能量与原子力。输入的原始自旋不被改写，省略 `spin_type` 时默认所有元素可磁。
旧 `spin_dof_type` / `spin_env_type` 字段不再接受。
`energy_reference` 按元素以双精度加回能量一次，不改变力、virial、磁力或描述符。

NEP-Spin 势文件可包含一行 `spin_wall`。按文件首行的元素顺序，每个元素写四个数值，
依次为 `low_threshold low_stiffness high_threshold high_stiffness`。下面一行为 `nep 3 Fe Bi O`
模型中的 Fe 启用两侧 wall，适用于 `spin_type Fe`。

```text
spin_wall 2 1.5 4 3  0 0 0 0  0 0 0 0
```

阈值单位为 μB，下壁和上壁的刚度单位分别为 eV/μB 和 eV/μB³。省略整行时两侧均关闭，
刚度为零时关闭对应一侧。所有数值须有限且非负。启用侧要求阈值大于零，双侧启用时下阈值须小于上阈值。
只有 `spin_type` 选中的元素可启用。势文件只接受训练导出的数值。

wall 增加每原子能量和纵向磁力。零磁矩处仍有下壁能量，磁力为零。原子力、virial 和自旋转矩均无直接 wall 项。
这些规则共用于 CPU/CUDA、Python/ASE 和 LAMMPS；自旋积分和热浴选择由 MD 程序负责。

未知版本、重复字段、未知字段/块和参数计数不匹配会报错。支持的模型尺寸和后端能力仍受下表限制；
这不新增温度模型、vdW 模型或 CUDA 响应模型的计算能力，也不恢复 NEP3 支持。

| 前端 / 后端 | 普通 NEP | qNEP | spin NEP | 其他响应模型 |
|---|---|---|---|---|
| Python / CPU | 支持 | charge/BEC 支持 | 支持 | dipole、polarizability、DFT-D3 支持；DFT-D3 仅普通非 spin、非 charge 模型 |
| Python / CUDA | 支持 NEP4/NEP5 | 支持 direct；预编译 wheel 不包含 PPPM | 支持 | 不支持 dipole、polarizability、DFT-D3 |
| LAMMPS / CPU 插件 | 支持，已完成普通模型 MPI 冒烟测试 | 尚未列入已验证支持范围 | 已验证单节点 1/2/4/8 个 MPI 进程的静态推理，覆盖能量、力、磁力、virial 和 spin 读回 | 不适用 |
| LAMMPS / CUDA Kokkos 插件 | 支持 | **不支持，运行时会明确报错** | 已验证单节点 1/2/4/8 个 MPI 进程 | 不适用 |

补充边界：

- 所有 Python batch 接口目前只接受全周期 `pbc=(1, 1, 1)`。
- LAMMPS spin 不使用单独的 `nep/spin/*` 名称；仍使用 `nep/cpu` 或 `nep/gpu/kk`，并配合 `atom_style spin` 或 `spin/kk`。
- 构建 LAMMPS CPU 或 CUDA plugin 且检测到 MPI launcher 时，CTest 除单 rank 外，还会根据 `MPIEXEC_MAX_NUMPROCS` 自动注册最多 2/4/8 ranks 的 spin 回归；在 Slurm 上应先申请足够的计算资源，再运行 `ctest -L mpi --output-on-failure`。
- qNEP 的 CUDA batch API 可用，但 LAMMPS Kokkos 需要独立的 ghost/charge 数据流，因此当前会明确拒绝该组合，不会静默降级。
- virial 在不同公共入口有不同顺序；调用前请查 [Python 接口指南](docs/python.md) 或 [公共 API 契约](include/nep_adapters/api.h)。

## 项目结构

- `include/nep_adapters/`：公共 C/C++ API 和数据约定；
- `src/`：core 注册、调度和错误处理；
- `engines/cpu/`、`engines/cuda/`：计算后端；
- `frontends/python/`、`frontends/lammps/`：用户前端；
- `tests/`：契约、fixture、oracle 和集成测试；
- `benchmarks/`：性能与扩展性入口。

LAMMPS 和 Python 都是前端，不是计算后端；算法实现只保留在 engine 层。

## 科研引用

NEPAdapters 目前没有独立的软件论文。论文方法部分可以记录所用的 NEPAdapters 版本和仓库地址，但这不能替代对 NEP 原始工作的引用。如果 NEPAdapters 用于科研工作，请至少引用 NEP 的基础论文：

- Z. Fan, Z. Zeng, C. Zhang, Y. Wang, K. Song, H. Dong, Y. Chen, and T. Ala-Nissila, “Neuroevolution machine learning potentials: Combining high accuracy and low cost in atomistic simulations and application to heat transport,” *Physical Review B* **104**, 104309 (2021). [DOI: 10.1103/PhysRevB.104.104309](https://doi.org/10.1103/PhysRevB.104.104309)

如果 NepTrainKit 参与了数据准备、主动学习、训练管理或可视化，也请引用：

- C. Chen, Y. Li, R. Zhao, Z. Liu, Z. Fan, G. Tang, and Z. Wang, “NepTrain and NepTrainKit: Automated active learning and visualization toolkit for neuroevolution potentials,” *Computer Physics Communications* **317**, 109859 (2025). [DOI: 10.1016/j.cpc.2025.109859](https://doi.org/10.1016/j.cpc.2025.109859)

涉及 GPUMD 的 NEP 训练、实现或分子动力学工作时，建议同时引用 GPUMD 软件论文：

- Z. Fan *et al.*, “GPUMD: A package for constructing accurate machine-learned potentials and performing highly efficient atomistic simulations,” *The Journal of Chemical Physics* **157**, 114801 (2022). [DOI: 10.1063/5.0106617](https://doi.org/10.1063/5.0106617)

## 许可证

NEPAdapters 以 [GNU GPL v3 或更高版本](engines/cpu/native/LICENSE.NEP_CPU) 发布。
