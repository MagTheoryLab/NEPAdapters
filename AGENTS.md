# NEPAdapters 协作约定

## 分支与工作区

- 新开发默认用本地 `dev`，`main` 用于发布。已有任务沿用原分支和工作区。
- 开发前检查 `git status -sb`，执行 `git fetch origin`。在 `dev` 上仅落后时用 `git merge --ff-only origin/dev`；分叉或改动冲突时先说明，不重置或覆盖。
- 保留无关的未提交改动，不因此另建分支或 worktree。确需隔离时，从已同步的本地 `dev` 创建。
- 发布后检查 `main` 的提交是否已纳入 `dev`，能快进则快进；未经明确授权不提交、不推送。

## 构建

- 本机 Python 使用 `conda activate mysci`。启用 Python 前端时给 CMake 传 `-DPython3_EXECUTABLE="$(command -v python)"`。
- 本地 CMake 构建放在 `.build/<name>/`。
- `4090` 曾有时钟偏差，保留时间戳同步后须确认改动已重编译，必要时干净重建。

## Virial 顺序

公开接口以 `include/nep_adapters/api.h` 为准，后端回写时转换到对应顺序：

- `find_force_batch` raw9：`xx, xy, xz, yx, yy, yz, zx, zy, zz`。
- `find_force_lammps_neighbors` 总量 6：`xx, yy, zz, xy, xz, yz`；逐原子 9：`xx, yy, zz, xy, xz, yz, yx, zx, zy`。
