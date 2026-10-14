# hyperRT：辐射输运方程（RTE）的空间-角度自适应 DG 求解器

基于 deal.II 9.5（安装在 `~/opt/dealii-9.5.2`）的一组求解器，覆盖 1D/2D/3D 空间 × 角度，以及任意维相空间的并行自适应库 hyperforest。

## 目录

| 路径 | 内容 |
|---|---|
| `plane_parallel.cc`、`plane_parallel_phase.cc` | 平行平板问题（1D 空间 × 1D 角度），后者带 Legendre 相函数的各向异性散射 |
| `axisymmetric.cc` | 轴对称问题 |
| `hyper_RTE_space_adaptive_square.cc` | 原来的 2D 空间自适应程序 |
| `hyper_RTE_space_angle_adaptive.cc` | 路线 A：角度四叉树，每个角度单元（slab）有自己的空间网格 |
| `hyper_RTE_space_angle_adaptive_B.cc` | 路线 B：每个空间单元有自己的角度树 |
| `rte_space_angle_common.h` | A、B 共用：球谐函数、一维 S_N 参考解、算例和精确解（searchlight、slab、equilibrium、linear、source） |
| `rte_parallel_tools.h` | sweep 预条件子等并行工具 |
| `hyperforest/` | 路线 C：任意维、p4est 式的 MPI 并行森林（header-only）加 deal.II 接口；例子 `examples/rte_phase_space.cc` 是 4D/5D 相空间 DG 求解器，包括光学边界、hp 等。详见 [hyperforest/README.md](hyperforest/README.md) |
| `original/` | 最初的四个程序，未修改 |
| `FlexRT/` | 本仓库原有的 FlexRT 程序（Hang Wang、Ershadul，2024），原样保留；需要带 `AngleExtrusion` 的 Hyper_deal 版 deal.II 9.6，在该目录单独构建 |
| `tools/` | 参考解、作图脚本 |
| `runs/` | 算例结果：图、收敛表、说明文档（体数据 vtk 和大的 csv 不入库，可用各目录里的命令重新生成） |
| `CHANGES.md` | 对原始代码的修改记录：bug 列表、验证、性能 |

## 构建

```bash
mkdir -p build-release && cd build-release
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release .. && ninja          # 路线 A、B 和平行平板程序
cd ../hyperforest && mkdir -p build-release && cd build-release
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release .. && ninja && ctest # hyperforest 和测试
```
