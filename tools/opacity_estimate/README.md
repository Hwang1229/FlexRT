# tools/opacity_estimate — Sn 多群不透明度**估算**表生成器

> **ESTIMATED / NOT VALIDATED。** 这里生成的是**估算值**，用来让表驱动的材料模型
> （kernel/include/rte/rte_material_table.h）能在 LPP-EUV 主脉冲算例里跑通，
> 并支撑"含/不含多重激发态"这个 A/B 实验。它**不是**物理预言，拿到合作方/ATOMIC/TOPS
> 的真实表后直接替换文件即可（见文末"替换真实表"）。
> 模型方程、锚点与证据分级见主仓库 docs/research/opacity-estimate.md。

## 文件

| 文件 | 作用 |
|---|---|
| sn_opacity_estimate.py | 生成器：单位推导 + 模型 + 写表 + --check-units |
| selfcheck.py | 自检：按 load() 的规则重新解析表，检查格式/单位/Kirchhoff/群平均/带内行为/A-B 比值/锚点 |

生成的文件（**不要提交进仓库**，远端放在 runs/opacity_estimate/）：

- sn_est_A_ground.txt — 变体 A：只含基态（单激发）组态 + 连续谱
- sn_est_B_multiexc.txt — 变体 B：基态 + 多重激发态 + 连续谱
- sn_est_*.physical.txt — 同一张表的**物理单位**版本，供人读
- sn_est_report.txt — 标定报告（锚点复现、单位常数、有效性窗口）

## 命令

    # 1. 只打印从 sn_lpp.cfg 推导出的代码单位常数，并与 sn_lpp.derived 比较（若存在）
    python3 tools/opacity_estimate/sn_opacity_estimate.py --check-units

    # 2. 生成两张表（A 与 B）+ 物理单位表 + 报告
    python3 tools/opacity_estimate/sn_opacity_estimate.py --out runs/opacity_estimate

    # 3. 自检
    python3 tools/opacity_estimate/selfcheck.py --dir runs/opacity_estimate

常用开关：--variant A|B|both、--band-groups N（带内群数，默认 4；可设 2 复现
RALEF 的粗粒度）、--zbar-form tf|anchor、--scattering thomson|zero、
--fb-scale、--no-continuum、--nrho/--nT/--rho-lo/--rho-hi/--T-lo/--T-hi、
--emin/--emax/--n-below/--n-above、--units-cfg、--derived。

## 单位契约（重要）

表的 ρ、T 轴是**代码单位**，kappa_a/sigma_s 是 1/L0，j 是 u0/t0 每球面度，
dj_dT 是 (u0/t0)/T0。四个基本单位全部从 coupling/units/sn_lpp.cfg 读出，
其余常数**在代码里推导**（Units 类），没有手写推导常数。

**表文件格式里没有 stefan / group_kb**：C++ 侧 set_spectral_shape() 用的是驱动
程序的 stefan=、group_kb= 参数。所以要让表与求解器的普朗克函数自洽，**必须**在
命令行传（数值由 --check-units 打印）：

    stefan=1.0283008170535411e-09 group_kb=0.99999999999999989 c_light=2997.9245799999999

> sn_lpp.cfg 的注释把 stefan_code 写成 a_SB (K/eV)^4 / (u0/T0^4)；那个量是
> **辐射能量密度常数** a_code = 1.372e-12。求解器的 B = stefan T^4/pi 是**强度**，
> 需要 stefan_code = a_code * c_code / 4 = 1.0283e-09。这是本次发现的一处单位注释
> 歧义，已在 --check-units 输出里标出。

### stefan 的两种约定（差 c_code = 2997.9 倍，必须由单位层统一）

| 约定 | I_code | stefan | 本表默认 |
|---|---|---|---|
| `intensity` | I_phys/(u0·v0) | 1.0283008171e-09 | **是** |
| `c1` | I_phys/(u0·c) | 3.4300423163e-13 | 否 |

`intensity` 约定下 4πκB 与 κ∫I dΩ 的单位是 u0/t0，正是 `MaterialField::net()` 与
体积源需要的；`c1` 约定下 ∫I dΩ 本身就是能量密度。两者**恰好差 c_code**。

远端 `coupling/units/sn_lpp.derived` 里的 `stefan_code = 3.430042e-13` 用的是
**c = 1** 约定；`--check-units` 会逐项比较并自动诊断出这一点。

**生成时的约定必须与命令行 stefan= 一致**（约定直接决定表内 j / dj_dT）：

    # intensity 约定（默认）-> 求解器用 stefan=1.0283008170535411e-09
    python3 tools/opacity_estimate/sn_opacity_estimate.py --out runs/opacity_estimate
    python3 tools/opacity_estimate/selfcheck.py --dir runs/opacity_estimate

    # c = 1 约定（与 sn_lpp.derived 一致）-> 求解器用 stefan=3.4300423163e-13
    python3 tools/opacity_estimate/sn_opacity_estimate.py --out runs/opacity_estimate --stefan-convention c1
    python3 tools/opacity_estimate/selfcheck.py --dir runs/opacity_estimate --stefan-convention c1

> 选错约定会让表内 j / dj_dT 与求解器普朗克函数差 2997.9 倍（发射、FC 因子与边界
> 入流整体偏）。**本子任务不替项目决定**，需由单位层统一后固定其一。

## 有效性窗口（务必读）

- 束缚–束缚模型只覆盖 **Sn⁸⁺–Sn¹⁶⁺**，即 Z̄ ∈ [8, 16] ↔ **T ∈ [18.3, 58.0] eV**
  （Z̄ = 1.4·T^0.6，T 为电子温度）。窗口外束缚–束缚不透明度塌到 ~0，**表不可用**。
- **带外（E ≳ 100 eV）不透明度不可用**：Kramers 自由–束缚对 Sn n=4 壳层的截面
  严重偏小。带内（90.9–92.8 eV）不受影响，因为估算的价壳层光电离边（157 eV）在带上方。
- **谱纯度（30/45/60% 锚点）无法用本表检验**，因为带外跃迁没有建模。

## 替换真实表时改哪里

1. **只换数据**：用真实表在同一格式下重写 sn_est_*.txt（表头去掉 ESTIMATED）。
   生成器与 C++ 侧都不用改。
2. **换平均方式**：本表用**普朗克平均**（使 j = κ_a B_g 精确等于群积分发射）。
   真实表若是 Rosseland 平均，改 Model.group_average() 的权重。
3. **NLTE 发射**：若真实表给的是非 LTE 发射，把 kirchhoff 1 改成 0，
   并确认 j 列是发射而不是 κ·B。
4. **没有 dj_dT**：columns 去掉 dj_dT 一列即可（C++ 会退回 f=1 并警告一次）。
5. **群边界**：make_edges()；带内群数用 --band-groups。
6. **A/B 实验**：真实表通常给不出"只含单激发"的版本，届时 A/B 要么用真实表的两套
   数据，要么删掉。
7. **C++ 侧不需要改任何东西**（表格式已冻结），只需在命令行传 stefan/group_kb/c_light。
