# EUV-RadHydro 工作台（前端）

LPP-EUV 主脉冲辐射–流体耦合程序 `radhydro_transport` 的本机前端。
**计算全部在 supertang 上跑**；本机只做三件事：把参数变成初始场文件与命令行、
通过 SSH 提交并回收日志、把结果解析成能画的数字。

## 启动

    cd frontend
    python3 server.py                # 默认 http://127.0.0.1:8777（端口见 config.json）
    python3 server.py --port 9000

只依赖 Python 3 标准库，无第三方包、无构建步骤、无 CDN（可离线打开）。
需要能免密 SSH 到 `supertang`（`ssh -o BatchMode=yes supertang` 能通）。

## 界面

左侧参数面板（按 `lib/params.py` 里的 schema 自渲染，带条件显示），右侧三块：
**预检与预估**、**任务队列**、**任务详情**（日志流 + 结果卡片 + 图 + 输出文件下载）。

阶段：

| 阶段 | 做什么 |
|---|---|
| 主脉冲：辐射–流体耦合 | 流体推进 + 每步一次准静态输运 |
| 冻结背景：只做辐射输运 | `freeze_hydro=1 freeze_temperature=1`，ρ、T、速度全冻结 |
| 预脉冲：只生成初始状态 | 只在本地生成初始场文件，**不提交计算** |

预脉冲初始状态三种来源：经验盘靶（解析，带冕区）、解析自相似等温膨胀、回归用热球
（代码单位）；也可以直接导入 `coupling/INIT_FIELD_FORMAT.md` 格式的文件。

## 预检会拦什么（都是真会出错的地方）

- **远端二进制缺键**：求解器对未知键静默忽略，所以前端先跑一次驱动的 `keys=1` 探针
  （驱动自己打印 `driver-keys` / `transport-keys` 两段键表），缺 `init`/`freeze_hydro`/`units`/
  `domain_r`/`collector`/`material_table`/`laser` 时**阻断提交**而不是假装成功。
  只有没有该探针的旧二进制才回退到 `strings` 扫描，而扫描会假阴性：编译器会合并相邻字面量
  （`freeze_hydro` 在二进制里是 `!freeze_hydro`），单字母键 `A` 根本不被 `strings -n 2` 输出。
- **靶在网格上不可分辨**：例如 1.5 µm 厚的盘配 32×32 流体网格（单元 10.9 µm），
  初始场会被抹平——预检会直接警告，并同时给出初始场文件与流体网格的单元尺寸。
- **τ 粗估的锚点适用性**：文献锚点（线心 8.3×10⁶ cm²/g、高阶 1.0×10⁶ cm²/g）是在
  ρ=2×10⁻⁴ g/cm³、T_Z=26 eV 下给的；密度差超过一个量级的行会被标"不可用"。
- **冻结背景 + 激光**：冻结背景没有流体能量方程，驱动直接拒绝 `laser=1`（与
  `freeze_hydro`/`freeze_temperature` 互斥），预检**阻断**。
- **冕区过密**：冕区 n_e ≥ n_c 时激光在冕区就被挡住，沉积为 0（驱动实测如此），预检**阻断**；
  靶区 n_e > n_c 只提示（激光沉积到临界面为止，到达临界面的功率被丢弃）。
- **估算不透明度**：选"自建估算表"时结果标注 ESTIMATED，不能当物理预言。

## 诚实边界（不要在界面上被误导）

- **预脉冲不模拟液滴成形**：我们的流体是欧拉、单温、理想气体，没有自由面、表面张力与
  两相 EOS。预脉冲阶段只设定主脉冲的初始 (ρ,T)，且这些解析模型都是 ESTIMATE。
- **角分布图的 φ、μ 是求解器的角度分箱**，换算成物理极角要按求解器约定确认。
- **单位**：启用 `units=sn_lpp` 时 `t_end`、`domain_r`、`domain_z` 都由前端换算成代码单位
  后传入（R=350 µm → `domain_r=3.5`，L₀=100 µm）。辐射侧用**流体功率标度**
  （`stefan_code = σ_SB·(K/eV·T0)⁴/(u0·v0)`，逃逸/带内/收集镜功率用 `u0·v0·L0²`），
  代价是求解器里的辐射能量密度是物理值的 c_code 倍，诊断时要除以 c_code。
  前端 `lib/units.py` 与远端生成的 `coupling/units/sn_lpp.derived` 逐键交叉核对，
  相对差 > 1e-9 才告警。
- **成本预估不可靠**：界面给的是项目内实测参考点（4.4M 自由度 1.36 s；level 5 >1800 s；
  level 6 >3.5 h、≈38 GB/rank），不是外推公式。

## 目录

    config.json            应用名、远端主机/仓库、二进制路径、端口
    server.py              HTTP 服务（仅标准库）
    lib/units.py           物理→代码单位换算（只从四个基本单位推导）
    lib/initfield.py       初始场模型（点值函数 + 网格 + 细线剖面）
    lib/params.py          参数 schema、校验、命令行构建、预检
    lib/remote.py          SSH 封装（路径 tilde 安全、能力检查、瞬时失败重试）
    lib/jobs.py            任务存储、提交、日志增量读取、结果解析
    static/                index.html / app.css / app.js（无第三方依赖）
    jobs/                  本地任务记录与生成的初始场文件

## HTTP 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/schema` | 参数 schema 与默认值（界面据此自渲染） |
| GET | `/api/config` | 应用名、远端状态、负载、二进制能力、单位预设 |
| POST | `/api/preview` | 预检：派生量、初始场预览、线剖面、τ 粗估、命令行、警告/阻断项 |
| POST | `/api/jobs` | 建任务（校验 → 生成初始场 → 上传 → `nohup` 提交） |
| GET | `/api/jobs`、`/api/jobs/<id>` | 任务列表 / 详情 |
| GET | `/api/jobs/<id>/log?offset=` | 增量日志 |
| GET | `/api/jobs/<id>/results` | 解析后的数字与场（供绘图） |
| GET | `/api/jobs/<id>/files`、`/file/<name>` | 远端输出文件列表 / 下载 |
| GET | `/api/jobs/<id>/init` | 本地生成的初始场文件 |
| POST | `/api/jobs/<id>/stop` | 只杀该任务自己记录的 PID |

## 激光沉积与 CE

`laser=1` 走 `radhydro/laser.h`：光束从计算域顶部沿 -z 入射，按逆轫致吸收把能量沉积进流体
（需要 `units=` 与 `Zbar > 0`）。命令下发的是 `laser_wavelength_um` / `laser_I0_Wcm2` /
`laser_spot_um` / `laser_spot_flat` / `laser_envelope` / `laser_t_centre_ns` /
`laser_pulse_ns`；**CE 用本次运行的吸收能量作分母**
（`CE (absorbed) = 带内逃逸能量 / 激光吸收能量`），所以不再下发名义的
`laser_power` / `laser_energy` / `laser_duration`。带激光时驱动额外打印收支 `(1')`
（含激光吸收的流体能量守恒），`(1)`/`(3)` 不含激光输入，界面按 `(1')` 展示。

## 已知待办

- 角分布的物理极角换算待确认求解器约定。
- 群边界预览目前按对数等距画，实际边界以求解器为准（`inband_group=1` 时求解器会自行加群，
  日志里的群数以驱动打印的为准）。
- `IonizingGas` EOS 尚未与激光/热传导联用；AMR + 激光未测。
- 烧蚀标度律未复现公开结果（我们 T_max ∝ I^0.402，公开 0.667）。
- 不透明度仍是自建估算表（ESTIMATED），真实表到位后经 `material_table=` 替换。
