"""Parameter schema, validation, init-field generation, command building and
the pre-flight preview of the frontend.

The schema is the single source of truth: the UI renders itself from
GET /api/schema, and every parameter carries its unit and its meaning.
"""
import math

from . import initfield
import os

from .units import Units, load_preset, parse_cfg

# --------------------------------------------------------------- schema
SCHEMA = [
    {"group": "stage", "title": "阶段", "fields": [
        {"key": "stage", "label": "计算阶段", "type": "select", "default": "main_pulse",
         "options": [["main_pulse", "主脉冲：辐射–流体耦合"],
                     ["frozen", "冻结背景：只做辐射输运"],
                     ["prepulse", "预脉冲：只生成初始状态（不计算）"]],
         "help": "预脉冲不做液滴成形模拟：我们的流体是欧拉、单温、理想气体，没有自由面、表面张力与两相 EOS。本阶段只设定主脉冲的初始 (ρ,T) 场。"},
    ]},
    {"group": "prepulse", "title": "预脉冲初始状态 (ρ, T)", "fields": [
        {"key": "init_kind", "label": "初始状态来源", "type": "select", "default": "disk",
         "options": [["disk", "经验盘靶（解析，带冕区）"],
                     ["mora", "解析自相似等温膨胀"],
                     ["blob", "回归用热球（代码单位）"],
                     ["import", "导入已有 init 文件"]],
         "help": "前三种由前端生成 coupling/INIT_FIELD_FORMAT.md 的 layout A 二维网格文件；导入则原样透传。"},
        {"key": "disk_D_um", "label": "盘直径 D", "type": "number", "default": 245.0, "unit": "µm",
         "show_if": {"init_kind": "disk"}},
        {"key": "disk_thickness_um", "label": "盘厚度", "type": "number", "default": 1.5, "unit": "µm",
         "show_if": {"init_kind": "disk"}},
        {"key": "disk_rho_gcm3", "label": "盘密度 ρ", "type": "number", "default": 6.9, "unit": "g/cm³",
         "show_if": {"init_kind": "disk"}},
        {"key": "disk_T_eV", "label": "盘温度 T", "type": "number", "default": 1.0, "unit": "eV",
         "show_if": {"init_kind": "disk"}},
        {"key": "disk_edge_um", "label": "边缘平滑宽度", "type": "number", "default": 5.0, "unit": "µm",
         "show_if": {"init_kind": "disk"}},
        {"key": "corona_rho_gcm3", "label": "冕区密度 ρ₀", "type": "number", "default": 1e-4, "unit": "g/cm³",
         "show_if": {"init_kind": "disk"}},
        {"key": "corona_T_eV", "label": "冕区温度 T₀", "type": "number", "default": 10.0, "unit": "eV",
         "show_if": {"init_kind": "disk"}},
        {"key": "corona_L_um", "label": "冕区标长 L", "type": "number", "default": 50.0, "unit": "µm",
         "show_if": {"init_kind": "disk"}},
        {"key": "mora_R0_um", "label": "初始半径 R₀", "type": "number", "default": 25.0, "unit": "µm",
         "show_if": {"init_kind": "mora"}},
        {"key": "mora_rho0_gcm3", "label": "中心密度 ρ₀", "type": "number", "default": 6.9, "unit": "g/cm³",
         "show_if": {"init_kind": "mora"}},
        {"key": "mora_T0_eV", "label": "温度 T₀", "type": "number", "default": 1.0, "unit": "eV",
         "show_if": {"init_kind": "mora"}},
        {"key": "mora_t_exp_ns", "label": "膨胀时间 t", "type": "number", "default": 50.0, "unit": "ns",
         "show_if": {"init_kind": "mora"}},
        {"key": "mora_zbar", "label": "电离度 Z̄", "type": "number", "default": 1.0, "unit": "",
         "show_if": {"init_kind": "mora"}},
        {"key": "blob_R", "label": "热球半径 R", "type": "number", "default": 0.3, "unit": "代码单位",
         "show_if": {"init_kind": "blob"}},
        {"key": "blob_z0", "label": "热球中心 z₀", "type": "number", "default": 0.5, "unit": "代码单位",
         "show_if": {"init_kind": "blob"}},
        {"key": "blob_rho", "label": "热球密度 ρ", "type": "number", "default": 1.0, "unit": "代码单位",
         "show_if": {"init_kind": "blob"}},
        {"key": "blob_T_hot", "label": "热球温度 T_hot", "type": "number", "default": 1.0, "unit": "代码单位",
         "show_if": {"init_kind": "blob"}},
        {"key": "blob_T_cold", "label": "冷区温度 T_cold", "type": "number", "default": 0.1, "unit": "代码单位",
         "show_if": {"init_kind": "blob"}},
        {"key": "init_text", "label": "init 文件内容", "type": "textarea", "default": "",
         "show_if": {"init_kind": "import"},
         "help": "粘贴 coupling/INIT_FIELD_FORMAT.md 格式的文件内容（layout A 或 B）。"},
    ]},
    {"group": "laser", "title": "激光", "fields": [
        {"key": "laser_on", "label": "启用激光沉积", "type": "checkbox", "default": False,
         "help": "驱动已接线流体侧体激光沉积（laser=1 → radhydro/laser.h）：光束从计算域顶部沿 -z 入射，"
                 "按逆轫致吸收把能量沉积进流体；CE 用本次运行的吸收能量作分母。"
                 "与冻结背景阶段互斥（冻结阶段没有流体能量方程）。"},
        {"key": "laser_wavelength_um", "label": "波长 λ", "type": "select", "default": "10.6",
         "options": [["10.6", "10.6 µm（CO₂）"], ["1.064", "1.064 µm（Nd:YAG）"],
                     ["1.88", "1.88 µm"], ["custom", "自定义"]],
         "show_if": {"laser_on": True}},
        {"key": "laser_wavelength_custom_um", "label": "自定义波长", "type": "number", "default": 10.6,
         "unit": "µm", "show_if": {"laser_on": True, "laser_wavelength_um": "custom"}},
        {"key": "laser_I0_Wcm2", "label": "峰值强度 I₀", "type": "log", "default": 8e9,
         "min": 1e8, "max": 1e13, "unit": "W/cm²", "show_if": {"laser_on": True}},
        {"key": "laser_pulse_ns", "label": "脉宽 τ（FWHM）", "type": "number", "default": 10.0, "unit": "ns",
         "show_if": {"laser_on": True},
         "help": "高斯包络的 FWHM；平顶时为持续时间。≤0 表示时间上恒定。"},
        {"key": "laser_t_centre_ns", "label": "包络中心 t_c", "type": "number", "default": 5.0, "unit": "ns",
         "show_if": {"laser_on": True},
         "help": "驱动从 t=0 开始积分包络：t_c 之前的那部分脉冲不会被沉积。"},
        {"key": "laser_envelope", "label": "时间包络", "type": "select", "default": "gaussian",
         "options": [["gaussian", "高斯"], ["flattop", "平顶"]], "show_if": {"laser_on": True}},
        {"key": "laser_spot_um", "label": "焦斑半径 r_s", "type": "number", "default": 115.0, "unit": "µm",
         "show_if": {"laser_on": True},
         "help": "驱动约定：高斯焦斑 I(r)=I₀·exp(-r²/r_s²)（r_s 为 1/e 强度半径），"
                 "平顶为半径 r_s 的圆盘；≤0 表示径向均匀。"},
        {"key": "laser_spot_shape", "label": "焦斑形状", "type": "select", "default": "gaussian",
         "options": [["gaussian", "高斯（1/e 强度半径）"], ["flat_top", "平顶圆盘"]],
         "show_if": {"laser_on": True}},
        {"key": "laser_energy_override_J", "label": "总能量（留空则由上面估算）", "type": "number",
         "default": 0.0, "unit": "J", "show_if": {"laser_on": True},
         "help": "只改预览里显示的名义脉冲能量：命令下发的是 I₀、焦斑与脉宽，"
                 "沉积能量由驱动按实际吸收算出，不读这个覆盖值。"},
    ]},
    {"group": "domain", "title": "计算域与网格", "fields": [
        {"key": "domain_r_um", "label": "径向尺寸 R_max", "type": "number", "default": 350.0, "unit": "µm",
         "show_if": {"init_kind": ["disk", "mora"]}},
        {"key": "domain_z_um", "label": "轴向尺寸 Z_max", "type": "number", "default": 350.0, "unit": "µm",
         "show_if": {"init_kind": ["disk", "mora"]}},
        {"key": "target_z_um", "label": "靶中心 z", "type": "number", "default": 175.0, "unit": "µm",
         "show_if": {"init_kind": ["disk", "mora"]}},
        {"key": "fluid_level", "label": "流体层级", "type": "int", "default": 5, "min": 2, "max": 8},
        {"key": "coupling_level", "label": "耦合网格层级", "type": "int", "default": 4, "min": 2, "max": 7},
        {"key": "rte_level", "label": "输运网格层级", "type": "int", "default": 4, "min": 2, "max": 7},
        {"key": "np", "label": "MPI 进程数", "type": "int", "default": 4, "min": 1, "max": 32},
        {"key": "t_end_ns", "label": "计算时长 t_end", "type": "number", "default": 10.0, "unit": "ns",
         "show_if": {"init_kind": ["disk", "mora"]}},
        {"key": "t_end_code", "label": "计算时长 t_end", "type": "number", "default": 0.05, "unit": "代码单位",
         "show_if": {"init_kind": ["blob", "import"]}},
        {"key": "cfl", "label": "CFL", "type": "number", "default": 0.4, "min": 0.05, "max": 0.9},
    ]},
    {"group": "radiation", "title": "辐射输运", "fields": [
        {"key": "opacity_source", "label": "不透明度来源", "type": "select", "default": "gray",
         "options": [["gray", "灰体 κ = κ₀ ρ^a T^-b（代码单位）"],
                     ["estimated", "自建估算表（ESTIMATED，未验证）"],
                     ["external", "外部表文件（合作方 / 真实数据）"]]},
        {"key": "kappa0", "label": "κ₀", "type": "number", "default": 0.05, "unit": "代码单位",
         "show_if": {"opacity_source": "gray"},
         "help": "回归基线用 0.05。输运求解器自身默认是 1，那是另一个（更不透明）的问题。"},
        {"key": "kappa0_cm2g", "label": "κ₀（物理覆盖值）", "type": "number", "default": 0.0, "unit": "cm²/g",
         "show_if": {"opacity_source": "gray"},
         "help": "留 0 表示用上面的代码单位 κ₀；>0 时按 κ₀_code = κ₀·ρ₀·L₀ 换算后覆盖。"},
        {"key": "table_path", "label": "表文件路径（远端）", "type": "text", "default": "",
         "show_if": {"opacity_source": ["estimated", "external"]},
         "help": "远端相对仓库根目录的路径，例如 runs/opacity_estimate/sn_est_B.tab。"},
        {"key": "groups", "label": "频群数", "type": "int", "default": 12, "min": 1, "max": 64},
        {"key": "group_emin_eV", "label": "群下限", "type": "number", "default": 10.0, "unit": "eV"},
        {"key": "group_emax_eV", "label": "群上限", "type": "number", "default": 1000.0, "unit": "eV"},
        {"key": "inband_group", "label": "带内单独成群（90.9–92.8 eV）", "type": "checkbox", "default": True},
        {"key": "inband_lo_eV", "label": "带内下限", "type": "number", "default": 90.9, "unit": "eV"},
        {"key": "inband_hi_eV", "label": "带内上限", "type": "number", "default": 92.8, "unit": "eV"},
        {"key": "sigma0", "label": "散射 σ₀", "type": "number", "default": 0.0, "unit": "代码单位"},
        {"key": "fc", "label": "Fleck–Cummings 有效散射", "type": "checkbox", "default": False},
        {"key": "radiation_pressure", "label": "辐射压（动量源项）", "type": "checkbox", "default": True},
        {"key": "px", "label": "空间多项式次数 px", "type": "int", "default": 1, "min": 1, "max": 3},
        {"key": "ps", "label": "角度多项式次数 ps", "type": "int", "default": 1, "min": 1, "max": 3,
         "help": "相空间间断 Galerkin 的角度次数（不是 S_N 的求积阶数）。"},
    ]},
    {"group": "diagnostics", "title": "单位与诊断", "fields": [
        {"key": "A", "label": "原子量 A", "type": "number", "default": 118.71, "unit": "g/mol",
         "show_if": {"units_preset": "sn_lpp"},
         "help": "气体常数无法由四个基本单位推导，units= 激活时驱动要求 A 与 Zbar（或 gas_constant_phys）。"},
        {"key": "Zbar", "label": "平均电离度 Z̄", "type": "number", "default": 10.0, "unit": "",
         "show_if": {"units_preset": "sn_lpp"}},
        {"key": "units_preset", "label": "单位预设", "type": "select", "default": "sn_lpp",
         "options": [["sn_lpp", "sn_lpp（L₀=100 µm, t₀=1 ns, ρ₀=1 g/cm³, T₀=1 eV）"],
                     ["none", "无（纯代码单位）"]]},
        {"key": "collector_half_angle_deg", "label": "收集镜半锥角", "type": "number", "default": 30.0,
         "unit": "°", "min": 1.0, "max": 90.0,
         "help": "绕 +z 的锥；输出该立体角内的带内功率及其占带内 2π 的比例。"},
        {"key": "collector_on", "label": "输出收集镜 QoI", "type": "checkbox", "default": True},
        {"key": "hist_phi", "label": "角直方图 φ 分箱", "type": "int", "default": 16, "min": 4, "max": 64},
        {"key": "hist_mu", "label": "角直方图 μ 分箱", "type": "int", "default": 16, "min": 4, "max": 64},
    ]},
    {"group": "run", "title": "运行", "fields": [
        {"key": "dry_run", "label": "只生成命令与文件，不提交", "type": "checkbox", "default": True},
        {"key": "skip_fluid", "label": "只解一次输运，不推进流体", "type": "checkbox", "default": False,
         "help": "对应驱动的 skip_fluid=1（参考解与 L4 逃逸因子用）。"},
        {"key": "compat_mode", "label": "仅使用驱动现有支持的键（调试用）", "type": "checkbox",
         "default": False,
         "help": "省略 init/units/domain_r/domain_z/collector/freeze_*/laser 等新键，"
                 "用于在旧二进制上验证「提交→日志→解析→绘图」整条链路。"},
        {"key": "verbose", "label": "详细日志", "type": "checkbox", "default": True},
        {"key": "notes", "label": "备注", "type": "text", "default": ""},
    ]},
]


def defaults():
    d = {}
    for g in SCHEMA:
        for f in g["fields"]:
            d[f["key"]] = f["default"]
    return d


def _num(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def wavelength_um(p):
    w = p.get("laser_wavelength_um", "10.6")
    if w == "custom":
        return _num(p.get("laser_wavelength_custom_um"), 10.6)
    return _num(w, 10.6)


def laser_energy_J(p):
    """Energy of the whole pulse, with the conventions of the driver:
    gaussian spot I = I0 exp(-(r/r_s)^2) (r_s = 1/e INTENSITY radius, so the
    area factor is pi r_s^2), gaussian envelope exp(-4 ln2 (t-t_c)^2/w^2)
    with w = FWHM."""
    I0 = _num(p.get("laser_I0_Wcm2"))
    tau = _num(p.get("laser_pulse_ns")) * 1e-9
    rs = _num(p.get("laser_spot_um")) * 1e-4
    if p.get("laser_envelope") == "flattop":
        t_fac = tau
    else:
        t_fac = tau * math.sqrt(math.pi / (4.0 * math.log(2.0)))
    return I0 * t_fac * math.pi * rs * rs


def laser_deposited_energy_J(p, t_end_ns):
    """The part of the pulse that falls inside the run [0, t_end]: what the
    driver can actually deposit (the envelope is evaluated from t = 0)."""
    I0 = _num(p.get("laser_I0_Wcm2"))
    rs = _num(p.get("laser_spot_um")) * 1e-4
    tau = _num(p.get("laser_pulse_ns")) * 1e-9
    tc = _num(p.get("laser_t_centre_ns")) * 1e-9
    T = t_end_ns * 1e-9
    if p.get("laser_envelope") == "flattop":
        if tau <= 0:
            t_fac = T
        else:
            t_fac = max(0.0, min(T, tc + tau) - max(0.0, tc))
    else:
        if tau <= 0:
            t_fac = T
        else:
            k = 2.0 * math.sqrt(math.log(2.0)) / tau
            pref = 0.5 * tau * math.sqrt(math.pi / (4.0 * math.log(2.0)))
            t_fac = pref * (math.erf(k * (T - tc)) - math.erf(k * (0.0 - tc)))
    return I0 * t_fac * math.pi * rs * rs


# --------------------------------------------------------------- init field
def build_init(p, path, nr=None, nz=None):
    """Write the init file for the given parameters. Returns metadata."""
    kind = p.get("init_kind", "disk")
    if kind == "import":
        text = p.get("init_text", "")
        ok, msg = initfield.check_header(text)
        if not ok:
            raise ValueError(msg)
        with open(path, "w") as f:
            f.write(text if text.endswith("\n") else text + "\n")
        return {"kind": "import", "units": "as in file", "n": None}

    k, fn, meta, dom, zt, units = _model(p)
    r0, r1, z0, z1 = dom
    if nr is None:
        nr = init_resolution(p)[0]
    if nz is None:
        nz = nr
    rho, T = initfield.grid_field(fn, r0, r1, nr, z0, z1, nz, zt)
    note = ("hot blob (regression baseline)" if k == "blob"
            else "ESTIMATED pre-pulse state, generated by the frontend")
    n = initfield.write_layout_a(path, r0, r1, nr, z0, z1, nz, rho, T, units=units, note=note)
    return {"kind": k, "units": units, "n": n, "nr": nr, "nz": nz,
            "cell_r_cm": (r1 - r0) / nr, "cell_z_cm": (z1 - z0) / nz,
            "r1_cm": r1, "z1_cm": z1, **meta}


def _model(p):
    """(kind, point_fn, meta, (r0, r1, z0, z1), z_target, units)."""
    kind = p.get("init_kind", "disk")
    if kind == "mora":
        R = _num(p.get("domain_r_um")) * 1e-4
        Z = _num(p.get("domain_z_um")) * 1e-4
        zt = _num(p.get("target_z_um")) * 1e-4
        mp = initfield.mora_params(_num(p.get("mora_R0_um")), _num(p.get("mora_T0_eV")),
                                   _num(p.get("mora_t_exp_ns")), _num(p.get("mora_zbar"), 1.0))
        mp["rho0"] = _num(p.get("mora_rho0_gcm3"))
        mp["T0"] = _num(p.get("mora_T0_eV"))
        fn = initfield.make_point_fn("mora", mp=mp)
        meta = {"R_um": mp["R_cm"] * 1e4, "cs_cms": mp["cs_cms"],
                "t0_ns": mp["t0_ns"], "t_over_t0": mp["t_over_t0"]}
        return "mora", fn, meta, (0.0, R, 0.0, Z), zt, "physical"
    if kind == "disk":
        R = _num(p.get("domain_r_um")) * 1e-4
        Z = _num(p.get("domain_z_um")) * 1e-4
        zt = _num(p.get("target_z_um")) * 1e-4
        dp = initfield.disk_params(
            _num(p.get("disk_D_um")), _num(p.get("disk_thickness_um")),
            _num(p.get("disk_rho_gcm3")), _num(p.get("disk_T_eV")),
            _num(p.get("disk_edge_um")), _num(p.get("corona_rho_gcm3")),
            _num(p.get("corona_T_eV")), _num(p.get("corona_L_um")))
        fn = initfield.make_point_fn("disk", dp=dp)
        meta = {"Rd_um": dp["Rd_cm"] * 1e4, "h_um": dp["h_cm"] * 1e4,
                "Lc_um": dp["Lc_cm"] * 1e4}
        return "disk", fn, meta, (0.0, R, 0.0, Z), zt, "physical"
    bp = initfield.blob_params(_num(p.get("blob_R")), _num(p.get("blob_z0")),
                               _num(p.get("blob_rho")), _num(p.get("blob_T_hot")),
                               _num(p.get("blob_T_cold")))
    fn = initfield.make_point_fn("blob", bp=bp)
    return "blob", fn, {"R": bp["R"]}, (0.0, 1.0, 0.0, 1.0), bp["z0"], "code"


def target_thickness_cm(p):
    kind = p.get("init_kind")
    if kind == "disk":
        return _num(p.get("disk_thickness_um")) * 1e-4
    if kind == "mora":
        return 2.0 * _num(p.get("mora_R0_um")) * 1e-4
    return None


def init_resolution(p):
    """(nr, nz, cell_cm, resolves_target) of the generated init file."""
    k, _fn, _meta, dom, _zt, _u = _model(p)
    r0, r1, z0, z1 = dom
    span = max(r1 - r0, z1 - z0)
    base_n = 2 ** int(_num(p.get("fluid_level"), 5))
    th = target_thickness_cm(p)
    if th and th > 0:
        need = int(math.ceil(span / th * 4))
        n = max(base_n, min(512, need))
    else:
        n = max(64, min(512, base_n))
    cell = span / n
    resolves = (th is None) or (cell <= th / 2.0)
    return n, n, cell, resolves


# --------------------------------------------------------------- command
def _fmt(v):
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return ("%.10g" % v)
    return str(v)


def build_command(p, cfg, job_id, init_remote=None, caps=None):
    """Return (argv list, human-readable command line, notes)."""
    notes = []
    binary = cfg["binaries"]["coupled"]
    keys = []

    stage = p.get("stage")
    compat = bool(p.get("compat_mode"))
    kind = p.get("init_kind")
    preset = p.get("units_preset", "none")

    if not compat and preset != "none":
        keys += [("A", "%.10g" % _num(p.get("A"), 118.71)),
                 ("Zbar", "%.10g" % _num(p.get("Zbar"), 10.0))]

    if not compat:
        if stage == "frozen":
            keys += [("freeze_hydro", "1"), ("freeze_temperature", "1")]
        elif stage == "main_pulse":
            keys += [("freeze_hydro", "0")]
        keys += [("units", preset)]
    else:
        notes.append("兼容模式：已省略 init/units/domain_r/domain_z/collector/freeze_*/laser 等新键，"
                     "驱动使用自带的热球初值与单位方盒。")

    u = None
    if preset != "none":
        u = load_preset(cfg["units_preset_file"](preset)) if callable(cfg.get("units_preset_file")) else None

    if not compat and kind in ("disk", "mora"):
        R_cm = _num(p.get("domain_r_um")) * 1e-4
        Z_cm = _num(p.get("domain_z_um")) * 1e-4
        if u is not None:
            keys += [("domain_r", "%.10g" % (R_cm / u.L0)),
                     ("domain_z", "%.10g" % (Z_cm / u.L0))]
            notes.append("domain_r/domain_z 由物理尺寸换算为代码单位：R=%.6g cm → %.6g，"
                         "Z=%.6g cm → %.6g（L₀=%.6g cm）。"
                         % (R_cm, R_cm / u.L0, Z_cm, Z_cm / u.L0, u.L0))
        else:
            keys += [("domain_r", "1"), ("domain_z", "1")]
            notes.append("未启用单位预设：domain_r/domain_z 取 1，与物理尺寸无对应关系。")
    if not compat and init_remote:
        keys += [("init", init_remote)]

    keys += [("fluid_level", p.get("fluid_level")), ("coupling_level", p.get("coupling_level")),
             ("rte_level", p.get("rte_level")), ("cfl", p.get("cfl")),
             ("skip_fluid", "1" if p.get("skip_fluid") else "0")]

    # time
    if kind in ("disk", "mora"):
        t_ns = _num(p.get("t_end_ns"), 10.0)
        if u is not None:
            keys += [("t_end", "%.10g" % (t_ns * 1e-9 / u.t0))]
            notes.append("t_end 已由前端换算为代码单位（%.6g ns → %.6g）。"
                         % (t_ns, t_ns * 1e-9 / u.t0))
        else:
            keys += [("t_end", "%.10g" % t_ns)]
            notes.append("未启用单位预设：t_end 按 ns 原样传入，物理意义不成立。")
    else:
        keys += [("t_end", p.get("t_end_code"))]

    # opacity
    src = p.get("opacity_source")
    if src == "gray":
        k0 = _num(p.get("kappa0"), 0.05)
        kphys = _num(p.get("kappa0_cm2g"), 0.0)
        if kphys > 0 and u is not None:
            k0 = kphys * u.rho0 * u.L0
            notes.append("κ₀ 由 %.6g cm²/g 换算为代码单位 %.6g。" % (kphys, k0))
        keys += [("kappa0", "%.10g" % k0)]
    else:
        keys += [("material_table", p.get("table_path", ""))]

    keys += [("groups", p.get("groups")),
             ("group_emin", p.get("group_emin_eV")), ("group_emax", p.get("group_emax_eV")),
             ("inband", "%s:%s" % (p.get("inband_lo_eV"), p.get("inband_hi_eV"))),
             ("inband_group", p.get("inband_group")),
             ("sigma0", p.get("sigma0")), ("fc", p.get("fc")),
             ("radiation_pressure", p.get("radiation_pressure")),
             ("px", p.get("px")), ("ps", p.get("ps")),
             ("hist_phi", p.get("hist_phi")), ("hist_mu", p.get("hist_mu")),
             ("verbose", p.get("verbose")),
             ("dump", "runs/jobs/%s/dump" % job_id)]

    if p.get("collector_on") and not compat:
        th = math.radians(_num(p.get("collector_half_angle_deg"), 30.0))
        keys += [("collector", "0:%.15g:%.15g:1" % (math.pi, math.cos(th)))]

    if p.get("laser_on") and not compat:
        # volumetric deposition into the fluid (radhydro/laser.h): the beam
        # enters at the top of the domain and travels along -z. The CE is
        # taken from the ABSORBED energy of the run, so the nominal
        # laser_power / laser_energy / laser_duration keys are not sent.
        keys += [("laser", "1"),
                 ("laser_wavelength_um", "%.10g" % wavelength_um(p)),
                 ("laser_I0_Wcm2", "%.10g" % _num(p.get("laser_I0_Wcm2"))),
                 ("laser_spot_um", "%.10g" % _num(p.get("laser_spot_um"))),
                 ("laser_spot_flat", "1" if p.get("laser_spot_shape") == "flat_top" else "0"),
                 ("laser_envelope", "flat_top" if p.get("laser_envelope") == "flattop"
                  else "gaussian"),
                 ("laser_t_centre_ns", "%.10g" % _num(p.get("laser_t_centre_ns"))),
                 ("laser_pulse_ns", "%.10g" % _num(p.get("laser_pulse_ns")))]

    argv = ["mpirun", "-np", str(int(_num(p.get("np"), 4))), binary]
    for k, v in keys:
        if v is None or v == "":
            continue
        argv.append("%s=%s" % (k, _fmt(v)))
    return argv, " ".join(argv), notes


# --------------------------------------------------------------- preview
COST_REFERENCE = [
    {"name": "输运探照灯（σ_s=0）", "dofs": "4.4M", "np": 8, "time": "1.36 s", "mem": "—"},
    {"name": "耦合 level 3（8×8 耦合网格）", "dofs": "—", "np": 2, "time": "秒级", "mem": "—"},
    {"name": "耦合 level 5", "dofs": "—", "np": 8, "time": ">1800 s（前台超时）", "mem": "—"},
    {"name": "耦合 level 6（64×64 耦合网格，rte 6）", "dofs": "—", "np": 8,
     "time": ">3.5 h（未完）", "mem": "≈38 GB/rank"},
]

# The driver deposits the laser into the fluid (laser=1 -> radhydro::LaserModel
# -> FluidSolver::set_laser). Flip to False only if that wiring is removed.
LASER_DEPOSITION_WIRED = True

KAPPA_ANCHORS = [
    {"name": "线心（Sn¹³⁺ 13.286 nm）", "kappa_cm2g": 8.3e6,
     "cond": "ρ=2e-4 g/cm³, T_Z=26 eV"},
    {"name": "高阶（双/三激发，13.5 nm 以上）", "kappa_cm2g": 1.0e6,
     "cond": "ρ=2e-4 g/cm³, T_Z=26 eV"},
]


def preview(p, cfg, caps=None, remote=None):
    """Everything the UI shows before submitting. Pure local computation."""
    out = {"errors": [], "warnings": [], "notes": [], "derived": {}, "cost": COST_REFERENCE}
    kind = p.get("init_kind")
    stage = p.get("stage")
    preset = p.get("units_preset", "none")

    u = None
    if preset != "none":
        u = load_preset(cfg["units_preset_file"](preset))
        if u is None:
            out["errors"].append("读不到单位预设 %s（远端或本地缺失）。" % preset)
    out["derived"]["units"] = u.as_dict() if u else None
    if u is not None:
        out["notes"].append(
            "单位约定（与 coupling/units.h 一致）：输运是稳态（s·∇I + κI = q，不含 c、"
            "无时间导数），强度单位可自由选择，驱动取流体的功率标度：通量单位 u₀·v₀，"
            "stefan = σ_SB·(K/eV·T₀)⁴/(u₀·v₀)，辐射力用 c_light = c_code，FC 因子用流体 dt。"
            "代价：求解器的辐射能量密度是物理值的 c_code 倍（诊断需除以 c_code）。")
        dpath = cfg["units_preset_file"](preset).replace(".cfg", ".derived")
        try:
            if os.path.exists(dpath):
                d = parse_cfg(open(dpath).read())
                mine = u.as_dict()
                # every key the driver wrote and this module also derives
                cmp = []
                for key in sorted(k for k in d if k in mine):
                    a, b = d[key], mine[key]
                    cmp.append({"key": key, "cpp": a, "python": b,
                                "rel": abs(a - b) / max(abs(b), 1e-300)})
                out["derived"]["units_crosscheck"] = cmp
                bad = [c for c in cmp if c["rel"] > 1e-9]
                if bad:
                    out["warnings"].append(
                        "单位推导与 C++ 侧 %s.derived 不一致：%s" % (
                            preset, ", ".join("%s C++=%.6g / Python=%.6g"
                                              % (c["key"], c["cpp"], c["python"]) for c in bad)))
                else:
                    out["notes"].append("单位推导已与 C++ 侧 %s.derived 逐键核对："
                                        "%d 个共有键全部一致（相对差 < 1e-9）。"
                                        % (preset, len(cmp)))
            else:
                out["warnings"].append("找不到 %s.derived：无法与 C++ 侧交叉核对单位推导"
                                       "（驱动跑过一次 units=%s 后会生成）。" % (preset, preset))
        except Exception as exc:
            out["warnings"].append("读取 .derived 交叉核对失败：%s" % exc)

    # ---- grid sizes
    fl = int(_num(p.get("fluid_level"), 5))
    cl = int(_num(p.get("coupling_level"), 4))
    rl = int(_num(p.get("rte_level"), 4))
    out["derived"]["grid"] = {
        "fluid_cells_per_dim": 2 ** fl, "coupling_cells_per_dim": 2 ** cl,
        "transport_cells_per_dim": 2 ** rl,
        "fluid_cells": (2 ** fl) ** 2, "coupling_cells": (2 ** cl) ** 2,
        "transport_cells": (2 ** rl) ** 2,
    }
    if rl < cl:
        out["warnings"].append("输运网格层级 (%d) 低于耦合网格层级 (%d)：输运解会按耦合单元平均。"
                               % (rl, cl))
    if cl > fl:
        out["errors"].append("耦合网格层级 (%d) 不能高于流体层级 (%d)。" % (cl, fl))

    # ---- laser
    lam = wavelength_um(p)
    nc = 1.1e21 / max(lam, 1e-6) ** 2
    E = laser_energy_J(p)
    override = _num(p.get("laser_energy_override_J"), 0.0)
    t_end_ns = _num(p.get("t_end_ns"), 10.0) if kind in ("disk", "mora") else 0.0
    E_dep = laser_deposited_energy_J(p, t_end_ns) if t_end_ns > 0 else None
    # free electron density of the corona and of the target (physical units)
    zbar = _num(p.get("Zbar"), 0.0)
    A = _num(p.get("A"), 118.71)
    m_atom = max(A, 1e-12) * 1.66053906660e-24
    ne_corona = ne_target = None
    if kind == "disk":
        ne_corona = zbar * _num(p.get("corona_rho_gcm3")) / m_atom if zbar > 0 else None
        ne_target = zbar * _num(p.get("disk_rho_gcm3")) / m_atom if zbar > 0 else None
    elif kind == "mora":
        ne_target = zbar * _num(p.get("mora_rho0_gcm3")) / m_atom if zbar > 0 else None
    out["derived"]["laser"] = {
        "wavelength_um": lam, "n_c_cm3": nc,
        "energy_J_estimated": E, "energy_J_used": override if override > 0 else E,
        "energy_J_deposited": E_dep,
        "I0_Wcm2": _num(p.get("laser_I0_Wcm2")),
        "spot_um": _num(p.get("laser_spot_um")),
        "spot_shape": p.get("laser_spot_shape"),
        "envelope": p.get("laser_envelope"),
        "t_centre_ns": _num(p.get("laser_t_centre_ns")),
        "n_e_corona_cm3": ne_corona, "n_e_target_cm3": ne_target,
        "zbar": zbar,
    }
    if p.get("laser_on"):
        if not LASER_DEPOSITION_WIRED:
            out["warnings"].append("驱动没有激光沉积：激光键只作 CE 的分母。")
        if stage == "frozen":
            out["errors"].append("冻结背景阶段没有流体能量方程：驱动会拒绝 laser=1"
                                 "（freeze_hydro / freeze_temperature 与激光不兼容）。")
        if zbar <= 0:
            out["errors"].append("激光沉积需要 Z̄ > 0（驱动用它算自由电子密度）：请在"
                                 "「单位与诊断」里填 Z̄。")
        if ne_corona is not None and ne_corona >= nc:
            out["errors"].append(
                "冕区电子密度 n_e = %.3g cm⁻³ 已超过 %.4g µm 的临界密度 n_c = %.3g cm⁻³："
                "激光在冕区就被挡住，沉积为 0（驱动实测如此）。请降低冕区密度/Z̄，或换更短波长。"
                % (ne_corona, lam, nc))
        elif ne_target is not None and ne_target >= nc:
            out["notes"].append(
                "靶区 n_e = %.3g cm⁻³ > n_c = %.3g cm⁻³：激光只沉积到临界密度面为止，"
                "到达临界面的功率被丢弃（无反射、无折射）。" % (ne_target, nc))
        if E_dep is not None and E_dep < 0.98 * E:
            out["warnings"].append(
                "脉冲总能量 %.4g J 中只有 %.4g J 落在计算时长 [0, %.4g ns] 内（包络中心 t_c = %.4g ns）："
                "驱动从 t=0 开始积分包络，t_c 之前的部分不会被沉积。"
                % (E, E_dep, t_end_ns, _num(p.get("laser_t_centre_ns"))))
        if caps is not None and not caps.get("laser"):
            out["errors"].append("远端驱动缺少 laser 键（激光沉积）：无法提交。")
    if int(_num(p.get("np"), 4)) > 8:
        out["warnings"].append("MPI 进程数 > 8：机器上还有别的算例在跑，注意负载。")

    # ---- init field: coarse 2D preview + fine 1D line-outs + resolution check
    if kind in ("disk", "mora", "blob"):
        try:
            k, fn, meta, dom, zt, units = _model(p)
            r0, r1, z0, z1 = dom
            n = 64
            rho, T = initfield.grid_field(fn, r0, r1, n, z0, z1, n, zt)
            out["init_preview"] = {
                "nr": n, "nz": n, "rho": rho, "T": T, "meta": meta,
                "rho_min": min(rho), "rho_max": max(rho),
                "T_min": min(T), "T_max": max(T),
                "r_axis_cm": [r0, r1], "z_axis_cm": [z0, z1],
            }
            out["init_lines"] = {
                "z": initfield.line_out(fn, 0.0, "z", z0, z1, 400, zt),
                "r": initfield.line_out(fn, zt, "r", r0, r1, 400, zt),
                "note": "细线剖面：z 向取 r=0，r 向取 z=靶中心；单位与初始场一致。",
            }
            nr_f, nz_f, cell, resolves = init_resolution(p)
            fluid_cell = max(r1 - r0, z1 - z0) / (2 ** fl)
            th = target_thickness_cm(p)
            out["derived"]["init_resolution"] = {
                "file_nr": nr_f, "file_nz": nz_f, "file_cell_cm": cell,
                "fluid_cell_cm": fluid_cell, "target_thickness_cm": th,
                "file_resolves_target": resolves,
                "fluid_resolves_target": (th is None) or (fluid_cell <= th / 2.0),
            }
            if th and not resolves:
                out["warnings"].append(
                    "初始场文件分辨率不足以分辨靶厚：单元 %.4g cm > 靶厚的一半 %.4g cm（文件上限 512×512）。"
                    % (cell, th / 2.0))
            if th and fluid_cell > th / 2.0:
                out["warnings"].append(
                    "流体网格单元 %.4g cm 远大于靶厚 %.4g cm：靶在流体网格上不可分辨，"
                    "初始场会被抹平。请提高流体层级、减小计算域或换更厚的靶。"
                    % (fluid_cell, th))
        except Exception as exc:  # preview must never break the UI
            out["warnings"].append("初始场预览失败：%s" % exc)

    # ---- optical depth estimate from published anchors
    rho_list = []
    if kind == "disk":
        L = _num(p.get("disk_thickness_um")) * 1e-4
        rho_list = [("盘", _num(p.get("disk_rho_gcm3"))),
                    ("冕区", _num(p.get("corona_rho_gcm3")))]
    elif kind == "mora":
        L = 2.0 * _num(p.get("mora_R0_um")) * 1e-4
        rho_list = [("中心", _num(p.get("mora_rho0_gcm3")))]
    if rho_list and L > 0:
        rows = []
        anchor_rho = 2e-4
        for label, rho_c in rho_list:
            for a in KAPPA_ANCHORS:
                rows.append({"where": label, "name": a["name"], "kappa_cm2g": a["kappa_cm2g"],
                             "cond": a["cond"], "rho_gcm3": rho_c,
                             "tau": a["kappa_cm2g"] * rho_c * L,
                             "anchor_valid": abs(math.log10(max(rho_c, 1e-30) / anchor_rho)) < 1.0})
        out["derived"]["tau_estimate"] = {
            "L_cm": L, "rows": rows,
            "note": "粗估：τ = κ·ρ·L，κ 取文献锚点值（锚点条件 ρ=2e-4 g/cm³、T_Z=26 eV），"
                    "未考虑温度/电离依赖，也未区分线心与群平均。",
        }
        bad = [r for r in rows if not r["anchor_valid"]]
        if bad:
            out["warnings"].append(
                "τ 粗估中有 %d 行的密度与锚点条件（ρ=2e-4 g/cm³）相差超过一个量级，"
                "这些 τ 数值不可用，只能看量级。" % len(bad))

    # ---- in-band window and group edges (preview only)
    emin = _num(p.get("group_emin_eV"), 10.0)
    emax = _num(p.get("group_emax_eV"), 1000.0)
    G = int(_num(p.get("groups"), 12))
    if G <= 1 and p.get("inband_group"):
        out["errors"].append("带内单独成群需要 groups > 1（求解器会直接报错）。")
    if emin <= 0 or emax <= emin:
        out["errors"].append("群边界非法：需要 0 < 下限 < 上限。")
    else:
        edges = [emin * (emax / emin) ** (i / float(G)) for i in range(G + 1)]
        out["derived"]["groups"] = {
            "edges_eV": edges, "inband": [_num(p.get("inband_lo_eV"), 90.9),
                                          _num(p.get("inband_hi_eV"), 92.8)],
            "note": "预览按对数等距画群边界；实际边界以求解器为准（带内成群由求解器强制）。",
        }

    # ---- opacity source
    if p.get("opacity_source") == "estimated":
        out["warnings"].append("不透明度为自建估算表：结果标注 ESTIMATED，不能当作物理预言。")
    if p.get("opacity_source") in ("estimated", "external") and not p.get("table_path"):
        out["errors"].append("选择了表驱动不透明度，但表文件路径为空。")

    # ---- capabilities of the remote binary (the pre-pulse stage only writes a
    # local init file, it never talks to the solver)
    if caps and stage != "prepulse" and p.get("compat_mode"):
        need = ["fluid_level", "coupling_level", "rte_level", "cfl", "skip_fluid", "t_end",
                "kappa0", "groups", "group_emin", "group_emax", "inband", "inband_group",
                "sigma0", "fc", "radiation_pressure", "px", "ps", "hist_phi", "hist_mu",
                "verbose", "dump"]
        if p.get("opacity_source") != "gray":
            need.append("material_table")
        missing = [k for k in need if not caps.get(k)]
        if missing:
            out["errors"].append("兼容模式下驱动缺少这些键：%s" % ", ".join(missing))
        out["derived"]["capabilities"] = caps
    elif caps and stage != "prepulse":
        need = []
        if kind != "blob":
            need += ["init"]
        if stage == "frozen":
            need += ["freeze_hydro", "freeze_temperature"]
        if preset != "none":
            need += ["units", "A", "Zbar"]
        if kind in ("disk", "mora"):
            need += ["domain_r", "domain_z"]
        if p.get("opacity_source") != "gray":
            need += ["material_table"]
        if p.get("collector_on"):
            need += ["collector"]
        if p.get("laser_on"):
            need += ["laser", "laser_I0_Wcm2", "laser_wavelength_um"]
        missing = [k for k in need if not caps.get(k)]
        if missing:
            out["errors"].append("远端驱动不支持这些键（子任务尚未合入）：%s" % ", ".join(missing))
        out["derived"]["capabilities"] = caps

    if stage != "prepulse":
        try:
            _argv, cmdline, cnotes = build_command(
                p, cfg, "PREVIEW", init_remote="runs/jobs/PREVIEW/init.txt", caps=caps)
            out["command"] = cmdline
            out["notes"] += cnotes
        except Exception as exc:
            out["warnings"].append("命令行生成失败：%s" % exc)
    else:
        out["command"] = None

    if stage == "prepulse":
        out["notes"].append("预脉冲阶段只生成初始状态文件，不提交计算。")
    if remote:
        out["derived"]["remote"] = remote
    return out
