"""Initial (rho, T) fields for the coupled driver.

Writes layout A of coupling/INIT_FIELD_FORMAT.md (2D regular grid).
The physical models here are ESTIMATES for the pre-pulse state; the pre-pulse
droplet deformation itself is not simulated (our fluid is Euler, single
temperature, ideal gas: no free surface, no surface tension, no two-phase EOS).

Every model is a point evaluator, so the same formula serves the 2D grid, the
fine 1D line-outs of the preview and the resolution check.
"""
import math

A_SN = 118.710
K_B = 1.380649e-16
AMU = 1.66053906660e-24
K_PER_EV = 11604.518


# --------------------------------------------------------------- models
def mora_params(R0_um, T0_eV, t_exp_ns, zbar):
    """Isothermal self-similar expansion: R(t) = R0 sqrt(1 + (t/t0)^2), t0 = R0/c_s."""
    R0 = R0_um * 1e-4
    cs = math.sqrt(max((zbar + 1.0) * K_B * T0_eV * K_PER_EV / (A_SN * AMU), 1e-30))
    t = t_exp_ns * 1e-9
    t0 = R0 / cs
    R = R0 * math.sqrt(1.0 + (t / t0) ** 2)
    return {"R_cm": R, "cs_cms": cs, "t0_ns": t0 * 1e9,
            "t_over_t0": (t / t0) if t0 > 0 else 0.0}


def mora_point(mp, rho0, T0, r, z, zt):
    x = 1.0 + (r * r + (z - zt) ** 2) / (mp["R_cm"] ** 2)
    return rho0 * x ** -1.5, T0 * x ** -1.0


def disk_point(dp, r, z, zt):
    Rd, h, w, Lc = dp["Rd_cm"], dp["h_cm"], dp["w_cm"], dp["Lc_cm"]
    sr = 0.5 * (1.0 - math.tanh((r - Rd) / w))
    sz = 0.5 * (1.0 - math.tanh((abs(z - zt) - h) / w))
    s = sr * sz
    d = math.sqrt(max(r - Rd, 0.0) ** 2 + max(abs(z - zt) - h, 0.0) ** 2)
    cor = math.exp(-d / Lc)
    rho = s * dp["rho"] + (1.0 - s) * dp["corona_rho"] * cor
    T = s * dp["T"] + (1.0 - s) * dp["corona_T"]
    return rho, T


def blob_point(bp, r, z):
    inside = (r * r + (z - bp["z0"]) ** 2) <= bp["R"] ** 2
    return (bp["rho"] if inside else bp["rho_cold"],
            bp["T_hot"] if inside else bp["T_cold"])


def disk_params(D_um, thickness_um, rho, T, edge_um,
                corona_rho, corona_T, corona_L_um):
    return {"Rd_cm": 0.5 * D_um * 1e-4, "h_cm": 0.5 * thickness_um * 1e-4,
            "w_cm": max(edge_um * 1e-4, 1e-9), "Lc_cm": max(corona_L_um * 1e-4, 1e-9),
            "rho": rho, "T": T, "corona_rho": corona_rho, "corona_T": corona_T}


def blob_params(R, z0, rho, T_hot, T_cold, rho_cold=None):
    return {"R": R, "z0": z0, "rho": rho, "rho_cold": rho if rho_cold is None else rho_cold,
            "T_hot": T_hot, "T_cold": T_cold}


def make_point_fn(kind, mp=None, dp=None, bp=None):
    if kind == "mora":
        return lambda r, z, zt: mora_point(mp, mp["rho0"], mp["T0"], r, z, zt)
    if kind == "disk":
        return lambda r, z, zt: disk_point(dp, r, z, zt)
    return lambda r, z, zt: blob_point(bp, r, z)


# --------------------------------------------------------------- grids
def grid_field(fn, r0, r1, nr, z0, z1, nz, zt):
    hr = (r1 - r0) / nr
    hz = (z1 - z0) / nz
    rho, T = [], []
    for j in range(nz):
        z = z0 + (j + 0.5) * hz
        for i in range(nr):
            r = r0 + (i + 0.5) * hr
            a, b = fn(r, z, zt)
            rho.append(a)
            T.append(b)
    return rho, T


def line_out(fn, fixed, axis, lo, hi, n, zt):
    """Fine 1D line-out. axis='z': r = fixed; axis='r': z = fixed."""
    xs, rho, T = [], [], []
    for k in range(n):
        x = lo + (hi - lo) * (k + 0.5) / n
        a, b = fn(fixed, x, zt) if axis == "z" else fn(x, fixed, zt)
        xs.append(x)
        rho.append(a)
        T.append(b)
    return {"x": xs, "rho": rho, "T": T}


def write_layout_a(path, r0, r1, nr, z0, z1, nz, rho, T, units="physical", note=""):
    """Layout A of coupling/INIT_FIELD_FORMAT.md: z outer, r inner."""
    lines = []
    if note:
        lines.append("# " + note)
    lines += ["radhydro-init v1", "units " + units, "grid 2d",
              "nr %d nz %d" % (nr, nz),
              "r0 %.10g r1 %.10g" % (r0, r1),
              "z0 %.10g z1 %.10g" % (z0, z1)]
    for k in range(len(rho)):
        lines.append("%.10g %.10g" % (rho[k], T[k]))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return len(rho)


def check_header(text):
    """Minimal validation of an imported init file."""
    first = ""
    for line in text.splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            first = s
            break
    if first != "radhydro-init v1":
        return False, "第一行非注释内容必须是 'radhydro-init v1'，实际为：%r" % first[:60]
    if "units " not in text:
        return False, "缺少 'units <code|physical>' 行"
    return True, "ok"
