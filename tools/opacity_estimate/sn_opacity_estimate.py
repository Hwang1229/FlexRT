#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# ESTIMATED multigroup opacity model of Sn for the LPP-EUV coupling layer.
#
# NOT VALIDATED.  This is a placeholder that carries the right structure and
# the anchors of the literature (see ANCHORS below); it is meant to be
# replaced by a real opacity table (ATOMIC / THERMOS / TOPS) later.  Every
# number it produces is an ESTIMATE.
#
# Output: files in the frozen format of kernel/include/rte/rte_material_table.h
# (mode rhoT, columns kappa_a sigma_s j dj_dT, kirchhoff 1), written in the
# CODE units derived from coupling/units/sn_lpp.cfg, plus a human readable
# table in physical units and a report of the calibration.
#
# Usage:
#   python3 sn_opacity_estimate.py --check-units
#   python3 sn_opacity_estimate.py --out runs/opacity_estimate
# ---------------------------------------------------------------------------
import argparse
import datetime
import math
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Physical constants (cgs unless stated).  CODATA 2018 values.
# ---------------------------------------------------------------------------
C_CGS = 2.99792458e10          # cm / s
H_CGS = 6.62607015e-27         # erg s
KB_CGS = 1.380649e-16          # erg / K
KB_EV = 8.617333262e-5         # eV / K
EV_TO_ERG = 1.602176634e-12    # erg / eV
EV_TO_K = 1.0 / KB_EV          # K / eV  (= 11604.518...)
E_CGS = 4.80320471257e-10      # esu (elementary charge)
M_E = 9.1093837015e-28         # g
N_A = 6.02214076e23            # 1 / mol
A_SN = 118.710                 # g / mol
SIGMA_SB = 5.670374419e-5      # erg cm^-2 s^-1 K^-4  (intensity constant)
SIGMA_T = 6.6524587321e-25     # cm^2, Thomson
RY_EV = 13.605693122994        # eV
A0_CGS = 5.29177210903e-9      # cm, Bohr radius
ALPHA_FS = 7.2973525693e-3     # fine structure constant
HC_EV_NM = 1239.8419843320026  # eV nm

# ---------------------------------------------------------------------------
# ANCHORS (all from docs/research/main-pulse.md; the [R2] ones were checked
# against the full text of Sheil, Colgan et al. 2021 in this session).
# ---------------------------------------------------------------------------
ANCHOR = dict(
    rho_gcm3=2.0e-4,        # [R2] sec. 3: rho = 2e-4 g/cm^3
    zbar=12.6,              # [R2] sec. 3: <Z> = 12.6 (CO2 conditions)
    f12_13=0.80,            # [R2] sec. 4: Sn12+ + Sn13+ ~ 80 % of the ions
    kappa_line=8.3e6,       # [R2] sec. 4: Sn13+ 13.286 nm line, kappa ~ 83e5 cm^2/g
    e_line=1239.8419843320026 / 13.286,   # eV of 13.286 nm (= 93.32 eV)
    kappa_multi=1.0e6,      # [R2] sec. 4: higher-order opacity ~ 10e5 cm^2/g
    share_classic=0.19,     # [R2]: classic dn=0 array = 19 % of the 2 % bw opacity
    share_ground=0.34,      # [R2]: "only 34 % of the opacity arises from the ground opacity"
    share_multi=0.66,       # [R2] abstract: 66 % from multiply-excited states
    share_classic_5_20nm=0.11,   # [R2]: 11 % of the 5-20 nm opacity (not reproducible here)
)

# ---------------------------------------------------------------------------
# ESTIMATED shape parameters (NOT from any source; see the model document).
# ---------------------------------------------------------------------------
Z_IONS = list(range(8, 17))          # charge states of the bound-bound model
E_CLASSIC = {11: 90.17, 12: 91.84, 13: 93.32, 14: 94.29}   # eV, ESTIMATED
E_CLASSIC_FIT = (92.405, 1.384)      # eV, eV per charge: fit of the four above
SIGMA_CLASSIC = 0.35                 # eV
DELTA_MULTI = -0.60                  # eV, multiply-excited shifted to lower energy
SIGMA_MULTI = 1.00                   # eV
E_OTHER = 91.85                      # eV, centre of the in-band window
SIGMA_OTHER = 1.50                   # eV
SIGMA_LINE = 0.01                    # eV, the narrow strong Sn13+ line
ZBAR_TF = 1.4                        # [R9] Thomas-Fermi amplitude, T = T_e
ZBAR_EXP = 0.6                       # [R5]/[R9]: Zbar ~ T^0.6

BAND_LO, BAND_HI = 90.9, 92.8        # eV, 13.5 nm +- 1 % (the code default)

# Kramers free-free prefactor, derived from the constants (see the document):
#   alpha_ff = C_FF Z^2 n_e n_i T^-1/2 nu^-3 g_ff,  T in K, nu in Hz
C_FF = (4.0 * E_CGS ** 6 / (3.0 * M_E * H_CGS * C_CGS)
        * math.sqrt(2.0 * math.pi / (3.0 * KB_CGS * M_E)))
# Kramers bound-free prefactor: sigma_n(nu) = C_BF Z^-2 n^-3 (nu_n/nu)^3
C_BF = (64.0 / (3.0 * math.sqrt(3.0))) * ALPHA_FS * A0_CGS ** 2


# ---------------------------------------------------------------------------
# Units: everything is derived from the four base units of the preset.
# ---------------------------------------------------------------------------
class Units:
    """Code units of coupling/units/sn_lpp.cfg, derived from the base units."""

    def __init__(self, L0_cm, t0_s, rho0_gcm3, T0_eV, convention="intensity"):
        # convention selects the unit of the intensity B = stefan T^4 / pi:
        #   "intensity": I_code = I_phys / (u0 v0).  Then 4 pi kappa B and
        #                kappa int I dOmega are in u0/t0, which is what
        #                MaterialField::net() and the volume source need.
        #   "c1":        I_code = I_phys / (u0 c), i.e. the solver's speed of
        #                light is 1 and int I dOmega IS the energy density.
        # The two differ by exactly c_code.  See the model document.
        self.convention = convention
        self.L0, self.t0, self.rho0, self.T0 = L0_cm, t0_s, rho0_gcm3, T0_eV
        self.v0 = L0_cm / t0_s                       # cm / s
        self.c_code = C_CGS / self.v0                # code speed of light
        self.u0 = rho0_gcm3 * self.v0 ** 2           # erg / cm^3 (energy density)
        self.e0 = self.v0 ** 2                       # erg / g (specific energy)
        self.i0 = self.u0 * self.v0                  # erg / (cm^2 s) (intensity)
        self.j0 = self.u0 / self.t0                  # erg / (cm^3 s) (emission)
        self.K_per_T = EV_TO_K * T0_eV               # K per code temperature unit
        # x = E[eV] / (kb_code * T_code): k_B in eV per code temperature unit
        self.kb_code = KB_EV * self.K_per_T
        # the radiation energy density constant a = 4 sigma / c, code units
        self.a_code = 4.0 * SIGMA_SB / C_CGS * self.K_per_T ** 4 / self.u0
        # B = stefan T^4 / pi is an INTENSITY: sigma_SB converted to code units
        self.stefan_intensity = SIGMA_SB * self.K_per_T ** 4 / self.i0
        self.stefan_c1 = self.a_code / 4.0
        self.stefan_code = (self.stefan_intensity if convention == "intensity"
                            else self.stefan_c1)
        # specific gas constant per (Zbar + 1), code units
        self.R_code_per_zbar = KB_CGS / (A_SN * 1.66053906660e-24) * self.K_per_T / self.e0
        self.opacity_to_code = L0_cm                 # cm^-1 -> 1/L0

    @staticmethod
    def from_cfg(path, convention="intensity"):
        vals = {}
        with open(path) as f:
            for line in f:
                line = line.split("#")[0].strip()
                if "=" not in line:
                    continue
                k, v = line.split("=", 1)
                try:
                    vals[k.strip()] = float(v.strip())
                except ValueError:
                    pass
        need = ["L0_cm", "t0_s", "rho0_gcm3", "T0_eV"]
        missing = [k for k in need if k not in vals]
        if missing:
            raise SystemExit("unit preset %s lacks %s" % (path, ", ".join(missing)))
        return Units(vals["L0_cm"], vals["t0_s"], vals["rho0_gcm3"], vals["T0_eV"],
                     convention=convention)

    def report(self):
        return [
            ("L0_cm", self.L0, "cm"),
            ("t0_s", self.t0, "s"),
            ("rho0_gcm3", self.rho0, "g/cm^3"),
            ("T0_eV", self.T0, "eV"),
            ("v0", self.v0, "cm/s"),
            ("c_code", self.c_code, "code"),
            ("u0 (energy density)", self.u0, "erg/cm^3"),
            ("e0 (specific energy)", self.e0, "erg/g"),
            ("i0 (intensity)", self.i0, "erg/(cm^2 s sr)"),
            ("j0 (emission)", self.j0, "erg/(cm^3 s sr)"),
            ("K_per_T", self.K_per_T, "K per code T"),
            ("kb_code (group_kb)", self.kb_code, "eV per code T"),
            ("stefan_code (intensity conv.)", self.stefan_intensity, "code"),
            ("stefan_code (c = 1 conv.)", self.stefan_c1, "code"),
            ("a_code (energy density)", self.a_code, "code"),
            ("check: intensity = a_code*c_code/4",
             self.a_code * self.c_code / 4.0, "code"),
            ("R_code per (Zbar+1)", self.R_code_per_zbar, "code"),
            ("opacity: kappa_code = kappa[cm^-1]*L0", self.opacity_to_code, "cm"),
        ]

    def as_dict(self):
        return {
            "c_code": self.c_code, "u0": self.u0, "e0": self.e0,
            "i0": self.i0, "j0": self.j0, "kb_code": self.kb_code,
            "stefan_code": self.stefan_code, "a_code": self.a_code,
            "R_code_per_zbar": self.R_code_per_zbar,
            "v0": self.v0, "L0_cm": self.L0, "t0_s": self.t0,
            "rho0_gcm3": self.rho0, "T0_eV": self.T0, "K_per_T": self.K_per_T,
        }


def compare_derived(units, path):
    """Compare the derived constants with a sn_lpp.derived file, if it exists."""
    if not os.path.exists(path):
        print("  sn_lpp.derived: NOT FOUND at %s" % path)
        print("  (the derived file is written by another sub task; nothing to compare)")
        return None
    theirs = {}
    with open(path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            try:
                theirs[k.strip().lower()] = float(v.strip())
            except ValueError:
                pass
    mine = {k.lower(): v for k, v in units.as_dict().items()}
    # key -> our (lower-case) constant name; unknown keys stay unmatched
    aliases = {"c": "c_code", "c_light": "c_code", "stefan": "stefan_code",
               "kb": "kb_code", "group_kb": "kb_code", "u": "u0", "e": "e0",
               "r_code": "r_code_per_zbar", "gas_constant": "r_code_per_zbar",
               "gas_constant_code_sn_zbar0": "r_code_per_zbar",
               "a_sb": "a_code", "a": "a_code",
               "u0_erg_cm3": "u0", "e0_erg_g": "e0", "v0_cm_s": "v0",
               "i0_erg_cm2_s": "i0", "j0_erg_cm3_s": "j0",
               "t0_ev": "t0_ev", "t0_k": "k_per_t", "k_per_t": "k_per_t",
               "k_per_ev": "k_per_t",
               "kb_code_ev_per_t": "kb_code", "group_kb_ev_per_t": "kb_code",
               "r_code_per_zbar_": "r_code_per_zbar",
               "a_code_erg_cm3": "a_code"}
    aliases = {k: v.lower() for k, v in aliases.items()}
    rows, worst = [], 0.0
    for k, v in sorted(theirs.items()):
        key = aliases.get(k, k)
        if key not in mine:
            rows.append((k, v, None, None))
            continue
        rel = abs(mine[key] - v) / abs(v) if v != 0 else abs(mine[key] - v)
        worst = max(worst, rel)
        rows.append((k, v, mine[key], rel))
    for k, v, m, rel in rows:
        if m is None:
            print("  %-18s file %-14.6e  OURS: (no such constant)" % (k, v))
        else:
            flag = "  <-- DIFFERS" if rel > 1e-9 else ""
            print("  %-18s file %-14.6e  ours %-14.6e  rel %8.2e%s" % (k, v, m, rel, flag))
    print("  worst relative difference: %.3e" % worst)
    # The one difference we expect on purpose: the two intensity conventions.
    theirs_r = {aliases.get(k, k): v for k, v in theirs.items()}
    if "stefan_code" in theirs_r and theirs_r["stefan_code"] != 0:
        ratio = mine["stefan_code"] / theirs_r["stefan_code"]
        if abs(ratio - units.c_code) < 1e-6 * units.c_code:
            print("  NOTE: stefan_code differs by exactly c_code = %.6f." % units.c_code)
            print("        The file uses the c = 1 convention; this run uses '%s'."
                  % units.convention)
            print("        Table j / dj_dT and the solver's stefan= argument MUST")
            print("        use the same convention, or the emission is off by c_code.")
        elif abs(ratio * units.c_code - 1.0) < 1e-6:
            print("  NOTE: stefan_code differs by exactly 1/c_code (c_code = %.6f)."
                  % units.c_code)
            print("        The file uses the intensity convention; this run uses '%s'."
                  % units.convention)
    return worst


# ---------------------------------------------------------------------------
# The C++ Planck quadrature, replicated verbatim (rte_material_grid.h), so that
# the j column of the table is exactly kappa_a * B_g of the solver.
# ---------------------------------------------------------------------------
GL8_X = [0.019855071751231884, 0.10166676129318663, 0.2372337950418355,
         0.4082826787521751, 0.5917173212478249, 0.7627662049581645,
         0.8983332387068134, 0.9801449282487681]
GL8_W = [0.05061426814518813, 0.11119051722668723, 0.15685332293894364,
         0.181341891689181, 0.181341891689181, 0.15685332293894364,
         0.11119051722668723, 0.05061426814518813]
T_MIN_CPP = 1e-30


def planck_shape_integrals(Ea, Eb, T, x_ref, group_kb, T_min=T_MIN_CPP):
    """G = int b dx, H = int (x/T) b / (1 - exp(-x)) dx of GrayModel."""
    G = 0.0
    H = 0.0
    t = max(T, T_min)
    if not (Ea > 0.0) or not (Eb > Ea) or not (t > 0.0) or not (group_kb > 0.0):
        return None
    xl = Ea / (group_kb * t)
    xh = Eb / (group_kb * t)
    if not (xl > 0.0) or not math.isfinite(xh):
        return None
    ul, uh = math.log(xl), math.log(xh)
    nsub = 16
    for s in range(nsub):
        ua = ul + (uh - ul) * (s / nsub)
        ub = ul + (uh - ul) * ((s + 1) / nsub)
        for q in range(8):
            u = ua + (ub - ua) * GL8_X[q]
            x = math.exp(u)
            if not (x > 0.0) or not math.isfinite(x):
                continue
            den = -math.expm1(-x)
            if not (den > 0.0):
                continue
            lg = 3.0 * math.log(x) - (x - x_ref) - math.log(den)
            if lg > 700.0:
                return None
            if lg < -700.0:
                continue
            w = (ub - ua) * GL8_W[q]
            G += w * math.exp(lg + math.log(x))
            lh = lg + 2.0 * math.log(x) - math.log(t) - math.log(den)
            if lh > 700.0:
                return None
            if lh > -700.0:
                H += w * math.exp(lh)
    if not (math.isfinite(G) and math.isfinite(H)):
        return None
    return G, H


def planck_weights(edges, T, group_kb, T_min=T_MIN_CPP):
    """w[g] and dw[g]/dT exactly as GrayModel::planck_group_weights."""
    G = len(edges) - 1
    w = np.zeros(G)
    dw = np.zeros(G)
    if G == 1:
        w[0] = 1.0
        return w, dw
    t = max(T, T_min)
    xref = edges[0] / (group_kb * t)
    Gi = np.zeros(G)
    Hi = np.zeros(G)
    S = Sh = 0.0
    ok = True
    for g in range(G):
        r = planck_shape_integrals(edges[g], edges[g + 1], t, xref, group_kb, T_min)
        if r is None:
            ok = False
            break
        Gi[g], Hi[g] = r
        S += Gi[g]
        Sh += Hi[g]
    if (not ok) or not (S > 0.0) or not math.isfinite(S) or not math.isfinite(Sh):
        tot = 0.0
        for g in range(G):
            e0, e1 = edges[g], edges[g + 1]
            w[g] = e1 ** 3 - e0 ** 3
            tot += w[g]
        w /= tot
        return w, dw            # dw = 0: the Rayleigh-Jeans fallback
    for g in range(G):
        w[g] = Gi[g] / S
        dw[g] = (Hi[g] * S - Gi[g] * Sh) / (S * S)
    return w, dw


def planck_group(edges, g, T, stefan, group_kb, T_min=T_MIN_CPP):
    """B_g(T) = w_g stefan T^4 / pi, per unit solid angle."""
    t = max(T, T_min)
    Bt = stefan * t ** 4 / math.pi
    if len(edges) - 1 == 1:
        return Bt
    w, _ = planck_weights(edges, t, group_kb, T_min)
    return w[g] * Bt


def dplanck_group(edges, g, T, stefan, group_kb, T_min=T_MIN_CPP):
    """dB_g/dT of GrayModel::dplanck_group."""
    t = max(T, T_min)
    if len(edges) - 1 == 1:
        return 4.0 * stefan * t ** 3 / math.pi
    w, dw = planck_weights(edges, t, group_kb, T_min)
    return dw[g] * stefan * t ** 4 / math.pi + w[g] * 4.0 * stefan * t ** 3 / math.pi


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
def zbar_of_T(T_eV, form="tf"):
    """Zbar(T).  'tf': 1.4 T^0.6 [R9] with T = T_e; 'anchor': 12.6 at T_Z = 26 eV."""
    amp = ZBAR_TF if form == "tf" else ANCHOR["zbar"] / 26.0 ** ZBAR_EXP
    return np.clip(amp * np.asarray(T_eV, dtype=float) ** ZBAR_EXP, 0.0, 50.0)


def T_of_zbar(zbar, form="tf"):
    amp = ZBAR_TF if form == "tf" else ANCHOR["zbar"] / 26.0 ** ZBAR_EXP
    return (zbar / amp) ** (1.0 / ZBAR_EXP)


def ion_fractions(zbar, sigma):
    """Discrete Gaussian charge state distribution, normalized over Z = 0..50."""
    Z = np.arange(0, 51, dtype=float)
    f = np.exp(-0.5 * ((Z - zbar) / sigma) ** 2)
    return f / f.sum()


def calibrate_sigma_z():
    """sigma_Z such that f12 + f13 = 0.80 at the anchor Zbar = 12.6."""
    lo, hi = 0.3, 3.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f = ion_fractions(ANCHOR["zbar"], mid)
        if f[12] + f[13] > ANCHOR["f12_13"]:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def classic_center(Z):
    if Z in E_CLASSIC:
        return E_CLASSIC[Z]
    c0, c1 = E_CLASSIC_FIT
    return c0 + c1 * (Z - 12.5)


def multi_center(Z):
    return classic_center(Z) + DELTA_MULTI


def gauss(E, E0, sigma):
    return np.exp(-0.5 * ((np.asarray(E) - E0) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))


def gauss_cdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x) / math.sqrt(2.0)))


def inband_fraction_of(E0, sigma, lo=BAND_LO, hi=BAND_HI):
    return float(gauss_cdf((hi - E0) / sigma) - gauss_cdf((lo - E0) / sigma))


class Model:
    """The calibrated estimate.  All opacities are mass opacities in cm^2/g."""

    def __init__(self, zbar_form="tf", scattering="thomson", fb_scale=1.0,
                 continuum=True, kb_eff=1.0):
        # kb_eff: k_B in eV per eV of temperature, i.e. kb_code / T0 of the unit
        # preset (1.0 for sn_lpp.cfg).  E is in eV and T in eV here, so the
        # Planck exponent is x = E / (kb_eff * T).
        self.kb_eff = kb_eff
        self.zbar_form = zbar_form
        self.scattering = scattering
        self.fb_scale = fb_scale
        self.continuum = continuum
        self.sigma_z = calibrate_sigma_z()
        self.T_anchor = float(T_of_zbar(ANCHOR["zbar"], zbar_form))
        self.f_anchor = ion_fractions(ANCHOR["zbar"], self.sigma_z)
        self._calibrate()

    # ---- the calibration -------------------------------------------------
    def _calibrate(self):
        f = self.f_anchor
        E = np.linspace(85.0, 100.0, 6001)
        # multiply-excited component: peak (at lambda > 13.5 nm) = 1.0e6
        shape_m = sum(f[Z] * gauss(E, multi_center(Z), SIGMA_MULTI) for Z in Z_IONS)
        sel = E <= 1239.8419843320026 / 13.5          # lambda > 13.5 nm
        self.A_multi = ANCHOR["kappa_multi"] / shape_m[sel].max()
        I_multi = self.A_multi * sum(f[Z] * inband_fraction_of(multi_center(Z), SIGMA_MULTI)
                                     for Z in Z_IONS)
        I_lines = I_multi / ANCHOR["share_multi"]
        I_classic = ANCHOR["share_classic"] * I_lines
        I_other = (ANCHOR["share_ground"] - ANCHOR["share_classic"]) * I_lines
        # the narrow strong Sn13+ line (its in-band weight is ~0)
        self.A_line = (ANCHOR["kappa_line"] * SIGMA_LINE * math.sqrt(2.0 * math.pi)
                       / f[13])
        I_line_inband = self.A_line * f[13] * inband_fraction_of(ANCHOR["e_line"], SIGMA_LINE)
        self.A_classic = (I_classic - I_line_inband) / sum(
            f[Z] * inband_fraction_of(classic_center(Z), SIGMA_CLASSIC) for Z in Z_IONS)
        # the "other ground" component belongs to the modelled ions as well
        self.F_anchor = float(sum(f[Z] for Z in Z_IONS))
        self.A_other = I_other / (self.F_anchor * inband_fraction_of(E_OTHER, SIGMA_OTHER))
        self.I_lines = I_lines
        self.I_multi = I_multi
        self.I_classic = I_classic
        self.I_other = I_other

    # ---- the spectrum ----------------------------------------------------
    def kappa_bb(self, E, zbar, variant, with_line=True):
        """Bound-bound mass opacity [cm^2/g] at photon energies E [eV].

        with_line = False drops the narrow Sn13+ line (sigma = 0.01 eV): the
        group average integrates that line analytically, because the
        quadrature of a group cannot resolve it (it overestimates it by 2.5)."""
        E = np.asarray(E, dtype=float)
        f = ion_fractions(zbar, self.sigma_z)
        out = np.zeros_like(E)
        for Z in Z_IONS:
            if f[Z] <= 0.0:
                continue
            out += f[Z] * self.A_classic * gauss(E, classic_center(Z), SIGMA_CLASSIC)
            if Z == 13 and with_line:
                out += f[13] * self.A_line * gauss(E, ANCHOR["e_line"], SIGMA_LINE)
        # the other ground-state transitions of the modelled ions: weighted by
        # the total fraction of those ions, so that it vanishes with them
        out += float(sum(f[Z] for Z in Z_IONS)) * self.A_other * gauss(E, E_OTHER, SIGMA_OTHER)
        if variant == "B":
            for Z in Z_IONS:
                if f[Z] > 0.0:
                    out += f[Z] * self.A_multi * gauss(E, multi_center(Z), SIGMA_MULTI)
        return out

    def kappa_ff(self, E, rho, T_eV, zbar):
        """Kramers free-free (g_ff = 1), mass opacity [cm^2/g]."""
        E = np.asarray(E, dtype=float)
        n_i = rho * N_A / A_SN
        n_e = zbar * n_i
        nu = E * EV_TO_ERG / H_CGS
        return C_FF * zbar ** 2 * n_e * n_i / (rho * (T_eV * EV_TO_K) ** 0.5 * nu ** 3)

    def shells(self, zbar):
        """Crude shell structure: occupancies and Kramers thresholds."""
        zb = 50.0 - zbar
        caps = [(1, 2.0), (2, 8.0), (3, 18.0), (4, 18.0), (5, 8.0)]
        occ, left = [], zb
        for n, cap in caps:
            take = min(cap, max(left, 0.0))
            occ.append((n, take))
            left -= take
        n_v = 1
        for n, o in occ:
            if o > 0.0:
                n_v = n
        out = []
        for n, o in occ:
            if o <= 0.0:
                continue
            z_eff = (zbar + 1.0) * n_v / n
            chi = RY_EV * z_eff ** 2 / n ** 2
            sigma_thr = C_BF * z_eff ** -2 * n ** -3
            out.append((n, o, z_eff, chi, sigma_thr))
        return out

    def kappa_fb(self, E, rho, T_eV, zbar):
        """Kramers bound-free (crude thresholds), mass opacity [cm^2/g]."""
        E = np.asarray(E, dtype=float)
        out = np.zeros_like(E)
        for n, o, z_eff, chi, sigma_thr in self.shells(zbar):
            mask = E >= chi
            if not mask.any():
                continue
            out[mask] += o * (N_A / A_SN) * sigma_thr * (chi / E[mask]) ** 3
        return out * self.fb_scale

    def kappa_cont(self, E, rho, T_eV, zbar):
        if not self.continuum:
            return np.zeros_like(np.asarray(E, dtype=float))
        return self.kappa_ff(E, rho, T_eV, zbar) + self.kappa_fb(E, rho, T_eV, zbar)

    def kappa_total(self, E, rho, T_eV, variant):
        zbar = float(zbar_of_T(T_eV, self.zbar_form))
        return self.kappa_bb(E, zbar, variant) + self.kappa_cont(E, rho, T_eV, zbar)

    def kappa_scatter(self, zbar):
        """Thomson scattering, mass opacity [cm^2/g]."""
        if self.scattering == "zero":
            return 0.0
        return SIGMA_T * zbar * N_A / A_SN

    # ---- group averages --------------------------------------------------
    def group_average(self, edges, rho, T_eV, variant, nsub=64):
        """Planck weighted group averages of the mass opacity [cm^2/g]."""
        zbar = float(zbar_of_T(T_eV, self.zbar_form))
        G = len(edges) - 1
        out = np.zeros(G)
        xg = np.array(GL8_X)
        wg = np.array(GL8_W)
        for g in range(G):
            ea, eb = edges[g], edges[g + 1]
            ul, uh = math.log(ea), math.log(eb)
            ua = ul + (uh - ul) * (np.arange(nsub) / nsub)
            ub = ul + (uh - ul) * ((np.arange(nsub) + 1) / nsub)
            u = (ua[:, None] + (ub - ua)[:, None] * xg[None, :]).ravel()
            wq = ((ub - ua)[:, None] * wg[None, :]).ravel()
            E = np.exp(u)
            x = E / (self.kb_eff * T_eV)
            xa = ea / (self.kb_eff * T_eV)   # scale by exp(xa): no underflow in the Wien tail
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                b = np.exp(3.0 * np.log(E) - (x - xa) - np.log(-np.expm1(-x)))
            dE = E * wq                       # dE = E du
            num = np.sum(self.kappa_bb(E, zbar, variant, with_line=False) * b * dE)
            # the narrow line is not resolved by the quadrature: analytic
            num += self._line_group_num(edges, g, zbar, T_eV, xa)
            if self.continuum:
                # free-free is smooth: quadrature; free-bound has steps at the
                # edges and is integrated analytically (see _fb_group_num)
                num += np.sum(self.kappa_ff(E, rho, T_eV, zbar) * b * dE)
                num += self._fb_group_num(edges, g, zbar, T_eV, xa)
            den = np.sum(b * dE)
            out[g] = num / den
        return out

    def _fb_group_num(self, edges, g, zbar, T_eV, xa):
        """int_g kappa_fb b dE, analytic.

        With b = E^3 / (exp(E/kT) - 1) the Kramers integrand
        sigma_thr (chi/E)^3 b = sigma_thr chi^3 / (exp(E/kT) - 1), whose
        integral is chi^3 kT [ln(1 - exp(-E/kT))] between the limits.  The
        result is scaled by exp(xa) like the rest of the group."""
        ea, eb = edges[g], edges[g + 1]
        kT = self.kb_eff * T_eV
        total = 0.0
        for n, o, z_eff, chi, sigma_thr in self.shells(zbar):
            if eb <= chi:
                continue
            lo = max(ea, chi)
            u1, u2 = lo / kT, eb / kT
            if u1 > 30.0:
                # ln(1-e^-u2) - ln(1-e^-u1) = log1p(p (1 - e^-(u2-u1)) / (1 - p))
                # with p = e^-u1: the direct form cancels catastrophically
                p = math.exp(-u1)
                if p <= 0.0:
                    continue
                d = math.log1p(p * (1.0 - math.exp(-(u2 - u1))) / (1.0 - p))
            else:
                a1 = -math.expm1(-u1)
                a2 = -math.expm1(-u2)
                if a1 <= 0.0 or a2 <= 0.0:
                    continue
                d = math.log(a2) - math.log(a1)
            if d <= 0.0:
                continue
            c = o * (N_A / A_SN) * sigma_thr * self.fb_scale
            arg = xa + math.log(c) + 3.0 * math.log(chi) + math.log(kT) + math.log(d)
            if arg > 700.0:
                raise RuntimeError("the free-bound group integral overflows")
            if arg > -700.0:
                total += math.exp(arg)
        return total

    def _line_group_num(self, edges, g, zbar, T_eV, xa):
        """int_g A_line f13 phi(E) b(E) dE with b taken at the line centre.

        The line (sigma = 0.01 eV) is far narrower than the quadrature of a
        group, so its contribution is integrated analytically: the Gaussian
        is replaced by its weight inside the group and b by its value at the
        line centre.  b is scaled by exp(xa) like the rest of the group."""
        f = ion_fractions(zbar, self.sigma_z)
        if f[13] <= 0.0:
            return 0.0
        e0 = ANCHOR["e_line"]
        frac = inband_fraction_of(e0, SIGMA_LINE, edges[g], edges[g + 1])
        if frac <= 0.0:
            return 0.0
        x0 = e0 / (self.kb_eff * T_eV)
        b0 = math.exp(3.0 * math.log(e0) - (x0 - xa) - math.log(-math.expm1(-x0)))
        return self.A_line * f[13] * frac * b0


# ---------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------
def make_edges(emin, emax, n_below, n_above, band_groups, band_lo, band_hi):
    below = [emin * (band_lo / emin) ** (i / n_below) for i in range(n_below)]
    band = [band_lo + (band_hi - band_lo) * i / band_groups for i in range(band_groups)]
    above = [band_hi * (emax / band_hi) ** (i / n_above) for i in range(n_above + 1)]
    return below + band + above


def header_lines(args, variant, units, model, edges, date, cmd):
    return [
        "# ==================================================================",
        "# ESTIMATED Sn multigroup opacity table -- NOT VALIDATED, DO NOT USE",
        "# FOR QUANTITATIVE PREDICTIONS.  It is a placeholder that carries the",
        "# structure and the literature anchors; replace it by a real table",
        "# (ATOMIC / THERMOS / TOPS) when one is available.",
        "# variant      : %s" % ("A = ground (single excitation) only" if variant == "A"
                                else "B = ground + multiply-excited states"),
        "# anchors      : [R2] Sheil, Colgan et al. 2021 (J. Phys. B 54 035002):",
        "#                Sn13+ 13.286 nm line kappa ~ 8.3e6 cm^2/g; higher-order",
        "#                opacity ~ 1.0e6 cm^2/g; 19 %% classic dn=0 array,",
        "#                34 % ground opacity, 66 % multiply-excited;",
        "#                <Z> = 12.6, Sn12+ + Sn13+ ~ 80 % of the ions;",
        "#                rho = 2e-4 g/cm^3.  [R9] Zbar = 1.4 T^0.6 (T = T_e).",
        "# scattering   : %s" % args.scattering,
        "# validity     : the bound-bound model covers Sn8+ .. Sn16+ only, i.e.",
        "#                Zbar 8-16 <-> T 18.3-58.0 eV.  Outside that window the",
        "#                bound-bound opacity collapses to ~0: DO NOT USE.",
        "#                The out-of-band opacity (E > ~100 eV) is not usable.",
        "# group edges  : %s" % " ".join("%.6f" % e for e in edges),
        "# generated    : %s" % date,
        "# command      : %s" % cmd,
        "# units        : rho, T in the code units of coupling/units/sn_lpp.cfg;",
        "#                kappa_a, sigma_s in 1/L0; j in u0/t0 per sr; dj_dT in",
        "#                (u0/t0)/T0.  The spectral shape (stefan, group_kb) is",
        "#                NOT part of the file format: pass stefan=%.17g" % units.stefan_code,
        "#                group_kb=%.17g c_light=%.17g on the command line." % (
                    units.kb_code, units.c_code),
        "# ==================================================================",
    ]


def write_code_table(path, args, variant, units, model, edges, rho_nodes, T_nodes,
                     date, cmd):
    lines = header_lines(args, variant, units, model, edges, date, cmd)
    lines.append("groups %d" % (len(edges) - 1))
    lines.append("edges " + " ".join("%.17g" % e for e in edges))
    lines.append("columns kappa_a sigma_s j dj_dT")
    lines.append("kirchhoff 1")
    lines.append("mode rhoT")
    lines.append("rho_grid %.17g %.17g %d" % (rho_nodes[0] / units.rho0,
                                             rho_nodes[-1] / units.rho0, len(rho_nodes)))
    lines.append("T_grid %.17g %.17g %d" % (T_nodes[0] / units.T0,
                                           T_nodes[-1] / units.T0, len(T_nodes)))
    phys = []
    for rho in rho_nodes:
        for T in T_nodes:
            zbar = float(zbar_of_T(T, model.zbar_form))
            kg = model.group_average(edges, rho, T, variant)
            ks = model.kappa_scatter(zbar)
            for g in range(len(edges) - 1):
                T_code = T / units.T0
                Bg = planck_group(edges, g, T_code, units.stefan_code, units.kb_code)
                dBg = dplanck_group(edges, g, T_code, units.stefan_code, units.kb_code)
                ka_code = kg[g] * rho * units.opacity_to_code      # cm^-1 -> code
                ss_code = ks * rho * units.opacity_to_code
                j_code = ka_code * Bg
                dj_code = ka_code * dBg
                lines.append("%.17g %.17g %.17g %.17g" % (ka_code, ss_code, j_code, dj_code))
                phys.append((rho, T, g, kg[g], ks, ka_code, ss_code, j_code, dj_code, zbar))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return phys


def write_physical_table(path, args, variant, units, model, edges, phys, date, cmd):
    out = ["# ESTIMATED Sn multigroup opacity, PHYSICAL units, for human reading only.",
           "# NOT VALIDATED.  variant %s.  generated %s" % (variant, date),
           "# command: %s" % cmd,
           "# columns: rho[g/cm^3] T[eV] g E_lo[eV] E_hi[eV] kappa_a[cm^2/g] "
           "alpha_a[cm^-1] sigma_s[cm^2/g] j[erg/cm^3/s/sr] dj_dT[erg/cm^3/s/sr/eV] Zbar"]
    for rho, T, g, kg, ks, ka_code, ss_code, j_code, dj_code, zbar in phys:
        out.append("%.6e %.6e %d %.6f %.6f %.6e %.6e %.6e %.6e %.6e %.4f" % (
            rho, T, g, edges[g], edges[g + 1], kg, kg * rho, ks,
            j_code * units.j0, dj_code * units.j0 * units.T0, zbar))
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="ESTIMATED Sn multigroup opacity table")
    ap.add_argument("--out", default="runs/opacity_estimate")
    ap.add_argument("--variant", default="both", choices=["A", "B", "both"])
    ap.add_argument("--units-cfg", default=None)
    ap.add_argument("--derived", default=None)
    ap.add_argument("--nrho", type=int, default=17)
    ap.add_argument("--nT", type=int, default=25)
    ap.add_argument("--rho-lo", type=float, default=1e-5)
    ap.add_argument("--rho-hi", type=float, default=10.0)
    ap.add_argument("--T-lo", type=float, default=1.0)
    ap.add_argument("--T-hi", type=float, default=200.0)
    ap.add_argument("--emin", type=float, default=5.0)
    ap.add_argument("--emax", type=float, default=1000.0)
    ap.add_argument("--n-below", type=int, default=6)
    ap.add_argument("--n-above", type=int, default=6)
    ap.add_argument("--band-groups", type=int, default=4)
    ap.add_argument("--band-lo", type=float, default=BAND_LO)
    ap.add_argument("--band-hi", type=float, default=BAND_HI)
    ap.add_argument("--zbar-form", default="tf", choices=["tf", "anchor"])
    ap.add_argument("--scattering", default="thomson", choices=["thomson", "zero"])
    ap.add_argument("--fb-scale", type=float, default=1.0)
    ap.add_argument("--no-continuum", action="store_true")
    ap.add_argument("--check-units", action="store_true")
    ap.add_argument("--stefan-convention", default="intensity", choices=["intensity", "c1"])
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    cfg = args.units_cfg or os.path.join(here, "..", "..", "coupling", "units", "sn_lpp.cfg")
    units = Units.from_cfg(os.path.abspath(cfg), convention=args.stefan_convention)

    if args.check_units:
        print("derived code units from %s" % os.path.abspath(cfg))
        for name, val, unit in units.report():
            print("  %-34s %-22.10e %s" % (name, val, unit))
        print("  NOTE 1: the preset comment writes 'stefan_code' from a_SB/u0; that")
        print("          quantity is the radiation ENERGY DENSITY constant a_code.")
        print("  NOTE 2: the intensity unit has two conventions that differ by c_code:")
        print("          intensity:  I_code = I_phys/(u0 v0)  -> stefan = %.6e"
              % units.stefan_intensity)
        print("          c = 1:      I_code = I_phys/(u0 c)   -> stefan = %.6e"
              % units.stefan_c1)
        print("          this run uses '%s'." % args.stefan_convention)
        print("          With the intensity convention 4 pi kappa B and")
        print("          kappa int I dOmega are in u0/t0, which is what")
        print("          MaterialField::net() and the volume source need; with")
        print("          the c = 1 convention int I dOmega is the energy density.")
        print("          sn_lpp.derived uses one of them: see the comparison below.")
        print("comparison with sn_lpp.derived:")
        derived = args.derived or os.path.join(os.path.dirname(os.path.abspath(cfg)),
                                               "sn_lpp.derived")
        compare_derived(units, derived)
        return 0

    os.makedirs(args.out, exist_ok=True)
    model = Model(zbar_form=args.zbar_form, scattering=args.scattering,
                  fb_scale=args.fb_scale, continuum=not args.no_continuum,
                  kb_eff=units.kb_code / units.T0)
    edges = make_edges(args.emin, args.emax, args.n_below, args.n_above,
                       args.band_groups, args.band_lo, args.band_hi)
    rho_nodes = [args.rho_lo * (args.rho_hi / args.rho_lo) ** (i / (args.nrho - 1))
                 for i in range(args.nrho)]
    T_nodes = [args.T_lo * (args.T_hi / args.T_lo) ** (i / (args.nT - 1))
               for i in range(args.nT)]
    date = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cmd = "python3 " + " ".join(sys.argv)
    variants = ["A", "B"] if args.variant == "both" else [args.variant]

    report = []
    report.append("ESTIMATED Sn opacity model -- calibration report (NOT VALIDATED)")
    report.append("generated %s" % date)
    report.append("command   %s" % cmd)
    report.append("")
    report.append("derived code units (from %s):" % os.path.abspath(cfg))
    for name, val, unit in units.report():
        report.append("  %-34s %-22.10e %s" % (name, val, unit))
    report.append("")
    report.append("anchor state: rho = %.3e g/cm^3, <Z> = %.2f, T(T_e form) = %.2f eV"
                  % (ANCHOR["rho_gcm3"], ANCHOR["zbar"], model.T_anchor))
    report.append("sigma_Z calibrated to f12 + f13 = %.2f: sigma_Z = %.4f"
                  % (ANCHOR["f12_13"], model.sigma_z))
    fa = model.f_anchor
    report.append("ion fractions at the anchor: f11=%.4f f12=%.4f f13=%.4f f14=%.4f "
                  "(f12+f13 = %.4f)" % (fa[11], fa[12], fa[13], fa[14], fa[12] + fa[13]))
    report.append("")
    report.append("calibrated strengths (cm^2/g per unit ion fraction, eV integrated):")
    report.append("  A_classic (broad dn=0 array)  = %.4e" % model.A_classic)
    report.append("  A_line   (Sn13+ 13.286 nm)     = %.4e  (sigma_line = %.3f eV)"
                  % (model.A_line, SIGMA_LINE))
    report.append("  A_other  (other ground)        = %.4e" % model.A_other)
    report.append("  A_multi  (multiply-excited)     = %.4e" % model.A_multi)
    report.append("in-band opacity integrals at the anchor [cm^2/g eV]:")
    report.append("  classic %.4e (%.1f %%)  other-ground %.4e (%.1f %%)  "
                  "multiply-excited %.4e (%.1f %%)  line total %.4e"
                  % (model.I_classic, 100 * model.I_classic / model.I_lines,
                     model.I_other, 100 * model.I_other / model.I_lines,
                     model.I_multi, 100 * model.I_multi / model.I_lines, model.I_lines))
    report.append("")
    report.append("anchor reproduction (model value at the anchor state):")
    E = np.linspace(85.0, 100.0, 30001)
    zb = ANCHOR["zbar"]
    kb = model.kappa_bb(E, zb, "B")
    kline = model.f_anchor[13] * model.A_line * float(gauss(np.array([ANCHOR["e_line"]]),
                                                           ANCHOR["e_line"], SIGMA_LINE)[0])
    report.append("  Sn13+ 13.286 nm line alone : %.3e cm^2/g   [anchor %.3e]"
                  % (kline, ANCHOR["kappa_line"]))
    report.append("  total kappa_bb at that energy (line + arrays + other): %.3e cm^2/g"
                  % float(np.interp(ANCHOR["e_line"], E, kb)))
    # the in-band group average opacity and the optical thickness it implies
    kband_A = model.group_average(edges, ANCHOR["rho_gcm3"], model.T_anchor, "A")
    kband_B = model.group_average(edges, ANCHOR["rho_gcm3"], model.T_anchor, "B")
    ib = [g for g in range(len(edges) - 1)
          if edges[g] >= BAND_LO - 1e-9 and edges[g + 1] <= BAND_HI + 1e-9]
    # the relative Planck weights of the in-band groups (T in eV: group_kb = 1)
    wib = [planck_group(edges, g, model.T_anchor, 1.0, model.kb_eff) for g in ib]
    wsum = sum(wib)
    avgA = sum(kband_A[g] * w for g, w in zip(ib, wib)) / wsum
    avgB = sum(kband_B[g] * w for g, w in zip(ib, wib)) / wsum
    report.append("  in-band Planck mean opacity: A = %.3e, B = %.3e cm^2/g, B/A = %.3f"
                  % (avgA, avgB, avgB / avgA))
    report.append("  -> in-band group average tau over 20 um at rho = 2e-4 g/cm^3:"
                  " A = %.2f, B = %.2f  (cf. the group averaged tau ~ 0.4 of [R9])"
                  % (avgA * ANCHOR["rho_gcm3"] * 2.0e-3,
                     avgB * ANCHOR["rho_gcm3"] * 2.0e-3))
    km = sum(fa[Z] * model.A_multi * gauss(E, multi_center(Z), SIGMA_MULTI) for Z in Z_IONS)
    sel = E <= 1239.8419843320026 / 13.5
    report.append("  multiply-excited peak at lambda > 13.5 nm: %.3e cm^2/g   [anchor %.3e]"
                  % (km[sel].max(), ANCHOR["kappa_multi"]))
    kff = model.kappa_ff(np.array([91.85]), ANCHOR["rho_gcm3"], model.T_anchor, zb)[0]
    kfb = model.kappa_fb(np.array([91.85]), ANCHOR["rho_gcm3"], model.T_anchor, zb)[0]
    report.append("  in-band free-free  kappa_ff(91.85 eV) = %.3e cm^2/g" % kff)
    report.append("  in-band free-bound kappa_fb(91.85 eV) = %.3e cm^2/g" % kfb)
    report.append("  (the estimated valence edge is at %.1f eV, above the band)"
                  % [s[3] for s in model.shells(zb) if s[0] == 4][0])
    report.append("  Thomson scattering kappa_s = %.3e cm^2/g (Zbar = %.2f)"
                  % (model.kappa_scatter(zb), zb))
    report.append("")
    report.append("VALIDITY: the bound-bound model covers Sn8+ .. Sn16+ only, i.e.")
    report.append("  Zbar in [8, 16] <-> T in [%.1f, %.1f] eV for the '%s' Zbar form."
                  % (float(T_of_zbar(8.0, args.zbar_form)),
                     float(T_of_zbar(16.0, args.zbar_form)), args.zbar_form))
    report.append("  Outside that window the bound-bound opacity of the table collapses")
    report.append("  to ~0 and the table must NOT be used.")
    report.append("  The out-of-band opacity (E > ~100 eV) is NOT usable: the Kramers")
    report.append("  bound-free estimate of the Sn n=4 shell is far too small.")
    report.append("  The spectral purity (30/45/60 % anchor) can therefore NOT be")
    report.append("  checked with this table.")
    report.append("")
    report.append("files:")
    for v in variants:
        base = os.path.join(args.out, "sn_est_%s_%s" % (
            v, "ground" if v == "A" else "multiexc"))
        phys = write_code_table(base + ".txt", args, v, units, model, edges,
                                rho_nodes, T_nodes, date, cmd)
        write_physical_table(base + ".physical.txt", args, v, units, model, edges,
                             phys, date, cmd)
        report.append("  %s.txt" % base)
        report.append("  %s.physical.txt" % base)
    with open(os.path.join(args.out, "sn_est_report.txt"), "w") as f:
        f.write("\n".join(report) + "\n")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
