"""Physical -> code unit conversion.

The only inputs are the four base units of a preset file
(coupling/units/<preset>.cfg): L0, t0, rho0, T0. Everything else is derived
here with the SAME formulas as coupling/include/coupling/units.h, so the C++
unit layer, the opacity generator and this frontend agree by construction. No
hand-entered derived constants.

Every key of as_dict() that also exists in coupling/units/<preset>.derived
(written by the driver) is cross checked by lib/params.py::preview.
"""
import pathlib
import re

# --- exact constants, identical to coupling/units.h::units_constants ------
K_B = 1.380649e-16                 # erg / K
EV = 1.602176634e-12               # erg
K_PER_EV = 1.0 / 8.617333262e-5    # K / eV   (11604.518121745585)
N_A = 6.02214076e23                # 1 / mol
AMU = 1.66053906660e-24            # g
C_CGS = 2.99792458e10              # cm / s
SIGMA_SB = 5.670374419e-5          # erg / (cm^2 s K^4)
ERG_PER_J = 1.0e7                  # erg / J
A_SB = 4.0 * SIGMA_SB / C_CGS      # erg / (cm^3 K^4) = 7.5657332500339283e-15
R_GAS = K_B * N_A                  # erg / (mol K)
A_SN = 118.710                     # g / mol (tin)
# the CGS / eV set of radhydro/plasma.h (PlasmaConstants)
E2_GAUSS = 2.30707755e-19          # erg cm
M_E = 9.1093837015e-28             # g
K_B_EV = 1.602176634e-12           # erg / eV
HBAR = 1.054571817e-27             # erg s
M_ATOM = 1.6605390666e-24          # g (as in plasma.h)
UM_CGS = 1.0e-4                    # cm


def parse_cfg(text):
    out = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^([A-Za-z0-9_]+)\s*=\s*([-+0-9.eE]+)$", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


class Units:
    """X_code = X_phys / scale(X).

    ONE power scale (see the header of coupling/units.h): the transport solver
    is steady (s . grad I + kappa I = q, no c, no time derivative), so the
    intensity unit is a free choice and the driver takes the FLUID power scale,
    i.e. the flux unit is u0 * v0 and

        I_code = I_phys / (u0 v0),  stefan_code = sigma_SB (K/eV T0)^4 / (u0 v0)

    With this choice the net power density of the solver is directly a power
    density of the fluid, the radiation force needs c_light = c_code, and the
    Fleck-Cummings factor is dimensionless with the fluid dt. The price: the
    radiation energy density of the solver is c_code times the physical one in
    code units (a diagnostic has to divide by c_code).
    """

    def __init__(self, L0_cm, t0_s, rho0_gcm3, T0_eV, name="custom"):
        self.name = name
        self.L0 = L0_cm
        self.t0 = t0_s
        self.rho0 = rho0_gcm3
        self.T0 = T0_eV
        self.v0 = L0_cm / t0_s                     # cm / s
        self.u0 = rho0_gcm3 * self.v0 * self.v0   # erg / cm^3
        self.e0 = self.v0 * self.v0               # erg / g
        self.E0 = self.u0 * self.L0 * self.L0 * self.L0   # erg
        self.P0_fluid = self.u0 * self.v0 * self.L0 * self.L0   # erg / s
        self.c_code = C_CGS / self.v0             # speed of light, code units
        self.kelvin_per_code_T = K_PER_EV * T0_eV
        kT = K_PER_EV * T0_eV
        # the Planck INTENSITY in the fluid flux unit (what the driver passes)
        self.stefan_code = SIGMA_SB * kT * kT * kT * kT / (self.u0 * self.v0)
        # the c = 1 (energy density) value: NOT used by this coupling
        self.stefan_code_c1 = A_SB * kT * kT * kT * kT / (4.0 * self.u0)
        # p = rho R T with R per (Zbar + 1) particles per ion, A = tin
        self.R_code_per_particle = rho0_gcm3 * (K_B / (A_SN * AMU)) * self.kelvin_per_code_T / self.u0
        self.kappa_scale = L0_cm                   # cm^-1 -> code (multiply by L0)

    # --- the plasma microphysics (radhydro::PlasmaConstants) --------------
    # The unit of every entry follows from how it is used: n = rho / m_atom
    # makes the mass unit rho0 * L0^3 (a mass, not a density), e2 is energy *
    # length (E0 * L0), k_B is energy / temperature (E0 / T0), hbar is energy *
    # time (E0 * t0).
    def plasma_e2_code(self):
        return E2_GAUSS / (self.E0 * self.L0)

    def plasma_m_e_code(self):
        return M_E / (self.rho0 * self.L0 ** 3)

    def plasma_m_atom_code(self):
        return M_ATOM / (self.rho0 * self.L0 ** 3)

    def plasma_k_B_code(self):
        return K_B_EV * self.T0 / self.E0

    def plasma_hbar_code(self):
        return HBAR / (self.E0 * self.t0)

    def plasma_um_code(self):
        return UM_CGS / self.L0

    def intensity_Wcm2_to_code(self, I_Wcm2):
        """The laser intensity enters the fluid sector: flux unit u0 * v0."""
        return I_Wcm2 * ERG_PER_J / (self.u0 * self.v0)

    # --- the gas constant (needs A / Zbar: not derivable from four units) --
    @staticmethod
    def gas_constant_phys(A_g_mol, Zbar):
        """R_phys [erg/(g K)] of an ideal gas of the species (A, Zbar)."""
        return (Zbar + 1.0) * R_GAS / A_g_mol

    def gas_constant_to_code(self, R_erg_g_K):
        return R_erg_g_K * K_PER_EV * self.T0 / self.e0

    def gas_constant_code(self, A_g_mol, Zbar):
        return self.gas_constant_to_code(self.gas_constant_phys(A_g_mol, Zbar))

    # --- the gray model coefficients ------------------------------------
    def kappa0_to_code(self, kappa0_phys, a, b):
        """kappa_a = kappa0 rho^a T^-b; kappa0_phys in cm^-1 with rho in
        g/cm^3 and T in eV (a mass opacity in cm^2/g has to be multiplied by
        rho first, or used with a -> a + 1)."""
        return kappa0_phys * self.rho0 ** a * self.T0 ** -b * self.L0

    def sigma0_to_code(self, sigma0_phys):
        """sigma_s = sigma0 rho, sigma0_phys in cm^2/g."""
        return sigma0_phys * self.rho0 * self.L0

    # --- conversions -------------------------------------------------
    def length(self, cm):
        return cm / self.L0

    def time(self, s):
        return s / self.t0

    def density(self, gcm3):
        return gcm3 / self.rho0

    def temperature(self, eV):
        return eV / self.T0

    def opacity_cm_inv(self, k):
        return k * self.L0

    def opacity_cm2_g(self, k, rho_gcm3):
        return k * rho_gcm3 * self.L0

    def energy_density(self, ergcm3):
        return ergcm3 / self.u0

    def energy_to_erg(self, code):
        return code * self.E0

    def power_fluid_to_erg_s(self, code):
        return code * self.P0_fluid

    def power_fluid_to_W(self, code):
        return code * self.P0_fluid / ERG_PER_J

    def radiation_energy_density_to_code(self, u_code):
        """The solver's radiation energy density is c_code times the physical
        one in code units."""
        return u_code / self.c_code

    def as_dict(self):
        """Keys are the ones of coupling/units/<preset>.derived where they
        exist, so that preview() can cross check every shared key."""
        return {
            "preset": self.name,
            "L0_cm": self.L0, "t0_s": self.t0,
            "rho0_gcm3": self.rho0, "T0_eV": self.T0,
            "v0_cm_s": self.v0, "u0_erg_cm3": self.u0, "e0_erg_g": self.e0,
            "E0_erg": self.E0, "P0_fluid_erg_s": self.P0_fluid,
            "c_code": self.c_code, "c_light_cm_s": C_CGS,
            "K_per_eV": K_PER_EV,
            "a_rad_erg_cm3_K4": A_SB, "sigma_SB_erg_cm2_s_K4": SIGMA_SB,
            "R_gas_erg_mol_K": R_GAS, "erg_per_J": ERG_PER_J,
            "stefan_code": self.stefan_code,
            "stefan_code_c1": self.stefan_code_c1,
            "plasma_e2_code": self.plasma_e2_code(),
            "plasma_m_e_code": self.plasma_m_e_code(),
            "plasma_m_atom_code": self.plasma_m_atom_code(),
            "plasma_k_B_code": self.plasma_k_B_code(),
            "plasma_hbar_code": self.plasma_hbar_code(),
            "plasma_um_code": self.plasma_um_code(),
            "intensity_Wcm2_to_code_factor": self.intensity_Wcm2_to_code(1.0),
            # frontend only (not written by the driver)
            "kelvin_per_code_T": self.kelvin_per_code_T,
            "R_code_per_particle": self.R_code_per_particle,
        }


def load_preset(path):
    p = pathlib.Path(path)
    if not p.exists():
        return None
    d = parse_cfg(p.read_text())
    need = ("L0_cm", "t0_s", "rho0_gcm3", "T0_eV")
    if not all(k in d for k in need):
        return None
    return Units(d["L0_cm"], d["t0_s"], d["rho0_gcm3"], d["T0_eV"], name=p.stem)
