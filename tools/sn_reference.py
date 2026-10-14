#!/usr/bin/env python3
"""
Independent reference solution for the problem solved by plane_parallel_phase.cc

    mu dI/dz + beta I = sigma_s(z)/2 * int_{-1}^{1} p(mu, mu') I(z, mu') dmu'
    z in [0, 1],  beta = 1,  sigma_s(z) = z
    p(mu, mu') = sum_{l=0}^{7} A_l P_l(mu) P_l(mu')        (F2 phase function)
    I(0, mu > 0) = g(mu)  (anisotropic incidence),   I(1, mu < 0) = 0

Discrete ordinates (composite Gauss-Legendre in mu, breakpoints at the kinks of
g) + linear-source characteristic sweeps in z (2nd order) + source iteration.
This shares no code with the deal.II solvers, so it is a genuine cross-check.

Also post-processes the DG output  solution-*.csv  (2x2 Gauss point values of
a Q1 solution -> exact bilinear reconstruction) and compares the angular
moments G(z) = int I dmu and q(z) = int mu I dmu.

usage:  python3 sn_reference.py [dg_solution.csv ...]
"""
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss, legval

A = np.array([1.0, 1.98398, 1.50823, 0.70075, 0.23489, 0.05133, 0.00760, 0.00048])
Z_PROBE = np.array([0.1, 0.3, 0.55, 0.8, 0.95])  # not on any dyadic cell face


def g_inc(mu):
    mu = np.asarray(mu, dtype=float)
    g = np.zeros_like(mu)
    m = (mu > 0.1) & (mu <= 0.2)
    g[m] = 0.5 * (1.0 + np.sin(np.pi * 10.0 * (mu[m] - 0.15)))
    g[(mu > 0.2) & (mu <= 0.5)] = 1.0
    m = (mu > 0.5) & (mu <= 0.6)
    g[m] = 0.5 * (1.0 - np.sin(np.pi * 10.0 * (mu[m] - 0.55)))
    return g


def legendre_table(mu, L=len(A)):
    """P[l, k] = P_l(mu_k)"""
    P = np.empty((L, mu.size))
    for l in range(L):
        c = np.zeros(l + 1)
        c[l] = 1.0
        P[l] = legval(mu, c)
    return P


def composite_gauss(breaks, n):
    x, w = leggauss(n)
    mus, ws = [], []
    for a, b in zip(breaks[:-1], breaks[1:]):
        mus.append(0.5 * (b - a) * x + 0.5 * (a + b))
        ws.append(0.5 * (b - a) * w)
    return np.concatenate(mus), np.concatenate(ws)


def solve_sn(nz=4000, n_per_panel=24, tol=1e-12, max_it=500):
    breaks = [-1.0, -0.6, -0.3, 0.0, 0.1, 0.2, 0.5, 0.6, 0.8, 1.0]
    mu, w = composite_gauss(breaks, n_per_panel)
    P = legendre_table(mu)
    z = np.linspace(0.0, 1.0, nz + 1)
    h = z[1] - z[0]
    sig = z.copy()  # sigma_s(z) = z
    beta = 1.0

    pos = mu > 0
    neg = mu < 0
    tau_p = beta * h / mu[pos]
    tau_n = beta * h / (-mu[neg])

    def coeffs(tau):
        e = np.exp(-tau)
        f = -np.expm1(-tau) / tau  # (1-e^-tau)/tau
        return e, f - e, 1.0 - f

    ep, ap, bp = coeffs(tau_p)
    en, an, bn = coeffs(tau_n)

    I = np.zeros((nz + 1, mu.size))
    I[0, pos] = g_inc(mu[pos])
    for it in range(max_it):
        phi_l = I @ (w[:, None] * P.T)  # (nz+1, L): int P_l I dmu
        # Q = sigma_s/2 * sum_l A_l P_l(mu) phi_l(z), divided by beta
        Q = 0.5 * sig[:, None] * ((phi_l * A[None, :]) @ P) / beta
        I_new = np.empty_like(I)
        # mu > 0: sweep from z=0
        I_new[0, pos] = g_inc(mu[pos])
        Qp = Q[:, pos]
        for n in range(nz):
            I_new[n + 1, pos] = ep * I_new[n, pos] + ap * Qp[n] + bp * Qp[n + 1]
        # mu < 0: sweep from z=1
        I_new[nz, neg] = 0.0
        Qn = Q[:, neg]
        for n in range(nz, 0, -1):
            I_new[n - 1, neg] = en * I_new[n, neg] + an * Qn[n] + bn * Qn[n - 1]
        err = np.max(np.abs(I_new - I))
        I = I_new
        if err < tol:
            break
    G = I @ w
    q = I @ (w * mu)
    return z, G, q, it, err


def interp(z, f, zp):
    return np.interp(zp, z, f)


def dg_moments_from_csv(fname, zp=Z_PROBE):
    """G(z), q(z) of a Q1 DG solution written by output_csv() (2x2 Gauss pts/cell)."""
    data = np.loadtxt(fname, delimiter=",", skiprows=1)
    assert data.shape[0] % 4 == 0
    x, m, v = data[:, 0], data[:, 1], data[:, 2]
    g0 = 0.5 - 0.5 / np.sqrt(3.0)
    G = np.zeros(len(zp))
    q = np.zeros(len(zp))
    xg = 0.5 / np.sqrt(3.0) * np.array([-1.0, 1.0]) + 0.5  # 2-pt Gauss on [0,1]
    wg = np.array([0.5, 0.5])
    for c in range(0, data.shape[0], 4):
        xa, xb = x[c], x[c + 1]
        ma, mb = m[c], m[c + 2]
        hx = (xb - xa) * np.sqrt(3.0)
        hm = (mb - ma) * np.sqrt(3.0)
        x0 = xa - hx * g0
        m0 = ma - hm * g0
        vals = v[c:c + 4].reshape(2, 2)  # [eta, xi]
        for k, zz in enumerate(zp):
            if not (x0 <= zz < x0 + hx):
                continue
            xi = (zz - x0) / hx
            # 1D Lagrange basis through the two Gauss points, evaluated at xi
            lx = np.array([(xi - (1 - g0)) / (g0 - (1 - g0)), (xi - g0) / ((1 - g0) - g0)])
            line = vals @ lx  # values at the two Gauss eta-points (linear in eta)
            # integrate over mu in this cell: line is exact at Gauss eta points
            G[k] += hm * np.dot(wg, line)
            # mu*I is quadratic in eta -> need values of the linear I at xg (== Gauss points)
            q[k] += hm * np.dot(wg, (m0 + hm * xg) * line)
    return G, q


if __name__ == "__main__":
    z, G, q, it, err = solve_sn()
    z2, G2, q2, _, _ = solve_sn(nz=2000, n_per_panel=16)
    Gr, qr = interp(z, G, Z_PROBE), interp(z, q, Z_PROBE)
    Gr2, qr2 = interp(z2, G2, Z_PROBE), interp(z2, q2, Z_PROBE)
    print(f"S_N reference: {it+1} source iterations, last update {err:.1e}")
    print(f"  est. reference error  |G|: {np.max(np.abs(Gr-Gr2)):.1e}   |q|: {np.max(np.abs(qr-qr2)):.1e}")
    print(f"{'z':>6} {'G_ref':>12} {'q_ref':>12}")
    for k, zz in enumerate(Z_PROBE):
        print(f"{zz:6.2f} {Gr[k]:12.6f} {qr[k]:12.6f}")
    for f in sys.argv[1:]:
        Gd, qd = dg_moments_from_csv(f)
        print(f"\n{f}")
        print(f"{'z':>6} {'G_dg':>12} {'relerr':>9} {'q_dg':>12} {'relerr':>9}")
        for k, zz in enumerate(Z_PROBE):
            print(f"{zz:6.2f} {Gd[k]:12.6f} {abs(Gd[k]-Gr[k])/abs(Gr[k]):9.2e} "
                  f"{qd[k]:12.6f} {abs(qd[k]-qr[k])/abs(qr[k]):9.2e}")
