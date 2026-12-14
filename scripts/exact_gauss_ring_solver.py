import numpy as np
from scipy import integrate, special

# Fundamental constants (AU, Julian yr, M_sun = 1)
K_GAUSS = 0.01720209895
DAYS_PER_YR = 365.25
GM_SUN = (K_GAUSS * DAYS_PER_YR) ** 2  # 39.476926421373015 AU^3 / yr^2
M_EARTH = 1.0 / 332946.0487

# Giant planets (JPL DE440 system masses / M_sun, barycentric mean semimajor axes in AU)
GIANTS = [
    ("Jupiter", 1.0 / 1047.348644, 5.2038),
    ("Saturn",  1.0 / 3497.9018,   9.5549),
    ("Uranus",  1.0 / 22902.951,   19.1914),
    ("Neptune", 1.0 / 19412.26,    30.0699),
]

RAD2DEG_PER_MYR = (180.0 / np.pi) * 1.0e6

# All 46 Table-1 TNOs from Siraj, Chyba & Tremaine (2025) Table 1
TABLE1_TNOS = [
    ("2016 UP273", 83.0, 31.6, 14.0, 78.3),
    ("2013 GZ136", 86.7, 33.9, 18.4, 213.9),
    ("2008 JO41",  87.4, 39.9, 48.8, 153.1),
    ("2003 YQ179", 88.5, 37.3, 20.9, 109.8),
    ("1999 CF119", 88.8, 38.7, 19.7, 303.4),
    ("2015 TV361", 88.8, 37.9, 25.2, 33.6),
    ("2013 RK109", 89.5, 34.3, 12.8, 176.8),
    ("2013 RJ158", 90.1, 33.2, 17.2, 192.5),
    ("2012 HW87",  91.7, 32.5, 14.1, 125.5),
    ("2020 KV11",  95.5, 35.9, 4.6,  135.1),
    ("2011 BR163", 97.3, 37.9, 24.8, 107.4),
    ("2014 YD50",  97.9, 33.5, 10.4, 218.2),
    ("2010 ER65",  98.1, 40.0, 21.3, 212.6),
    ("2000 OM67",  98.4, 39.2, 23.4, 327.1),
    ("2013 VU71",  100.6, 34.2, 13.9, 141.0),
    ("2015 GY55",  100.9, 36.0, 4.8,  60.6),
    ("2015 RC279", 101.3, 31.7, 18.1, 358.1),
    ("1999 RZ215", 101.5, 31.0, 25.5, 341.6),
    ("2014 BE70",  104.3, 39.1, 25.4, 239.6),
    ("2014 VM43",  107.1, 32.9, 16.7, 157.4),
    ("2015 DW224", 108.6, 37.3, 30.5, 69.6),
    ("2017 BZ236", 112.1, 30.1, 19.0, 181.2),
    ("2019 SS149", 116.8, 35.3, 14.9, 94.5),
    ("2013 RE124", 120.8, 40.0, 31.7, 175.7),
    ("2014 MJ70",  121.4, 37.7, 15.5, 96.0),
    ("2014 KZ101", 122.0, 33.6, 18.7, 161.1),
    ("2015 RB279", 126.4, 33.5, 19.8, 192.4),
    ("2014 JW80",  138.7, 38.1, 40.8, 60.8),
    ("2013 JO64",  143.3, 35.1, 8.6,  185.2),
    ("2003 HB57",  159.5, 38.1, 15.5, 197.9),
    ("2015 SO20",  164.8, 33.2, 23.4, 33.6),
    ("2007 VJ305", 192.0, 35.2, 12.0, 24.4),
    ("2015 OC193", 199.4, 34.5, 12.8, 206.2),
    ("2017 CL54",  210.7, 36.0, 14.9, 201.6),
    ("2001 FP185", 215.5, 34.3, 30.8, 179.4),
    ("2015 RY245", 225.1, 31.3, 6.0,  341.5),
    ("2016 SG58",  233.0, 35.1, 13.2, 119.0),
    ("2023 KQ14",  252.0, 65.9, 11.0, 72.1),
    ("2012 VP113", 262.3, 80.5, 24.1, 90.8),
    ("2015 DY248", 309.4, 34.0, 12.9, 273.1),
    ("2015 GT50",  311.2, 38.4, 8.8,  46.1),
    ("2013 SL102", 314.3, 38.1, 6.5,  94.7),
    ("2014 TU115", 335.3, 35.0, 23.5, 192.3),
    ("2013 FL28",  358.1, 32.2, 15.8, 294.4),
    ("2013 RF98",  358.9, 36.1, 29.5, 67.6),
    ("2014 SX403", 372.5, 35.5, 42.9, 149.2),
]


def b_quad_deg_myr(a, q, inc_deg):
    """Siraj, Chyba & Tremaine (2025) Eq. (18) leading-order quadrupole nodal precession rate [deg/Myr]."""
    e = 1.0 - q / a
    n = np.sqrt(GM_SUN / (a ** 3))
    cos_i = np.cos(np.deg2rad(inc_deg))
    sum_ma2 = sum(m * (aj ** 2) for _, m, aj in GIANTS)
    dot_om = -0.75 * n * (cos_i / ((1.0 - e ** 2) ** 2)) * (sum_ma2 / (a ** 2))
    return dot_om * RAD2DEG_PER_MYR


def b_exact_2d_quadrature(a, q, inc_deg, omega_deg, n_grid=256):
    """Exact double-averaged nodal precession rate [deg/Myr] via 2D quadrature over (lambda_j, E)."""
    e = 1.0 - q / a
    inc = np.deg2rad(inc_deg)
    om = np.deg2rad(omega_deg)
    h = np.sqrt(GM_SUN * a * (1.0 - e ** 2))
    sq1me2 = np.sqrt(1.0 - e ** 2)

    E = np.linspace(0.0, 2.0 * np.pi, n_grid, endpoint=False)[:, None]
    lam = np.linspace(0.0, 2.0 * np.pi, n_grid, endpoint=False)[None, :]

    x_orb = a * (np.cos(E) - e)
    y_orb = a * sq1me2 * np.sin(E)
    x = x_orb * np.cos(om) - y_orb * np.sin(om)
    z_tilde = x_orb * np.sin(om) + y_orb * np.cos(om)
    y = z_tilde * np.cos(inc)
    z = z_tilde * np.sin(inc)

    r2 = x ** 2 + y ** 2 + z ** 2
    weight_E = 1.0 - e * np.cos(E)
    cos_lam, sin_lam = np.cos(lam), np.sin(lam)

    total_rate = 0.0
    for _, mj, aj in GIANTS:
        dist2 = r2 + aj ** 2 - 2.0 * aj * (x * cos_lam + y * sin_lam)
        integrand = -GM_SUN * mj * aj * (z_tilde * sin_lam) / (dist2 * np.sqrt(dist2)) * weight_E
        total_rate += np.mean(integrand) / h
    return total_rate * RAD2DEG_PER_MYR


def b_exact_dblquad(a, q, inc_deg, omega_deg):
    """Reference adaptive 2D Gauss-Kronrod quadrature via scipy.integrate.dblquad."""
    e = 1.0 - q / a
    inc = np.deg2rad(inc_deg)
    om = np.deg2rad(omega_deg)
    h = np.sqrt(GM_SUN * a * (1.0 - e ** 2))
    sq1me2 = np.sqrt(1.0 - e ** 2)
    total_rate = 0.0
    for _, mj, aj in GIANTS:
        def integrand(lam, E):
            x_orb = a * (np.cos(E) - e)
            y_orb = a * sq1me2 * np.sin(E)
            x = x_orb * np.cos(om) - y_orb * np.sin(om)
            u = x_orb * np.sin(om) + y_orb * np.cos(om)
            y, z = u * np.cos(inc), u * np.sin(inc)
            dist2 = x * x + y * y + z * z + aj * aj - 2.0 * aj * (x * np.cos(lam) + y * np.sin(lam))
            return -GM_SUN * mj * aj * u * np.sin(lam) * (1.0 - e * np.cos(E)) / (dist2 ** 1.5)
        val, _ = integrate.dblquad(integrand, 0.0, 2.0 * np.pi, lambda E: 0.0, lambda E: 2.0 * np.pi,
                                   epsabs=1e-12, epsrel=1e-10)
        total_rate += (val / (4.0 * np.pi ** 2)) / h
    return total_rate * RAD2DEG_PER_MYR


def b_exact_elliptic_1d(a, q, inc_deg, omega_deg):
    """Closed-form Gauss elliptic-integral ring potential differentiated w.r.t. i and integrated via scipy.integrate.quad."""
    e = 1.0 - q / a
    inc, om = np.deg2rad(inc_deg), np.deg2rad(omega_deg)
    h = np.sqrt(GM_SUN * a * (1.0 - e ** 2))
    sq1me2, sin_i, cos_i = np.sqrt(1.0 - e ** 2), np.sin(inc), np.cos(inc)
    total_rate = 0.0
    for _, mj, aj in GIANTS:
        def integrand_E(E):
            x_orb = a * (np.cos(E) - e)
            y_orb = a * sq1me2 * np.sin(E)
            x = x_orb * np.cos(om) - y_orb * np.sin(om)
            u = x_orb * np.sin(om) + y_orb * np.cos(om)
            y, z = u * cos_i, u * sin_i
            rho2 = x * x + y * y
            rho = np.sqrt(rho2)
            D2 = (rho + aj) ** 2 + z * z
            D = np.sqrt(D2)
            m = 4.0 * aj * rho / D2
            K, E_ell = special.ellipk(m), special.ellipe(m)
            dD_over_sini = -(aj * u * u * cos_i) / (rho * D)
            dm_over_sini = m * (-u * u * cos_i / rho2 + 2.0 * aj * u * u * cos_i / (rho * D2))
            dK_dm = (E_ell - (1.0 - m) * K) / (2.0 * m * (1.0 - m))
            dV_over_sini = (2.0 * GM_SUN * mj / np.pi) * (dK_dm * dm_over_sini / D - K * dD_over_sini / D2)
            return dV_over_sini * (1.0 - e * np.cos(E)) / (2.0 * np.pi)
        val, _ = integrate.quad(integrand_E, 0.0, 2.0 * np.pi, epsabs=1e-13, epsrel=1e-12, limit=200)
        total_rate += val / h
    return total_rate * RAD2DEG_PER_MYR


def b_exact_omega_avg(a, q, inc_deg, n_om=16, n_grid=256):
    oms = np.linspace(0.0, 180.0, n_om, endpoint=False)
    vals = [b_exact_2d_quadrature(a, q, inc_deg, om, n_grid=n_grid) for om in oms]
    return float(np.mean(vals)), float(vals[0]), float(vals[n_om // 2])


if __name__ == "__main__":
    ratios = []
    for name, a, q, inc, om in TABLE1_TNOS:
        if a < 200.0:
            b_ex, _, _ = b_exact_omega_avg(a, q, inc, n_om=16, n_grid=128)
            b_circ = b_quad_deg_myr(a, a, inc)
            ratios.append(abs(b_ex) / abs(b_circ))
    print(f"80-200 au non-resonant TNOs (N={len(ratios)}): median exact-ring precession boost = {np.median(ratios):.2f}x")
