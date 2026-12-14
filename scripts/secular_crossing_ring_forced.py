import numpy as np
from scipy import special, optimize
from exact_gauss_ring_solver import GM_SUN, M_EARTH, GIANTS, RAD2DEG_PER_MYR, TABLE1_TNOS


def b_ring_vec_inc(a, q, inc_arr_deg, m_ring, a_ring, n_E=128, n_th=64):
    """Vectorized exact omega-averaged & double-averaged nodal precession rate [deg/Myr] for array of inclinations."""
    e = 1.0 - q / a
    inc = np.deg2rad(np.maximum(np.abs(np.asarray(inc_arr_deg, dtype=float)), 1e-6))[:, None, None]
    h = np.sqrt(GM_SUN * a * (1.0 - e ** 2))
    sin_i, cos_i = np.sin(inc), np.cos(inc)

    E = (np.arange(n_E) + 0.5) * (2.0 * np.pi / n_E)
    th = (np.arange(n_th) + 0.5) * (2.0 * np.pi / n_th)
    r = (a * (1.0 - e * np.cos(E)))[None, :, None]
    w_E = (1.0 - e * np.cos(E))[None, :, None]
    u = r * np.sin(th)[None, None, :]

    z = u * sin_i
    rho2 = np.maximum(r * r - z * z, 1e-30)
    rho = np.sqrt(rho2)
    D2 = (rho + a_ring) ** 2 + z * z
    D = np.sqrt(D2)
    m = np.clip(4.0 * a_ring * rho / D2, 0.0, 1.0 - 1e-15)

    K, E_ell = special.ellipk(m), special.ellipe(m)
    one_minus_m = ((rho - a_ring) ** 2 + z * z) / D2
    dD_over_sini = -(a_ring * u * u * cos_i) / (rho * D)
    dm_over_sini = m * (-u * u * cos_i / rho2 + 2.0 * a_ring * u * u * cos_i / (rho * D2))
    dK_dm = (E_ell - one_minus_m * K) / np.maximum(2.0 * m * one_minus_m, 1e-30)
    dV_over_sini = (2.0 * GM_SUN * m_ring / np.pi) * (dK_dm * dm_over_sini / D - K * dD_over_sini / D2)
    return (np.mean(dV_over_sini * w_E, axis=(1, 2)) / h) * RAD2DEG_PER_MYR


def v_ring_vec_inc(a, q, inc_arr_deg, m_ring, a_ring, n_E=128, n_th=64):
    """Vectorized exact omega-averaged disturbing potential <R_ring> [AU^2/yr^2]."""
    e = 1.0 - q / a
    inc = np.deg2rad(np.abs(np.asarray(inc_arr_deg, dtype=float)))[:, None, None]
    sin_i = np.sin(inc)
    E = (np.arange(n_E) + 0.5) * (2.0 * np.pi / n_E)
    th = (np.arange(n_th) + 0.5) * (2.0 * np.pi / n_th)
    r = (a * (1.0 - e * np.cos(E)))[None, :, None]
    w_E = (1.0 - e * np.cos(E))[None, :, None]
    z = (r * np.sin(th)[None, None, :]) * sin_i
    rho = np.sqrt(np.maximum(r * r - z * z, 1e-30))
    D2 = (rho + a_ring) ** 2 + z * z
    m = np.clip(4.0 * a_ring * rho / D2, 0.0, 1.0 - 1e-15)
    V = (2.0 * GM_SUN * m_ring / np.pi) * special.ellipk(m) / np.sqrt(D2)
    return np.mean(V * w_E, axis=(1, 2))


def planet_y_gY(m_y_earth, a_y, e_y, i_y_deg):
    q_y = a_y * (1.0 - e_y)
    g_fixed = sum(float(b_ring_vec_inc(a_y, q_y, [i_y_deg], mj, aj, n_E=256, n_th=128)[0]) for _, mj, aj in GIANTS)
    m_y = m_y_earth * M_EARTH
    L_y = m_y * np.sqrt(GM_SUN * a_y * (1.0 - e_y ** 2))
    L_giants = sum(mj * np.sqrt(GM_SUN * aj) for _, mj, aj in GIANTS)
    g_live = g_fixed * (1.0 + (L_y / L_giants) * np.cos(np.deg2rad(i_y_deg)))
    return g_fixed, g_live


def solve_forced_plane_swave(a, q, m_y_earth, a_y, e_y, i_y_deg, g_y_deg_myr):
    m_y = m_y_earth * M_EARTH
    e = 1.0 - q / a
    h = np.sqrt(GM_SUN * a * (1.0 - e ** 2))
    g_y_rad_yr = np.deg2rad(g_y_deg_myr) * 1.0e-6

    grid = np.unique(np.concatenate([
        np.linspace(-85.0, -45.0, 21),
        np.linspace(-45.0, 55.0, 201),
        np.linspace(55.0, 85.0, 16),
    ]))
    grid = grid[np.abs(grid - i_y_deg) > 1e-4]

    bg_vec = sum(b_ring_vec_inc(a, q, np.abs(grid), mj, aj) for _, mj, aj in GIANTS)
    by_vec = b_ring_vec_inc(a, q, np.abs(grid - i_y_deg), m_y, a_y)
    vals = np.sin(np.deg2rad(grid)) * (bg_vec - g_y_deg_myr) + np.sin(np.deg2rad(grid - i_y_deg)) * by_vec

    def residual_scalar(th_deg):
        bg = sum(float(b_ring_vec_inc(a, q, [abs(th_deg)], mj, aj)[0]) for _, mj, aj in GIANTS)
        by = float(b_ring_vec_inc(a, q, [abs(th_deg - i_y_deg)], m_y, a_y)[0])
        return np.sin(np.deg2rad(th_deg)) * (bg - g_y_deg_myr) + np.sin(np.deg2rad(th_deg - i_y_deg)) * by

    roots = []
    for k in range(len(grid) - 1):
        if grid[k] < i_y_deg < grid[k + 1]:
            eps = 1e-3
            vl, vr = residual_scalar(i_y_deg - eps), residual_scalar(i_y_deg + eps)
            if vals[k] * vl < 0.0:
                roots.append(optimize.brentq(residual_scalar, grid[k], i_y_deg - eps, xtol=1e-5))
            if vr * vals[k + 1] < 0.0:
                roots.append(optimize.brentq(residual_scalar, i_y_deg + eps, grid[k + 1], xtol=1e-5))
        elif vals[k] * vals[k + 1] < 0.0:
            roots.append(optimize.brentq(residual_scalar, grid[k], grid[k + 1], xtol=1e-5))

    bg0 = sum(float(b_ring_vec_inc(a, q, [0.05], mj, aj)[0]) for _, mj, aj in GIANTS)
    by_at_0 = float(b_ring_vec_inc(a, q, [i_y_deg], m_y, a_y)[0])
    denom_2d = (bg0 - g_y_deg_myr) + np.cos(np.deg2rad(i_y_deg)) * by_at_0
    qc_local_sign = 1.0 if (by_at_0 / denom_2d) > 0.0 else -1.0

    pts_h = np.concatenate([[0.0], grid])
    rg_h = sum(v_ring_vec_inc(a, q, np.abs(pts_h), mj, aj) for _, mj, aj in GIANTS)
    ry_h = v_ring_vec_inc(a, q, np.abs(pts_h - i_y_deg), m_y, a_y)
    H_all = -rg_h - ry_h - h * g_y_rad_yr * np.cos(np.deg2rad(pts_h))
    h_diff = H_all[1:] - H_all[0]

    turning_pts = []
    for k in range(len(grid) - 1):
        if grid[k] <= 0.0 <= grid[k + 1]:
            continue
        if h_diff[k] * h_diff[k + 1] <= 0.0:
            tp = grid[k] - h_diff[k] * (grid[k + 1] - grid[k]) / (h_diff[k + 1] - h_diff[k] + 1e-30)
            if abs(tp) > 1e-3 and tp * qc_local_sign > 0.0:
                turning_pts.append(tp)

    if turning_pts:
        tp_near = min(turning_pts, key=lambda x: abs(x))
        lo, hi = (0.0, tp_near) if tp_near > 0 else (tp_near, 0.0)
        enclosed = [r for r in roots if lo <= r <= hi]
        best_th = enclosed[0] if enclosed else 0.5 * tp_near
    else:
        same_sign = [r for r in roots if r * qc_local_sign > 0.0]
        best_th = min(same_sign, key=lambda r: abs(r)) if same_sign else (min(roots, key=lambda r: abs(r)) if roots else 0.0)

    crosses = (q <= a_y <= (2.0 * a - q))
    by0 = by_at_0 if crosses else float(b_ring_vec_inc(a, q, [0.05], m_y, a_y)[0])
    denom = bg0 + by0 - g_y_deg_myr
    th_lin = (by0 / denom) * i_y_deg if abs(denom) > 1e-9 else np.nan
    return abs(best_th), (0.0 if best_th >= 0.0 else 180.0), best_th, roots, bg0, by0, th_lin


def finite_ifree_forced_shift_deg(a, q, i_free_deg, m_y_earth, a_y, i_y_deg, g_y_deg_myr, n_phi=24):
    m_y = m_y_earth * M_EARTH
    i_f, i_y = np.deg2rad(max(i_free_deg, 0.1)), np.deg2rad(i_y_deg)
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    bg = sum(float(b_ring_vec_inc(a, q, [i_free_deg], mj, aj)[0]) for _, mj, aj in GIANTS)
    n_vecs = np.stack([np.sin(i_f) * np.sin(phis), -np.sin(i_f) * np.cos(phis), np.full(n_phi, np.cos(i_f))], axis=1)
    n_Y = np.array([0.0, -np.sin(i_y), np.cos(i_y)])
    z_hat = np.array([0.0, 0.0, 1.0])
    i_mut_degs = np.rad2deg(np.arccos(np.clip(n_vecs @ n_Y, -1.0, 1.0)))
    bys = b_ring_vec_inc(a, q, i_mut_degs, m_y, a_y)
    dn_corot = -np.deg2rad(bg - g_y_deg_myr) * np.cross(n_vecs, z_hat) - np.deg2rad(bys)[:, None] * np.cross(n_vecs, n_Y)
    omega_eff = float(np.mean(np.cos(phis) * dn_corot[:, 0] + np.sin(phis) * dn_corot[:, 1]) / np.sin(i_f))
    mean_ny_shift = float(np.mean(dn_corot[:, 0])) / omega_eff
    return float(np.rad2deg(np.arcsin(np.clip(-mean_ny_shift, -1.0, 1.0))))


if __name__ == "__main__":
    g_fix, g_live = planet_y_gY(0.1, 130.0, 1.0 - 120.0 / 130.0, 10.0)
    shifts = [
        finite_ifree_forced_shift_deg(a, q, inc, 0.1, 130.0, 10.0, g_live)
        for _, a, q, inc, _ in TABLE1_TNOS if a < 200.0
    ]
    print(f"Fiducial 0.1 M_earth perturber (130 au, i_p=10 deg): mean forced shift across 80-200 au sample = {abs(np.mean(shifts)):.4f} deg")
