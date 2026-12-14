# -*- coding: utf-8 -*-
"""
Generate the 3 publication-grade vector PDF (+ 300-DPI PNG preview) figures
for our revised <=5-page MNRAS Letters / arXiv manuscript:
  'Can an inclined terrestrial "Planet Y" warp the observed distant Kuiper belt?'

"""
import csv
import json
import math
import pathlib
from collections import defaultdict
import numpy as np
from scipy.special import i0e, ellipk
from scipy.optimize import minimize, brentq
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.3,
    "axes.labelsize": 8.8,
    "axes.titlesize": 8.9,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DATA = SCRIPT_DIR.parent / "data"
OUT = SCRIPT_DIR.parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

C_NAVY = "#0b3c5d"
C_ORANGE = "#d95f02"
C_CRIMSON = "#b81d24"


def load_tsv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.startswith("#") and ln.strip()]
    for r in csv.DictReader(lines, delimiter="\t"):
        d = {}
        for k, v in r.items():
            if k in ("cfg", "verdict", "TP", "TNO"):
                d[k] = v
            else:
                try:
                    d[k] = float(v)
                except (ValueError, TypeError):
                    d[k] = v
        rows.append(d)
    return rows


j2_rows = load_tsv(DATA / "ensemble_A_j2_4p5gyr.tsv")
fu_rows = load_tsv(DATA / "ensemble_A_live4giant_500myr.tsv")
vd_rows = load_tsv(DATA / "ensemble_B_detached_1gyr_snapshot.tsv")
ring_rows = load_tsv(DATA / "giant_precession_exact_vs_quad.tsv")
ring_46 = load_tsv(DATA / "table1_46_exact_gauss_ring.tsv")
tr_m0 = load_tsv(DATA / "trace1clone_M0.tsv")
tr_f3 = load_tsv(DATA / "trace1clone_fig3.tsv")

with open(DATA / "jpl_sbdb_table1_46.json", encoding="utf-8") as f:
    sbdb = json.load(f)


def save_both(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# FIGURE 1: (a) Exact Gauss Ring Precession Boost (Curves + 46 TNO Integrals)
#           (b) Coherent Forced Warp Ceiling on the Observed Low-q Branch
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(7.05, 2.66),
    gridspec_kw={"width_ratios": [1.0, 1.14], "wspace": 0.25}
)

q_styles = [
    (32, "#b81d24", "-",  r"$q=32\,\mathrm{au}$ ($i=15^\circ$ Gauss ring)"),
    (35, "#e05a2b", "-",  r"$q=35\,\mathrm{au}$ ($i=15^\circ$ Gauss ring)"),
    (65, "#2b7bba", "-",  r"$q=65\,\mathrm{au}$ (detached)"),
    (120, "#1b4f72", "-.", r"$q=120\,\mathrm{au}$ (near-circular)"),
]
for qv, col, ls, lbl in q_styles:
    sub = sorted([r for r in ring_rows if int(r["q_AU"]) == qv], key=lambda x: x["a_AU"])
    aa = [r["a_AU"] for r in sub]
    yy = [r["ratio_exact_circ_i15"] for r in sub]
    ax1.plot(aa, yy, color=col, linestyle=ls, lw=1.55, label=lbl, zorder=4)
    if qv == 35:
        yq = [abs(r["B_quad_i15"]) / abs(r["B_circ_i15"]) for r in sub]
        ax1.plot(aa, yq, color=col, linestyle="--", lw=1.1, alpha=0.85,
                 label=r"$q=35\,\mathrm{au}$ quadrupole $(1-e^2)^{-2}$", zorder=3)

t1_in = [r for r in ring_46 if r["a_AU"] < 200.0]
t1_out = [r for r in ring_46 if r["a_AU"] >= 200.0]
ax1.scatter([r["a_AU"] for r in t1_in], [r["boost_exact_over_circ_same_i"] for r in t1_in],
            s=17, c="#b81d24", edgecolors="white", linewidths=0.4, zorder=5,
            label=r"Observed catalogue: 80–200 au ($N=33$)")
ax1.scatter([r["a_AU"] for r in t1_out], [r["boost_exact_over_circ_same_i"] for r in t1_out],
            s=19, marker="^", c="#6c3483", edgecolors="white", linewidths=0.4, zorder=5,
            label=r"Observed catalogue: 200–400 au ($N=13$)")

ax1.set_yscale("log")
ax1.set_xlim(75, 405)
ax1.set_ylim(0.85, 2900)
ax1.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.6)
ax1.set_xlabel(r"Barycentric semimajor axis $a$ (au)")
ax1.set_ylabel(r"Precession boost $|\overline{B}_{\rm exact}(a,q,i)|/|B_{\rm circ}(a,i)|$")
ax1.set_title(r"(a) Giant-planet perihelion precession boost", fontweight="bold", pad=5)
ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#d0d4d9",
           borderpad=0.25, labelspacing=0.16, fontsize=6.1)

j2_1g = {r["cfg"]: r for r in j2_rows if int(r["t_Myr"]) == 1000}
j2_45 = {r["cfg"]: r for r in j2_rows if int(r["t_Myr"]) == 4500}
fu_05 = {r["cfg"]: r for r in fu_rows if int(r["t_Myr"]) == 500}

ax2.axhspan(0.0, 0.20, color="#bdc3c7", alpha=0.55, zorder=1,
            label=r"$M_{\rm p}=0$ ensemble noise floor ($\lesssim 0.2^\circ$)")
ax2.axvspan(1.0, 9.5, color="#fadbd8", alpha=0.22, zorder=0)
ax2.axvline(1.0, color="#7b241c", linestyle="--", lw=0.95, zorder=3)

cfgs_pos = sorted([c for c, r in j2_1g.items() if r["M_earth"] > 0],
                  key=lambda c: (j2_1g[c]["M_earth"], j2_1g[c]["a_AU"], j2_1g[c]["inc_deg"]))
by_mass = defaultdict(list)
for c in cfgs_pos:
    by_mass[j2_1g[c]["M_earth"]].append(c)

xs_m, y_1g, y_45, y_05, ap_vals, is_fid = [], [], [], [], [], []
for m_val, clist in by_mass.items():
    n_c = len(clist)
    offsets = np.linspace(-0.075, 0.075, n_c) if n_c > 1 else [0.0]
    for off, c in zip(offsets, clist):
        x_plot = m_val * (10.0 ** off) if n_c > 3 else m_val * (10.0 ** (off * 0.5))
        xs_m.append(x_plot)
        y_1g.append(j2_1g[c]["z80_200_corot"])
        y_45.append(j2_45[c]["z80_200_corot"])
        y_05.append(fu_05[c]["z80_200_corot"])
        ap_vals.append(j2_1g[c]["a_AU"])
        is_fid.append(c == "cfg04_siraj_fig3")

xs_m = np.array(xs_m)
y_1g = np.array(y_1g)
y_45 = np.array(y_45)
y_05 = np.array(y_05)
ap_vals = np.array(ap_vals)

for xp, y1, y4 in zip(xs_m, y_1g, y_45):
    ax2.plot([xp, xp], [y1, y4], color="#7f8c8d", lw=0.65, alpha=0.65, zorder=2)

sc_1g = ax2.scatter(xs_m, y_1g, c=ap_vals, cmap="viridis", vmin=100, vmax=290,
                    s=24, marker="o", edgecolors="black", linewidths=0.45, zorder=5,
                    label="1.0 Gyr co-rotating tilt")
ax2.scatter(xs_m, y_45, c=ap_vals, cmap="viridis", vmin=100, vmax=290,
            s=22, marker="^", edgecolors="black", linewidths=0.4, alpha=0.88, zorder=6,
            label="4.5 Gyr co-rotating tilt")
ax2.scatter(xs_m, y_05, s=15, marker="D", facecolors="none", edgecolors="#c0392b",
            linewidths=0.7, alpha=0.85, zorder=4, label="0.5 Gyr live four-giant")

fid_idx = int(np.where(is_fid)[0][0])
ax2.scatter([xs_m[fid_idx]], [y_1g[fid_idx]], s=82, marker="*", facecolors="#ffeb3b",
            edgecolors="black", linewidths=0.75, zorder=8)
ax2.annotate(r"Fiducial $0.1\,\mathrm{M}_\oplus$" + "\n" + r"($130\,\mathrm{au}, 10^\circ$)",
             xy=(xs_m[fid_idx], y_1g[fid_idx] + 0.12), xytext=(0.0045, 1.95),
             arrowprops=dict(arrowstyle="->", lw=0.7, color="#1b2631"),
             fontsize=6.0, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#aeb6bf", alpha=0.94), zorder=9)

ax2.plot([0.0014, 1.0], [3.90, 3.90], color="#922b21", linestyle=":", lw=1.05, zorder=4)
ax2.plot([0.0014, 1.0], [3.11, 3.11], color="#c0392b", linestyle="--", lw=0.9, alpha=0.8, zorder=4)
ax2.text(0.0020, 4.12,
         r"Terrestrial ceiling ($M_{\rm p}\leq 1\,\mathrm{M}_\oplus$):" + "\n"
         + r"$\leq 3.11^\circ$ (1 Gyr), $\leq 3.90^\circ$ (4.5 Gyr)",
         color="#922b21", fontsize=6.0, fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#f5b7b1", lw=0.5, alpha=0.95), zorder=8)
ax2.text(2.45, 9.85, "Super-Earth\ncontrols\n" + r"($>1\,\mathrm{M}_\oplus$)",
         color="#7b241c", fontsize=5.65, fontweight="bold", ha="center", va="top",
         bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#f5b7b1", lw=0.45, alpha=0.94), zorder=8)

cb1 = fig.colorbar(sc_1g, ax=ax2, pad=0.02, aspect=24)
cb1.set_label(r"Perturber semimajor axis $a_{\rm p}$ (au)", fontsize=7.4)

ax2.set_xscale("log")
ax2.set_xlim(0.0015, 8.8)
ax2.set_ylim(-0.15, 10.15)
ax2.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.55)
ax2.set_xlabel(r"Perturber mass $M_{\rm p}$ ($\mathrm{M}_\oplus$)")
ax2.set_ylabel(r"80–200 au coherent forced tilt (deg)")
ax2.set_title(r"(b) Coherent forced warp on the observed low-$q$ branch", fontweight="bold", pad=5)
ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#d0d4d9",
           borderpad=0.22, labelspacing=0.14, fontsize=5.85)

save_both(fig, "fig1")


# ==============================================================================
# FIGURE 2: High-Contrast Degree-Space Pole Likelihood (a) + Smooth 1-Gyr
#           Single-Realization Exceedance Curve (b) [+ v5 alternate candidate]
# ==============================================================================
def solve_kepler(M_rad, ecc):
    E = M_rad
    for _ in range(30):
        E = E - (E - ecc * math.sin(E) - M_rad) / (1.0 - ecc * math.cos(E))
    return E


def get_r_J_exact(row_t1, target_jd=2460809.5):
    name = row_t1["TNO"]
    el = sbdb[name]["elements"]
    epoch = float(sbdb[name]["epoch_jd"])
    ecc = float(el["e"])
    q_hel = float(el["q"])
    a_hel = q_hel / (1.0 - ecc)
    n_exact = 0.9856076686 / (a_hel ** 1.5)
    M_deg = (float(el["ma"]) + n_exact * (target_jd - epoch)) % 360.0
    E = solve_kepler(math.radians(M_deg), ecc)
    nu = 2.0 * math.atan2(math.sqrt(1.0 + ecc) * math.sin(E / 2.0),
                          math.sqrt(1.0 - ecc) * math.cos(E / 2.0))
    inc = math.radians(float(row_t1["i_ecl_deg"]))
    Om = math.radians(float(row_t1["Om_ecl_deg"]))
    inc_h, Om_h, w_h = math.radians(float(el["i"])), math.radians(float(el["om"])), math.radians(float(el["w"]))
    u = w_h + nu
    cO, sO, ci, si, cu, su = math.cos(Om_h), math.sin(Om_h), math.cos(inc_h), math.sin(inc_h), math.cos(u), math.sin(u)
    r_hat = np.array([cO * cu - sO * su * ci, sO * cu + cO * su * ci, su * si])
    r_hat /= np.linalg.norm(r_hat)
    J_hat = np.array([math.sin(inc) * math.sin(Om), -math.sin(inc) * math.cos(Om), math.cos(inc)])
    return r_hat, J_hat


def eval_ll_grid(m_hat, g, r_arr, J_arr):
    dot_J = float(np.sum(J_arr @ m_hat))
    cos_th = np.clip(r_arr @ m_hat, -1.0, 1.0)
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th ** 2))
    x = g * sin_th
    return g * dot_J - float(np.sum(np.log(i0e(x)) + np.abs(x)))


def profile_ll_at_m(m_hat, r_arr, J_arr, g_init=14.0):
    res = minimize(lambda gg: -eval_ll_grid(m_hat, float(gg[0]), r_arr, J_arr),
                   [g_init], bounds=[(0.01, 200.0)], method="L-BFGS-B")
    return -float(res.fun), float(res.x[0])


def fit_mle(sub_rows):
    r_arr = np.array([get_r_J_exact(r)[0] for r in sub_rows])
    J_arr = np.array([get_r_J_exact(r)[1] for r in sub_rows])

    def neg_full(params):
        inc, om, g = params
        m = np.array([math.sin(inc) * math.sin(om), -math.sin(inc) * math.cos(om), math.cos(inc)])
        return -eval_ll_grid(m, g, r_arr, J_arr)

    res = minimize(neg_full, [math.radians(13.0), math.radians(115.0), 14.2],
                   bounds=[(0.0, math.pi / 2), (0.0, 2 * math.pi), (0.01, 200.0)],
                   method="L-BFGS-B")
    inc_m, om_m, g_m = float(res.x[0]), float(res.x[1]), float(res.x[2])
    return r_arr, J_arr, -float(res.fun), g_m, math.degrees(inc_m), om_m


sub_33 = [r for r in ring_46 if r["a_AU"] < 200.0]
sub_32_no_jo = [r for r in sub_33 if r["TNO"] != "2008 JO41"]
r33, J33, ll_max_33, g33, inc_d33, om_r33 = fit_mle(sub_33)
r32, J32, ll_max_32, g32, inc_d32, om_r32 = fit_mle(sub_32_no_jo)

ng = 65
ig_x = np.linspace(-30.0, 20.0, ng)
ig_y = np.linspace(-20.0, 30.0, ng)
IX, IY = np.meshgrid(ig_x, ig_y)
SS_33_deg = np.zeros_like(IX)
SS_32_deg = np.zeros_like(IX)

for iy in range(ng):
    for ix in range(ng):
        vx, vy = float(IX[iy, ix]), float(IY[iy, ix])
        inc = math.radians(math.hypot(vx, vy))
        om = math.atan2(vy, vx)
        m = np.array([math.sin(inc) * math.sin(om), -math.sin(inc) * math.cos(om), math.cos(inc)])
        ll33, _ = profile_ll_at_m(m, r33, J33, g33)
        ll32, _ = profile_ll_at_m(m, r32, J32, g32)
        SS_33_deg[iy, ix] = math.sqrt(max(0.0, 2.0 * (ll_max_33 - ll33)))
        SS_32_deg[iy, ix] = math.sqrt(max(0.0, 2.0 * (ll_max_32 - ll32)))

ix_inv = 1.5791 * math.cos(math.radians(107.6325))
iy_inv = 1.5791 * math.sin(math.radians(107.6325))
ix_33, iy_33 = inc_d33 * math.cos(om_r33), inc_d33 * math.sin(om_r33)
ix_32, iy_32 = inc_d32 * math.cos(om_r32), inc_d32 * math.sin(om_r32)
th_c = np.linspace(0, 2 * np.pi, 200)

s_m0 = np.array([r["s_80_200"] for r in tr_m0])
s_f3 = np.array([r["s_80_200"] for r in tr_f3])
f236_m0 = 100.0 * float(np.mean(s_m0 >= 2.36))
f236_f3 = 100.0 * float(np.mean(s_f3 >= 2.36))
f200_m0 = 100.0 * float(np.mean(s_m0 >= 2.00))
f200_f3 = 100.0 * float(np.mean(s_f3 >= 2.00))

# Active Figure 2: Candidate v5 (Shaded Deep Purple vs Black/Gold s=2 contours + Smooth 1 Gyr KDE curves)
C_PURP = "#4a148c"
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(7.05, 2.68),
    gridspec_kw={"width_ratios": [0.98, 1.12], "wspace": 0.26}
)

ax1.axhline(0.0, color="#d0d4d9", linestyle=":", lw=0.65, zorder=1)
ax1.axvline(0.0, color="#d0d4d9", linestyle=":", lw=0.65, zorder=1)
for rad_d in [10.0, 20.0]:
    ax1.plot(rad_d * np.cos(th_c), rad_d * np.sin(th_c), color="#dcdfe3", linestyle=":", lw=0.65, zorder=1)
    ax1.text(rad_d * 0.71, -rad_d * 0.71, f"${int(rad_d)}^\\circ$", color="#95a5a6", fontsize=5.8, ha="left", va="top")

ax1.contourf(IX, IY, SS_33_deg, levels=[0.0, 2.0], colors=["#ede7f6"], alpha=0.72, zorder=1)
ax1.contour(IX, IY, SS_33_deg, levels=[2.0], colors=[C_PURP], linewidths=[1.7], linestyles=["-"], zorder=4)
ax1.contour(IX, IY, SS_32_deg, levels=[2.0], colors=["#111111"], linewidths=[1.55], linestyles=["--"], zorder=5)

ax1.fill(ix_inv + 3.90 * np.cos(th_c), iy_inv + 3.90 * np.sin(th_c), color="#ffcdd2", alpha=0.82, zorder=3)
ax1.plot(ix_inv + 3.90 * np.cos(th_c), iy_inv + 3.90 * np.sin(th_c), color=C_CRIMSON, lw=1.3, zorder=6,
         label=r"$M_{\rm p}\leq 1\,\mathrm{M}_\oplus$ ceiling ($\leq 3.9^\circ$)")

ax1.scatter([ix_inv], [iy_inv], s=50, marker="x", c=C_CRIMSON, linewidths=1.65, zorder=8, label="Invariable plane")
ax1.scatter([ix_33], [iy_33], s=58, marker="+", c=C_PURP, linewidths=1.7, zorder=8, label=r"Full 80–200 au ($N=33, p=0.06$)")
ax1.scatter([ix_32], [iy_32], s=32, marker="o", facecolors="#ffeb3b", edgecolors="#111111", linewidths=1.3, zorder=8,
            label=r"Drop 2008 JO41 ($N=32, p=0.17$)")
ax1.plot([], [], color=C_PURP, lw=1.7, label=r"Full $s=2$ region ($86.5\%$)")
ax1.plot([], [], color="#111111", lw=1.55, linestyle="--", label=r"No-JO41 $s=2$ contour")

ax1.annotate("Galactic-gap stretch\n" + r"($\Omega\approx 117^\circ$, $3\times$ variance)",
             xy=(-13.5, 22.8), xytext=(-28.5, 24.5),
             arrowprops=dict(arrowstyle="->", lw=0.75, color=C_PURP),
             fontsize=5.85, color=C_PURP, fontweight="bold")

ax1.set_xlim(-30.0, 20.0)
ax1.set_ylim(-21.0, 29.0)
ax1.set_aspect("equal", adjustable="box")
ax1.set_xticks([-20, -10, 0, 10, 20])
ax1.set_yticks([-20, -10, 0, 10, 20])
ax1.set_xlabel(r"Pole tilt $i_0\cos\Omega_0$ (deg)")
ax1.set_ylabel(r"Pole tilt $i_0\sin\Omega_0$ (deg)")
ax1.set_title(r"(a) 80–200 au pole likelihood & outlier sensitivity", fontweight="bold", pad=5)
ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#d0d4d9",
           borderpad=0.20, labelspacing=0.13, handlelength=1.4, fontsize=5.55)

sg_k = np.linspace(0, 4.3, 250)
k0 = gaussian_kde(s_m0, bw_method=0.22)(sg_k)
k3 = gaussian_kde(s_f3, bw_method=0.22)(sg_k)

ax2.fill_between(sg_k, 0, k0, color="#e2e8f0", alpha=0.8)
ax2.plot(sg_k, k0, color="#1a202c", lw=1.65, label=rf"Single clone, $M_{{\rm p}}=0$ ($s\geq 2.36$: ${f236_m0:.1f}\%$)")
ax2.plot(sg_k, k3, color=C_PURP, lw=1.65, linestyle="--", label=rf"Single clone, $0.1\,\mathrm{{M}}_\oplus$ ($s\geq 2.36$: ${f236_f3:.1f}\%$)")
ax2.plot(sg_k, sg_k * np.exp(-0.5 * sg_k ** 2), color=C_CRIMSON, lw=1.2, linestyle=":", label=r"Analytic $\chi^2_2$ null ($s\,\mathrm{e}^{-s^2/2}$)")
ax2.axvline(2.36, color=C_CRIMSON, lw=1.3)
ax2.fill_between(sg_k, 0, k0, where=(sg_k >= 2.36), color="#feb2b2", alpha=0.65)
ax2.annotate(f"Observed $s=2.36$ ($2.52$ fixed $\\gamma$)\n$M_{{\\rm p}}=0$: {f236_m0:.1f}% | $0.1\\,\\mathrm{{M}}_\\oplus$: {f236_f3:.1f}%",
             xy=(2.40, 0.14), xytext=(2.48, 0.36),
             arrowprops=dict(arrowstyle="->", lw=0.75, color=C_CRIMSON),
             fontsize=5.75, color=C_CRIMSON, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#f5b7b1", alpha=0.96))

ax2.set_xlim(0, 4.25)
ax2.set_ylim(0, 0.68)
ax2.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
ax2.set_xlabel(r"Single-realization warp statistic $s(t)=\sqrt{2\Delta\ln\mathcal{L}}$")
ax2.set_ylabel(r"Smooth 1 Gyr probability density")
ax2.set_title(r"(b) Single-realization 1 Gyr distribution vs null theory", fontweight="bold", pad=5)
ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#d0d4d9", fontsize=5.75)

save_both(fig, "fig2")


# ==============================================================================
# FIGURE 3: (a) Exact Tilted-Ring Secular-Resonance 180-deg Nodal Phase Flip
#               (including realistic q=65 au detached orbits; clean asymptotes)
#           (b) Detached-Branch Warps Across 576 Terrestrial Runs (no grey clutter)
# ==============================================================================
G_AUD = 0.01720209895 ** 2 * 365.25 ** 2
M_EARTH = 3.0034896e-6
GIANTS = [(9.5458e-4, 5.203), (2.8581e-4, 9.537), (4.3658e-5, 19.191), (5.1503e-5, 30.069)]
E_grid = np.linspace(0, 2 * np.pi, 96, endpoint=False)
w_grid = np.linspace(0, 2 * np.pi, 24, endpoint=False)


def ring_pot_exact(R_ring, m_ring, a, e, inc_rad, tilt_ring_rad=0.0, dOm_rad=0.0):
    cos_im = max(-1.0, min(1.0, math.cos(inc_rad) * math.cos(tilt_ring_rad)
                           + math.sin(inc_rad) * math.sin(tilt_ring_rad) * math.cos(dOm_rad)))
    si = math.sin(math.acos(cos_im))
    b_fac = math.sqrt(max(1e-12, 1.0 - e * e))
    ce, se = np.cos(E_grid), np.sin(E_grid)
    r_E = a * (1.0 - e * ce)
    X, Y = a * (ce - e), a * b_fac * se
    z = (X[None, :] * np.sin(w_grid)[:, None] + Y[None, :] * np.cos(w_grid)[:, None]) * si
    r_perp = np.sqrt(np.maximum(1e-14, r_E[None, :] ** 2 - z ** 2))
    D2 = (R_ring + r_perp) ** 2 + z ** 2
    m_par = np.clip(4.0 * R_ring * r_perp / D2, 0.0, 1.0 - 1e-14)
    return -(2.0 * G_AUD * m_ring / math.pi) * float(np.mean((1.0 - e * ce[None, :]) * ellipk(m_par) / np.sqrt(D2)))


Ep_nodes = np.linspace(0.0, np.pi, 13)


def planet_band_pot(a_p, e_p, m_ring, a, e, inc_rad, tilt_ring_rad=0.0, dOm_rad=0.0):
    # Average over the eccentric planet's apsidal annulus [a_p(1-e_p), a_p(1+e_p)]
    # to eliminate the unphysical 1D zero-thickness wire collision corner at Q(a) = a_p
    soft2 = (0.15 * a_p * max(e_p, 0.02)) ** 2
    tot, w_sum = 0.0, 0.0
    for Ep in Ep_nodes:
        Rp = a_p * (1.0 - e_p * math.cos(Ep))
        wt = 1.0 - e_p * math.cos(Ep)
        cos_im = max(-1.0, min(1.0, math.cos(inc_rad) * math.cos(tilt_ring_rad)
                               + math.sin(inc_rad) * math.sin(tilt_ring_rad) * math.cos(dOm_rad)))
        si = math.sin(math.acos(cos_im))
        b_fac = math.sqrt(max(1e-12, 1.0 - e * e))
        ce, se = np.cos(E_grid), np.sin(E_grid)
        r_E = a * (1.0 - e * ce)
        X, Y = a * (ce - e), a * b_fac * se
        z = (X[None, :] * np.sin(w_grid)[:, None] + Y[None, :] * np.cos(w_grid)[:, None]) * si
        r_perp = np.sqrt(np.maximum(1e-14, r_E[None, :] ** 2 - z ** 2))
        D2 = (Rp + r_perp) ** 2 + z ** 2 + soft2
        m_par = np.clip(4.0 * Rp * r_perp / D2, 0.0, 1.0 - 1e-14)
        val = -(2.0 * G_AUD * m_ring / math.pi) * float(np.mean((1.0 - e * ce[None, :]) * ellipk(m_par) / np.sqrt(D2)))
        tot += wt * val
        w_sum += wt
    return tot / w_sum


def solve_exact_forced_curve(a_arr, mode_q, M_p_earth, a_p, e_p, i_p_deg, a_res_break):
    i_p = math.radians(i_p_deg)
    eps = 1e-3

    def U_g(a, e, inc):
        return sum(ring_pot_exact(aj, mj, a, e, inc, 0.0, 0.0) for mj, aj in GIANTS)

    dR_di_p = -(U_g(a_p, e_p, i_p + eps) - U_g(a_p, e_p, i_p - eps)) / (2 * eps)
    L_p = math.sqrt(G_AUD * a_p * (1.0 - e_p ** 2))
    g_p = dR_di_p / (L_p * math.sin(i_p))

    out = []
    for a in a_arr:
        if a_res_break is not None and abs(a - a_res_break) < 0.8:
            out.append(np.nan)
            continue
        e = 0.10 if mode_q == "e01" else (1.0 - mode_q / a)
        if e <= 0.02 or e >= 0.94:
            out.append(np.nan)
            continue
        L = math.sqrt(G_AUD * a * (1.0 - e * e))

        def dH_dth(th_deg):
            def H_at(td):
                inc = abs(math.radians(td))
                dOm = 0.0 if td >= 0 else math.pi
                return -U_g(a, e, inc) - planet_band_pot(a_p, e_p, M_p_earth * M_EARTH, a, e, inc, i_p, dOm) + g_p * L * math.cos(inc)
            return (H_at(th_deg + 0.08) - H_at(th_deg - 0.08)) / 0.16

        lo, hi = (0.0, 65.0) if (a_res_break is None or a < a_res_break) else (-65.0, 0.0)
        grid_t = np.linspace(lo, hi, 45)
        vals = [dH_dth(t) for t in grid_t]
        root_found = np.nan
        candidates = []
        for k in range(len(grid_t) - 1):
            if vals[k] * vals[k + 1] <= 0:
                try:
                    rt = brentq(dH_dth, grid_t[k], grid_t[k + 1], xtol=0.02)
                    if abs(rt) > 0.01:
                        candidates.append(rt)
                except ValueError:
                    pass
        if candidates:
            root_found = min(candidates, key=abs)
        out.append(root_found)
    return np.array(out)


aa_3 = np.linspace(60.0, 400.0, 150)
e01_07 = solve_exact_forced_curve(aa_3, "e01", 0.7, 130.0, 0.08, 35.0, a_res_break=146.2)
q65_07 = solve_exact_forced_curve(aa_3, 65.0, 0.7, 130.0, 0.08, 35.0, a_res_break=183.8)
q35_07 = solve_exact_forced_curve(aa_3, 35.0, 0.7, 130.0, 0.08, 35.0, a_res_break=None)

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(7.05, 2.68),
    gridspec_kw={"width_ratios": [1.0, 1.12], "wspace": 0.27}
)

ax1.axhline(0.0, color="#566573", lw=0.8)
ax1.fill_between([55, 184], 0, 23, color="#d6eaf8", alpha=0.20, zorder=0)
ax1.fill_between([146, 405], -23, 0, color="#fdebd0", alpha=0.24, zorder=0)

ax1.axvline(146.0, color=C_NAVY, linestyle=":", lw=1.1, alpha=0.85)
ax1.axvline(184.0, color=C_ORANGE, linestyle=":", lw=1.1, alpha=0.85)

ax1.plot(aa_3, e01_07, color=C_NAVY, lw=1.7,
         label=r"Detached $e=0.10$ ($0.7\,\mathrm{M}_\oplus,130\,\mathrm{au},35^\circ$)")
ax1.plot(aa_3, q65_07, color=C_ORANGE, lw=1.65, linestyle="-.",
         label=r"Detached $q=65\,\mathrm{au}$ ($0.7\,\mathrm{M}_\oplus,130\,\mathrm{au},35^\circ$)")
ax1.plot(aa_3, q35_07, color=C_CRIMSON, lw=1.7,
         label=r"Observed low-$q$ ($q=35\,\mathrm{au}$; $0.7\,\mathrm{M}_\oplus,35^\circ$)")

ax1.text(61, 14.8, "Aligned\n" + r"($\Delta\Omega = 0^\circ$)", color=C_NAVY, fontsize=6.1, fontweight="bold")
ax1.text(318, -7.8, r"Anti-aligned ($\Delta\Omega = 180^\circ$)", color="#9c4100", fontsize=5.95, fontweight="bold", ha="center")
ax1.annotate(r"Secular resonances $a_{\rm res}$" + "\n" + r"($0^\circ \to 180^\circ$ phase flip)",
             xy=(184.0, 17.5), xytext=(204.0, 16.5),
             arrowprops=dict(arrowstyle="->", lw=0.7, color="#2c3e50"),
             fontsize=5.75, color="#2c3e50", fontweight="bold")

ax1.set_xlim(55, 405)
ax1.set_ylim(-22.5, 22.8)
ax1.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
ax1.set_xlabel(r"Semimajor axis $a$ (au)")
ax1.set_ylabel(r"Signed forced warp $\pm i_{\rm forced}$ (deg)")
ax1.set_title(r"(a) Resonant $180^\circ$ nodal phase flip", fontweight="bold", pad=5)
ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#d0d4d9",
           borderpad=0.20, labelspacing=0.13, handlelength=1.45, fontsize=5.3)

vd_lo = [r for r in vd_rows if 0 < r["M_earth"] <= 1.0]
dom_lo = [abs((r["z80_200_snap_Om"] - r["z200_400_snap_Om"] + 180.0) % 360.0 - 180.0) for r in vd_lo]

sc2 = ax2.scatter([r["z80_200_snap_tilt"] for r in vd_lo], [r["z200_400_snap_tilt"] for r in vd_lo],
                  c=dom_lo, cmap="viridis", vmin=0.0, vmax=180.0,
                  s=23, edgecolors="black", linewidths=0.35, zorder=4,
                  label=r"Terrestrial grid: $M_{\rm p}\leq 1\,\mathrm{M}_\oplus$ ($576$ runs)")

ax2.axvline(4.57, color="#566573", linestyle="--", lw=0.9, alpha=0.85, zorder=3)
ax2.text(4.78, 23.8, r"$0.3$–$1\,\mathrm{M}_\oplus$ median" + "\n" + r"($150$–$180\,\mathrm{au}$: $4.6^\circ$)",
         color="#2c3e50", fontsize=5.65, fontweight="bold", va="top",
         bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#d0d4d9", alpha=0.95), zorder=7)

ax2.axvline(10.0, color=C_NAVY, linestyle=":", lw=1.0, zorder=3)
ax2.annotate(
    r"$a_{\rm p}=180\,\mathrm{au}$ ($6$ runs $\geq 10^\circ$):" + "\n"
    + r"$|\Delta\Omega_{\rm inv}|=134^\circ$–$167^\circ$" + "\n"
    + r"merged: $1.4^\circ$–$4.2^\circ$ ($1{:}1$)" + "\n"
    + r"or $4.4^\circ$–$6.7^\circ$ ($33{:}13$)",
    xy=(11.3, 13.5), xytext=(15.2, 21.2),
    arrowprops=dict(arrowstyle="->", lw=0.75, color=C_NAVY),
    color=C_NAVY, fontsize=5.45, fontweight="bold", ha="right", va="top",
    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#85c1e9", alpha=0.95), zorder=8
)

cb2 = fig.colorbar(sc2, ax=ax2, pad=0.02, aspect=24)
cb2.set_label(r"Inner–outer nodal offset $|\Delta\Omega_{\rm inv}|$ (deg)", fontsize=7.4)
cb2.set_ticks([0, 45, 90, 135, 180])

ax2.set_xlim(-0.4, 15.5)
ax2.set_ylim(-0.6, 24.5)
ax2.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)
ax2.set_xlabel(r"Detached 80–200 au tilt at 1 Gyr (deg)")
ax2.set_ylabel(r"Detached 200–400 au tilt at 1 Gyr (deg)")
ax2.set_title(r"(b) Detached warps across $576$ terrestrial runs", fontweight="bold", pad=5)
ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#d0d4d9",
           borderpad=0.22, fontsize=5.9)

save_both(fig, "fig3")
print("Reproduced fig1..fig3 (PDF and PNG) in", OUT)
