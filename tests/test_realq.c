// test_realq.c: TDD unit tests for the Real-Observed-q (Siraj+2025 Table 1) + Bias-Free Bessel-I0
// von Mises MLE + Co-Rotating Nodal Frame + Single-Midstep Hybrid IAS15 propagator.
#include "planety.h"
#include "py_ens.h"
#include "w512.h"
#include "check.h"
#include <math.h>
#include <stdlib.h>

#define DEG (M_PI / 180.0)
#define M_EARTH_IN_MSUN 3.0034896e-6

static double urand(uint64_t* s) {
    *s += 0x9E3779B97F4A7C15ull;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return (z >> 11) * (1.0 / 9007199254740992.0);
}

static void test_bessel_i0(void) {
    CHECK(fabs(py_log_bessel_i0(0.0)) < 1e-15, "log I0(0) != 0");
    // Exact value I_0(2.0) = 2.279585302336067267...
    double want2 = log(2.2795853023360673);
    CHECK(fabs(py_log_bessel_i0(2.0) - want2) < 1e-14, "log I0(2) mismatch");
    CHECK(fabs(py_log_bessel_i0(-5.5) - py_log_bessel_i0(5.5)) < 1e-15, "I0 symmetry broken");

    // Splice continuity across u = 18.0 between power series and Hankel asymptotic expansion.
    double lo = py_log_bessel_i0(18.0 - 1e-11);
    double hi = py_log_bessel_i0(18.0 + 1e-11);
    CHECK(fabs(hi - lo) < 1e-10, "I0 splice jump at 18.0: %.3e", fabs(hi - lo));

    // Large argument overflow resistance (exp(1000) overflows IEEE double, log I0(1000) must not).
    double l1000 = py_log_bessel_i0(1000.0);
    double asym1000 = 1000.0 - 0.5 * log(2.0 * M_PI * 1000.0)
                      + log(1.0 + 1.0 / 8000.0 + 9.0 / 128000000.0 + 225.0 / 3072000000000.0);
    CHECK(isfinite(l1000) && fabs(l1000 - asym1000) < 1e-11, "log I0(1000) = %.12g vs %.12g", l1000, asym1000);
}

// Sample a unit orbit normal from von Mises-Fisher exp(gamma * (J . m)) on S^2 around unit axis m.
static void sample_vmf(uint64_t* seed, double mx, double my, double mz, double gamma,
                       double* jx, double* jy, double* jz) {
    // Exact Ulrich/Wood inversion for 3D vMF: cos_theta = 1 + ln(u + (1-u)*exp(-2*gamma)) / gamma.
    double u = urand(seed);
    if (u < 1e-15) u = 1e-15;
    double cth = 1.0 + log(u + (1.0 - u) * exp(-2.0 * gamma)) / gamma;
    if (cth < -1.0) cth = -1.0;
    if (cth >  1.0) cth =  1.0;
    double sth = sqrt(1.0 - cth * cth);
    double phi = 2.0 * M_PI * urand(seed);
    double R[9];
    py_rot_from_normal(mx, my, mz, R);
    double lx = sth * cos(phi), ly = sth * sin(phi), lz = cth;
    py_apply_rot(R, &lx, &ly, &lz);
    *jx = lx; *jy = ly; *jz = lz;
}

static void test_siraj_mle_sky_bias_free(void) {
    // Replicate Siraj, Chyba & Tremaine (2025) Sec. 2: true mean plane tilted 15 deg at Omega = 120 deg,
    // gamma = 45, observed ONLY inside two narrow near-ecliptic patches (|lat| < 8 deg, lon near 25/205 deg)
    // where naive orbit-normal averaging severely underestimates the inclination!
    const double true_inc = 15.0 * DEG, true_Om = 120.0 * DEG, gamma = 45.0;
    const double tmx = sin(true_inc) * sin(true_Om);
    const double tmy = -sin(true_inc) * cos(true_Om);
    const double tmz = cos(true_inc);

    const int N = 600;
    double *rx = calloc(N, sizeof(double)), *ry = calloc(N, sizeof(double)), *rz = calloc(N, sizeof(double));
    double *jx = calloc(N, sizeof(double)), *jy = calloc(N, sizeof(double)), *jz = calloc(N, sizeof(double));
    uint64_t seed = 20250814ull;
    struct reb_particle sun = {0}; sun.m = 1.0;

    int got = 0;
    double nsx = 0, nsy = 0, nsz = 0;
    while (got < N) {
        double hjx, hjy, hjz;
        sample_vmf(&seed, tmx, tmy, tmz, gamma, &hjx, &hjy, &hjz);
        if (hjz <= 0.05) continue;
        double inc = acos(hjz);
        double Om  = atan2(hjx, -hjy);
        double a   = 80.0 + 120.0 * urand(&seed);
        double q   = 32.0 + 12.0 * urand(&seed);
        double om  = 2.0 * M_PI * urand(&seed);
        double f   = 2.0 * M_PI * urand(&seed);
        struct reb_particle p = reb_particle_from_orbit(1.0, sun, 0.0, a, 1.0 - q / a, inc, Om, om, f);
        double rm = sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
        double ux = p.x / rm, uy = p.y / rm, uz = p.z / rm;
        // Harsh anisotropic survey selection: |sin(lat)| < sin(7 deg) and lon within 15 deg of 20 deg!
        double lon = atan2(uy, ux);
        if (fabs(uz) > sin(7.0 * DEG)) continue;
        if (fabs(cos(lon - 20.0 * DEG)) < cos(15.0 * DEG)) continue;

        struct reb_orbit o = reb_orbit_from_particle(1.0, p, sun);
        double hm = sqrt(o.hvec.x * o.hvec.x + o.hvec.y * o.hvec.y + o.hvec.z * o.hvec.z);
        rx[got] = ux; ry[got] = uy; rz[got] = uz;
        jx[got] = o.hvec.x / hm; jy[got] = o.hvec.y / hm; jz[got] = o.hvec.z / hm;
        nsx += jx[got]; nsy += jy[got]; nsz += jz[got];
        got++;
    }

    double naive_err = py_plane_tilt_to(nsx, nsy, nsz, tmx, tmy, tmz) / DEG;
    struct py_mle_res mle = py_siraj_mle(N, rx, ry, rz, jx, jy, jz);
    double mle_err = py_plane_tilt_to(mle.mx, mle.my, mle.mz, tmx, tmy, tmz) / DEG;

    // Naive orbit-normal is pulled strongly toward the ecliptic (>4 deg bias), whereas Bessel-I0 MLE
    // cancels the sky-pointing function w(r) and recovers the true 15-deg plane within < 2.0 deg!
    CHECK(naive_err > 5.0, "expected strong sky bias on naive average, got %.2f deg", naive_err);
    CHECK(mle_err < 2.0 && naive_err > 3.0 * mle_err,
          "Siraj Bessel-I0 MLE failed bias-free recovery: mle_err=%.2f vs naive_err=%.2f deg",
          mle_err, naive_err);
    CHECK(mle.snr_sigma > 6.0, "expected high SNR on N=240 warped sample, got %.2f sigma", mle.snr_sigma);

    free(rx); free(ry); free(rz); free(jx); free(jy); free(jz);
}

static void test_corot_vs_inertial_precession(void) {
    // Planet Y precesses 2.06 full revolutions (mimicking a_Y = 120 AU over 500 Myr), carrying an
    // aligned inner bin (+14 deg forced tilt) and an anti-aligned outer bin (-12 deg forced tilt),
    // each masked by 18 deg free inclination precessing faster.
    const int NS = 400, NP = 32;
    const double i_py = 20.0 * DEG, i_in = 14.0 * DEG, i_out = 12.0 * DEG, i_free = 18.0 * DEG;

    double in_isx = 0, in_isy = 0, in_isz = 0;
    double in_csx = 0, in_csy = 0, in_csz = 0;
    double out_csx = 0, out_csy = 0, out_csz = 0;

    for (int k = 0; k < NP; k++) {
        double phi0 = (2.0 * M_PI * k) / NP;
        double ix = 0, iy = 0, iz = 0;
        double cx1 = 0, cy1 = 0, cz1 = 0;
        double cx2 = 0, cy2 = 0, cz2 = 0;
        for (int s = 0; s < NS; s++) {
            double t = (double)s / NS;
            double Om_py = -2.0 * M_PI * 2.06 * t;
            double py_hx = sin(i_py) * sin(Om_py), py_hy = -sin(i_py) * cos(Om_py);
            double phi_free = phi0 - 2.0 * M_PI * 9.3 * t;

            // Inner bin particle: forced normal aligned with Om_py, plus free inclination cone.
            double f1x = sin(i_in) * sin(Om_py), f1y = -sin(i_in) * cos(Om_py), f1z = cos(i_in);
            double R1[9]; py_rot_from_normal(f1x, f1y, f1z, R1);
            double h1x = sin(i_free) * cos(phi_free), h1y = sin(i_free) * sin(phi_free), h1z = cos(i_free);
            py_apply_rot(R1, &h1x, &h1y, &h1z);
            ix += h1x; iy += h1y; iz += h1z;
            double cp, cq, cz;
            py_corot_project(h1x, h1y, h1z, py_hx, py_hy, &cp, &cq, &cz);
            cx1 += cp; cy1 += cq; cz1 += cz;

            // Outer bin particle: forced normal anti-aligned (Om_py + pi) across secular resonance.
            double f2x = sin(i_out) * sin(Om_py + M_PI), f2y = -sin(i_out) * cos(Om_py + M_PI), f2z = cos(i_out);
            double R2[9]; py_rot_from_normal(f2x, f2y, f2z, R2);
            double h2x = sin(i_free) * cos(phi_free), h2y = sin(i_free) * sin(phi_free), h2z = cos(i_free);
            py_apply_rot(R2, &h2x, &h2y, &h2z);
            py_corot_project(h2x, h2y, h2z, py_hx, py_hy, &cp, &cq, &cz);
            cx2 += cp; cy2 += cq; cz2 += cz;
        }
        double im = sqrt(ix * ix + iy * iy + iz * iz);
        in_isx += ix / im; in_isy += iy / im; in_isz += iz / im;
        double cm1 = sqrt(cx1 * cx1 + cy1 * cy1 + cz1 * cz1);
        in_csx += cx1 / cm1; in_csy += cy1 / cm1; in_csz += cz1 / cm1;
        double cm2 = sqrt(cx2 * cx2 + cy2 * cy2 + cz2 * cz2);
        out_csx += cx2 / cm2; out_csy += cy2 / cm2; out_csz += cz2 / cm2;
    }

    double inert_tilt = py_plane_tilt_to(in_isx, in_isy, in_isz, 0, 0, 1) / DEG;
    double corot_in_tilt  = py_plane_tilt_to(in_csx, in_csy, in_csz, 0, 0, 1) / DEG;
    double corot_out_tilt = py_plane_tilt_to(out_csx, out_csy, out_csz, 0, 0, 1) / DEG;

    CHECK(inert_tilt < 1.0, "expected inertial time-average cancellation (<1 deg), got %.2f deg", inert_tilt);
    CHECK(fabs(corot_in_tilt - 14.0) < 0.25 && in_csx > 0.0,
          "co-rotating inner forced tilt %.3f deg != 14 deg (csx=%.3f)", corot_in_tilt, in_csx);
    CHECK(fabs(corot_out_tilt - 12.0) < 0.25 && out_csx < 0.0,
          "co-rotating outer anti-aligned tilt %.3f deg != 12 deg (csx=%.3f)", corot_out_tilt, out_csx);
}

static void test_table1_catalog_integrity(void) {
    int n80_200 = 0, n200_400 = 0;
    for (int i = 0; i < PY_N_SIRAJ_TABLE1; i++) {
        double a = PY_SIRAJ_TABLE1[i].a, q = PY_SIRAJ_TABLE1[i].q;
        CHECK(q > 30.0 && q < a, "invalid Table 1 entry %d: a=%.1f q=%.1f", i, a, q);
        if (a >= 80.0 && a < 200.0) n80_200++;
        else if (a >= 200.0 && a < 400.0) n200_400++;
    }
    CHECK(n80_200 == 33 && n200_400 == 13, "expected 33 + 13 Table 1 TNOs, got %d + %d", n80_200, n200_400);
}

static void test_single_midstep_hybrid_encounter(void) {
    // Verify the 3x-fewer-WHFast-calls single-midstep loop (dt_yr = 0.6 yr, 1 reb_simulation_steps(P,1)
    // per outer step + Kepler -0.5*dt perturber back-drift on Hill encounters) against full IAS15.
    const double Msun = 1.0;
    const double mpy = 10.0 * M_EARTH_IN_MSUN;
    const double apy = 100.0;
    const double rhill = apy * cbrt(mpy / (3.0 * Msun));
    const double rcrit = 5.0 * rhill;
    const double dt_yr = 0.6, dt = dt_yr * PY_YR;
    const long nsteps = 340;   // 204 yr straddling deep 0.35 AU encounter at t = 102 yr

    struct reb_particle sun0 = {0}; sun0.m = Msun;
    struct reb_particle py0 = reb_particle_from_orbit(1.0, sun0, mpy, apy, 0.0, 0.0, 0.0, 0.0, -0.06);

    double t_ca = 102.0 * PY_YR;
    struct reb_simulation* fwd = reb_simulation_create();
    fwd->G = 1.0;
    reb_simulation_add(fwd, sun0);
    reb_simulation_add(fwd, py0);
    reb_simulation_set_integrator(fwd, "ias15");
    reb_simulation_integrate(fwd, t_ca);
    struct reb_particle s_ca = fwd->particles[0], p_ca = fwd->particles[1];

    struct reb_simulation* bwd = reb_simulation_create();
    bwd->G = 1.0;
    reb_simulation_add(bwd, s_ca);
    reb_simulation_add(bwd, p_ca);
    bwd->N_active = 2;
    struct reb_particle tp_ca = {0};
    tp_ca.x  = p_ca.x;          tp_ca.y  = p_ca.y;          tp_ca.z  = p_ca.z + 0.35;
    tp_ca.vx = p_ca.vx - 0.015; tp_ca.vy = p_ca.vy + 0.008; tp_ca.vz = p_ca.vz + 0.025;
    reb_simulation_add(bwd, tp_ca);
    reb_simulation_set_integrator(bwd, "ias15");
    bwd->dt = -0.01;
    reb_simulation_integrate(bwd, -t_ca);

    struct py_cart py_init = {
        mpy,
        bwd->particles[1].x  - bwd->particles[0].x,
        bwd->particles[1].y  - bwd->particles[0].y,
        bwd->particles[1].z  - bwd->particles[0].z,
        bwd->particles[1].vx - bwd->particles[0].vx,
        bwd->particles[1].vy - bwd->particles[0].vy,
        bwd->particles[1].vz - bwd->particles[0].vz,
    };
    double tx0  = bwd->particles[2].x  - bwd->particles[0].x;
    double ty0  = bwd->particles[2].y  - bwd->particles[0].y;
    double tz0  = bwd->particles[2].z  - bwd->particles[0].z;
    double tvx0 = bwd->particles[2].vx - bwd->particles[0].vx;
    double tvy0 = bwd->particles[2].vy - bwd->particles[0].vy;
    double tvz0 = bwd->particles[2].vz - bwd->particles[0].vz;
    reb_simulation_free(fwd);
    reb_simulation_free(bwd);

    // Oracle IAS15
    struct reb_simulation* ref = reb_simulation_create();
    ref->G = 1.0;
    reb_simulation_add(ref, sun0);
    struct reb_particle py_p = {0};
    py_p.m = py_init.m; py_p.x = py_init.x; py_p.y = py_init.y; py_p.z = py_init.z;
    py_p.vx = py_init.vx; py_p.vy = py_init.vy; py_p.vz = py_init.vz;
    reb_simulation_add(ref, py_p);
    ref->N_active = 2;
    struct reb_particle tp_p = {0};
    tp_p.x = tx0; tp_p.y = ty0; tp_p.z = tz0; tp_p.vx = tvx0; tp_p.vy = tvy0; tp_p.vz = tvz0;
    reb_simulation_add(ref, tp_p);
    reb_simulation_set_integrator(ref, "ias15");
    reb_simulation_integrate(ref, nsteps * dt);
    struct reb_orbit o_ref = reb_orbit_from_particle(1.0, ref->particles[2], ref->particles[0]);

    // Single-midstep MVS + Hill-IAS15 hybrid
    double Xh[8] = {0}, Yh[8] = {0}, Zh[8] = {0}, VXh[8] = {0}, VYh[8] = {0}, VZh[8] = {0};
    Xh[0] = tx0; Yh[0] = ty0; Zh[0] = tz0; VXh[0] = tvx0; VYh[0] = tvy0; VZh[0] = tvz0;
    for (int i = 1; i < 8; i++) {
        struct reb_particle sp = reb_particle_from_orbit(1.0, sun0, 0.0, 140.0 + 10.0 * i,
                                                         0.08, (3.0 + i) * DEG, 0.5 * i, 1.0, 2.0);
        Xh[i] = sp.x; Yh[i] = sp.y; Zh[i] = sp.z; VXh[i] = sp.vx; VYh[i] = sp.vy; VZh[i] = sp.vz;
    }
    struct py_ens eh = {8, Msun, dt, Xh, Yh, Zh, VXh, VYh, VZh, 1};

    struct py_cart pcart[2] = {{Msun, 0, 0, 0, 0, 0, 0}, py_init};
    struct reb_simulation* P = py_build_cart(pcart, 2, NULL, 0, dt_yr, PY_WHFAST);
    P->exact_finish_time = 0;
    // Single initial half-step places P at t_{1/2} = 0.5 * dt.
    P->dt = 0.5 * dt;
    reb_simulation_steps(P, 1);
    P->dt = dt;

    double rcrit2[1] = {rcrit * rcrit};
    uint8_t cflag[8];
    long n_enc = 0;
    for (long s = 0; s < nsteps; s++) {
        double smx = P->particles[0].x, smy = P->particles[0].y, smz = P->particles[0].z;
        double pm[1] = {P->particles[1].m};
        double px[1] = {P->particles[1].x - smx};
        double py[1] = {P->particles[1].y - smy};
        double pz[1] = {P->particles[1].z - smz};

        int nc = py_ens_step_ex_c(&eh, 1, pm, px, py, pz, rcrit2, cflag);
        if (nc > 0) {
            // Reconstruct perturber heliocentric state at t_s by -0.5*dt Kepler back-drift from t_{s+1/2}.
            double kx[8] = {px[0]}, ky[8] = {py[0]}, kz[8] = {pz[0]};
            double kvx[8] = {P->particles[1].vx - P->particles[0].vx};
            double kvy[8] = {P->particles[1].vy - P->particles[0].vy};
            double kvz[8] = {P->particles[1].vz - P->particles[0].vz};
            double M8[8] = {Msun + pm[0], Msun, Msun, Msun, Msun, Msun, Msun, Msun};
            w512_kepler_only_c(kx, ky, kz, kvx, kvy, kvz, M8, -0.5 * dt);
            struct py_cart pt0[1] = {{pm[0], kx[0], ky[0], kz[0], kvx[0], kvy[0], kvz[0]}};
            for (int i = 0; i < 8; i++) {
                if (!cflag[i]) continue;
                n_enc++;
                py_hybrid_ias15_step(Msun, dt, 1, pt0,
                                     &Xh[i], &Yh[i], &Zh[i], &VXh[i], &VYh[i], &VZh[i]);
            }
        }
        if (s + 1 < nsteps) reb_simulation_steps(P, 1);   // 1 call advances P to t_{s + 3/2}
    }
    py_ens_sync_c(&eh);

    CHECK(n_enc > 0, "expected encounter trigger");
    struct reb_particle tp_end = {0};
    tp_end.x = Xh[0]; tp_end.y = Yh[0]; tp_end.z = Zh[0];
    tp_end.vx = VXh[0]; tp_end.vy = VYh[0]; tp_end.vz = VZh[0];
    struct reb_orbit o_hyb = reb_orbit_from_particle(1.0, tp_end, sun0);
    CHECK(fabs(o_hyb.a - o_ref.a) < 0.05,
          "single-midstep hybrid |da|=%.5g AU too large (ref=%.4f)", fabs(o_hyb.a - o_ref.a), o_ref.a);
    CHECK(fabs(o_hyb.inc - o_ref.inc) < 0.05 * DEG,
          "single-midstep hybrid |dinc|=%.5g deg too large", fabs(o_hyb.inc - o_ref.inc) / DEG);

    reb_simulation_free(ref);
    reb_simulation_free(P);
}

static double g_q2_test = 0.0, g_nx_test = 0.0, g_ny_test = 0.0, g_nz_test = 1.0;
static void j2_force_cb_test(struct reb_simulation* const r) {
    const struct reb_particle s0 = r->particles[0];
    for (int j = 1; j < r->N_active; j++) {
        double ax, ay, az;
        py_j2_accel(g_q2_test, g_nx_test, g_ny_test, g_nz_test,
                    r->particles[j].x - s0.x, r->particles[j].y - s0.y, r->particles[j].z - s0.z,
                    &ax, &ay, &az);
        r->particles[j].ax += ax; r->particles[j].ay += ay; r->particles[j].az += az;
        double f = r->particles[j].m / s0.m;
        r->particles[0].ax -= f * ax; r->particles[0].ay -= f * ay; r->particles[0].az -= f * az;
    }
}

static void test_j2js_vs_full_4giants(void) {
    // Compare full 4-giant (J+S+U+N+PY, dt=0.6 yr) vs fast_j2 (J2(J+S)+U+N+PY, dt=3.6 yr) over 3.0 Myr
    // on a real high-eccentricity TNO (a=90 AU, q=34 AU, e=0.622, i=18 deg) + Planet Y (1 M_earth, 130 AU, i=20 deg).
    struct py_cart all[16];
    int nall = py_read_ic("ic/ss_rebound523.txt", all, 16);
    CHECK(nall == 9, "expected 9 bodies");
    struct py_cart g5[5] = {all[0], all[5], all[6], all[7], all[8]};
    double inv_nx, inv_ny, inv_nz, R_inv[9];
    py_invariable_normal(g5, 5, &inv_nx, &inv_ny, &inv_nz);
    py_rot_from_normal(inv_nx, inv_ny, inv_nz, R_inv);

    const double M_py = 1.0 * M_EARTH_IN_MSUN, T_myr = 3.0;
    double Mtot5 = 0, bx = 0, by = 0, bz = 0, bvx = 0, bvy = 0, bvz = 0;
    for (int i = 0; i < 5; i++) {
        Mtot5 += g5[i].m;
        bx  += g5[i].m * g5[i].x;  by  += g5[i].m * g5[i].y;  bz  += g5[i].m * g5[i].z;
        bvx += g5[i].m * g5[i].vx; bvy += g5[i].m * g5[i].vy; bvz += g5[i].m * g5[i].vz;
    }
    bx /= Mtot5; by /= Mtot5; bz /= Mtot5; bvx /= Mtot5; bvy /= Mtot5; bvz /= Mtot5;

    struct reb_particle bary0 = {0}; bary0.m = Mtot5;
    struct reb_particle py_loc = reb_particle_from_orbit(1.0, bary0, M_py, 130.0, 0.08, 20.0 * DEG, 40.0 * DEG, 0.2, 0.5);
    py_apply_rot(R_inv, &py_loc.x, &py_loc.y, &py_loc.z);
    py_apply_rot(R_inv, &py_loc.vx, &py_loc.vy, &py_loc.vz);

    // Initialize TNO in identical BARYCENTRIC coordinates (a=95 AU, q=38 AU, i=18 deg) for both runs!
    struct reb_particle tp_loc = reb_particle_from_orbit(1.0, bary0, 0.0, 95.0, 1.0 - 38.0 / 95.0,
                                                         18.0 * DEG, 110.0 * DEG, 0.7, 1.2);
    py_apply_rot(R_inv, &tp_loc.x, &tp_loc.y, &tp_loc.z);
    py_apply_rot(R_inv, &tp_loc.vx, &tp_loc.vy, &tp_loc.vz);
    double tp_bx = bx + tp_loc.x, tp_by = by + tp_loc.y, tp_bz = bz + tp_loc.z;
    double tp_bvx = bvx + tp_loc.vx, tp_bvy = bvy + tp_loc.vy, tp_bvz = bvz + tp_loc.vz;

    // 1. Full 4-giant run (dt = 0.6 yr)
    struct py_cart m_full[6] = {g5[0], g5[1], g5[2], g5[3], g5[4],
        {M_py, bx + py_loc.x, by + py_loc.y, bz + py_loc.z,
               bvx + py_loc.vx, bvy + py_loc.vy, bvz + py_loc.vz}};
    struct reb_simulation* P1 = py_build_cart(m_full, 6, NULL, 0, 0.6, PY_WHFAST);
    P1->exact_finish_time = 0;
    // Capture heliocentric state relative to P1->particles[0] (after COM shift in py_build_cart!) at t=0:
    // Note: py_build_cart shifts m_full to COM of m_full! Let's compute heliocentric offset before stepping P1!
    double X1[8] = {tp_bx - g5[0].x}, Y1[8] = {tp_by - g5[0].y}, Z1[8] = {tp_bz - g5[0].z};
    double VX1[8] = {tp_bvx - g5[0].vx}, VY1[8] = {tp_bvy - g5[0].vy}, VZ1[8] = {tp_bvz - g5[0].vz};
    double dt1 = 0.6 * PY_YR;
    P1->dt = 0.5 * dt1; reb_simulation_steps(P1, 1); P1->dt = dt1;
    for (int i = 1; i < 8; i++) { X1[i] = 2000.0 + i; VY1[i] = sqrt(g5[0].m / X1[i]); }
    struct py_ens e1 = {8, g5[0].m, dt1, X1, Y1, Z1, VX1, VY1, VZ1, 1};
    long ns1 = (long)(T_myr * 1e6 / 0.6 + 0.5);
    for (long s = 0; s < ns1; s++) {
        double pm[5], px[5], py[5], pz[5];
        for (int j = 0; j < 5; j++) {
            pm[j] = P1->particles[1 + j].m;
            px[j] = P1->particles[1 + j].x - P1->particles[0].x;
            py[j] = P1->particles[1 + j].y - P1->particles[0].y;
            pz[j] = P1->particles[1 + j].z - P1->particles[0].z;
        }
        py_ens_step_c(&e1, 5, pm, px, py, pz);
        if (s + 1 < ns1) reb_simulation_steps(P1, 1);
    }
    py_ens_sync_c(&e1);

    // 2. fast_j2 run: fold Sun+Jupiter+Saturn into COM + exact Q2 ring, step live U+N+PY at dt = 3.6 yr.
    struct reb_orbit oJ = reb_orbit_from_particle(1.0, (struct reb_particle){.m=g5[1].m,.x=g5[1].x,.y=g5[1].y,.z=g5[1].z,.vx=g5[1].vx,.vy=g5[1].vy,.vz=g5[1].vz},
                                                       (struct reb_particle){.m=g5[0].m,.x=g5[0].x,.y=g5[0].y,.z=g5[0].z,.vx=g5[0].vx,.vy=g5[0].vy,.vz=g5[0].vz});
    struct reb_orbit oS = reb_orbit_from_particle(1.0, (struct reb_particle){.m=g5[2].m,.x=g5[2].x,.y=g5[2].y,.z=g5[2].z,.vx=g5[2].vx,.vy=g5[2].vy,.vz=g5[2].vz},
                                                       (struct reb_particle){.m=g5[0].m,.x=g5[0].x,.y=g5[0].y,.z=g5[0].z,.vx=g5[0].vx,.vy=g5[0].vy,.vz=g5[0].vz});
    double Mc = g5[0].m + g5[1].m + g5[2].m;
    struct py_cart sun_js = {
        Mc,
        (g5[0].m * g5[0].x  + g5[1].m * g5[1].x  + g5[2].m * g5[2].x)  / Mc,
        (g5[0].m * g5[0].y  + g5[1].m * g5[1].y  + g5[2].m * g5[2].y)  / Mc,
        (g5[0].m * g5[0].z  + g5[1].m * g5[1].z  + g5[2].m * g5[2].z)  / Mc,
        (g5[0].m * g5[0].vx + g5[1].m * g5[1].vx + g5[2].m * g5[2].vx) / Mc,
        (g5[0].m * g5[0].vy + g5[1].m * g5[1].vy + g5[2].m * g5[2].vy) / Mc,
        (g5[0].m * g5[0].vz + g5[1].m * g5[1].vz + g5[2].m * g5[2].vz) / Mc,
    };
    g_q2_test = 0.5 * (g5[1].m * oJ.a * oJ.a * (1.0 + 1.5 * oJ.e * oJ.e)
                     + g5[2].m * oS.a * oS.a * (1.0 + 1.5 * oS.e * oS.e));
    g_nx_test = inv_nx; g_ny_test = inv_ny; g_nz_test = inv_nz;

    struct py_cart m_j2[4] = {sun_js, g5[3], g5[4],
        {M_py, bx + py_loc.x, by + py_loc.y, bz + py_loc.z,
               bvx + py_loc.vx, bvy + py_loc.vy, bvz + py_loc.vz}};
    struct reb_simulation* P2 = py_build_cart(m_j2, 4, NULL, 0, 3.6, PY_WHFAST);
    P2->additional_forces = j2_force_cb_test;
    P2->force_is_velocity_dependent = 0;
    P2->exact_finish_time = 0;
    double X2[8] = {tp_bx - sun_js.x}, Y2[8] = {tp_by - sun_js.y}, Z2[8] = {tp_bz - sun_js.z};
    double VX2[8] = {tp_bvx - sun_js.vx}, VY2[8] = {tp_bvy - sun_js.vy}, VZ2[8] = {tp_bvz - sun_js.vz};
    double dt2 = 3.6 * PY_YR;
    P2->dt = 0.5 * dt2; reb_simulation_steps(P2, 1); P2->dt = dt2;
    for (int i = 1; i < 8; i++) { X2[i] = 2000.0 + i; VY2[i] = sqrt(Mc / X2[i]); }
    struct py_ens e2 = {8, Mc, dt2, X2, Y2, Z2, VX2, VY2, VZ2, 1};
    long ns2 = (long)(T_myr * 1e6 / 3.6 + 0.5);
    for (long s = 0; s < ns2; s++) {
        double pm[3], px[3], py[3], pz[3];
        for (int j = 0; j < 3; j++) {
            pm[j] = P2->particles[1 + j].m;
            px[j] = P2->particles[1 + j].x - P2->particles[0].x;
            py[j] = P2->particles[1 + j].y - P2->particles[0].y;
            pz[j] = P2->particles[1 + j].z - P2->particles[0].z;
        }
        py_ens_step_c(&e2, 3, pm, px, py, pz);
        double jax, jay, jaz;
        py_j2_accel(g_q2_test, inv_nx, inv_ny, inv_nz, X2[0], Y2[0], Z2[0], &jax, &jay, &jaz);
        VX2[0] += dt2 * jax; VY2[0] += dt2 * jay; VZ2[0] += dt2 * jaz;
        if (s + 1 < ns2) reb_simulation_steps(P2, 1);
    }
    py_ens_sync_c(&e2);

    struct reb_particle c_bary = {0}; c_bary.m = Mtot5 + M_py;
    struct reb_orbit otp1 = reb_orbit_from_particle(1.0, (struct reb_particle){
        .x=P1->particles[0].x+X1[0], .y=P1->particles[0].y+Y1[0], .z=P1->particles[0].z+Z1[0],
        .vx=P1->particles[0].vx+VX1[0], .vy=P1->particles[0].vy+VY1[0], .vz=P1->particles[0].vz+VZ1[0]}, c_bary);
    struct reb_orbit otp2 = reb_orbit_from_particle(1.0, (struct reb_particle){
        .x=P2->particles[0].x+X2[0], .y=P2->particles[0].y+Y2[0], .z=P2->particles[0].z+Z2[0],
        .vx=P2->particles[0].vx+VX2[0], .vy=P2->particles[0].vy+VY2[0], .vz=P2->particles[0].vz+VZ2[0]}, c_bary);
    double h1m = sqrt(otp1.hvec.x*otp1.hvec.x + otp1.hvec.y*otp1.hvec.y + otp1.hvec.z*otp1.hvec.z);
    double h2m = sqrt(otp2.hvec.x*otp2.hvec.x + otp2.hvec.y*otp2.hvec.y + otp2.hvec.z*otp2.hvec.z);
    double ang_tp = py_plane_tilt_to(otp1.hvec.x/h1m, otp1.hvec.y/h1m, otp1.hvec.z/h1m,
                                     otp2.hvec.x/h2m, otp2.hvec.y/h2m, otp2.hvec.z/h2m) / DEG;

    struct reb_orbit opy1 = reb_orbit_from_particle(1.0, P1->particles[5], P1->particles[0]);
    struct reb_orbit opy2 = reb_orbit_from_particle(1.0, P2->particles[3], P2->particles[0]);
    double p1m = sqrt(opy1.hvec.x*opy1.hvec.x + opy1.hvec.y*opy1.hvec.y + opy1.hvec.z*opy1.hvec.z);
    double p2m = sqrt(opy2.hvec.x*opy2.hvec.x + opy2.hvec.y*opy2.hvec.y + opy2.hvec.z*opy2.hvec.z);
    double ang_py = py_plane_tilt_to(opy1.hvec.x/p1m, opy1.hvec.y/p1m, opy1.hvec.z/p1m,
                                     opy2.hvec.x/p2m, opy2.hvec.y/p2m, opy2.hvec.z/p2m) / DEG;

    CHECK(ang_tp < 1.5 && fabs(otp1.inc - otp2.inc) / DEG < 0.20,
          "fast_j2 vs full 4-giant TNO diverged: ang=%.3f deg, dinc=%.3f deg",
          ang_tp, fabs(otp1.inc - otp2.inc) / DEG);
    CHECK(ang_py < 0.1, "fast_j2 vs full 4-giant Planet Y orbit normal diverged by %.3f deg over 3 Myr", ang_py);

    reb_simulation_free(P1);
    reb_simulation_free(P2);
}

int main(void) {
    test_bessel_i0();
    test_siraj_mle_sky_bias_free();
    test_corot_vs_inertial_precession();
    test_table1_catalog_integrity();
    test_single_midstep_hybrid_encounter();
    test_j2js_vs_full_4giants();
    return CHECK_DONE("realq");
}
