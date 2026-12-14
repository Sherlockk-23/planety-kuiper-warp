// planety_trace1clone.c: Single-realization 1-Gyr hybrid symplectic/IAS15 N-body time-series tracer
// outputting exact Siraj, Chyba & Tremaine (2025) conditional von Mises likelihood-ratio s(t),
// fitted warp tilt i0(t), and nodal misalignment |Delta Omega(t)| every 1.0 Myr (0..1000 Myr).
#include "planety.h"
#include "py_ens.h"
#include "w512.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define M_EARTH_IN_MSUN 3.0034896e-6
#define DEG (M_PI / 180.0)
#define N_Z1_PER_CLONE  18
#define N_T1_PER_CLONE  PY_N_SIRAJ_TABLE1   // 46
#define N_TOT           (N_Z1_PER_CLONE + N_T1_PER_CLONE)   // 64 (exact multiple of 8)

static double urand(uint64_t* s) {
    *s += 0x9E3779B97F4A7C15ull;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return (z >> 11) * (1.0 / 9007199254740992.0);
}

static double sample_vmf_inc(uint64_t* s, double gamma) {
    double u = urand(s);
    if (u < 1e-15) u = 1e-15;
    double cth = 1.0 + log(u + (1.0 - u) * exp(-2.0 * gamma)) / gamma;
    if (cth < -1.0) cth = -1.0;
    if (cth >  1.0) cth =  1.0;
    return acos(cth);
}

static void park_lane(double Msun, int idx,
                      double* x, double* y, double* z, double* vx, double* vy, double* vz) {
    double r = 2000.0 + (double)(idx % 256);
    x[idx] = r; y[idx] = 0.0; z[idx] = 0.0;
    vx[idx] = 0.0; vy[idx] = sqrt(Msun / r); vz[idx] = 0.0;
}

static double g_q2 = 0.0, g_j2_nx = 0.0, g_j2_ny = 0.0, g_j2_nz = 1.0;
static void j2_force_cb(struct reb_simulation* const r) {
    const struct reb_particle s0 = r->particles[0];
    for (int j = 1; j < r->N_active; j++) {
        double ax, ay, az;
        py_j2_accel(g_q2, g_j2_nx, g_j2_ny, g_j2_nz,
                    r->particles[j].x - s0.x, r->particles[j].y - s0.y, r->particles[j].z - s0.z,
                    &ax, &ay, &az);
        r->particles[j].ax += ax; r->particles[j].ay += ay; r->particles[j].az += az;
        double f = r->particles[j].m / s0.m;
        r->particles[0].ax -= f * ax; r->particles[0].ay -= f * ay; r->particles[0].az -= f * az;
    }
}

static double wrap_axis_diff_deg(double om1_deg, double om2_deg) {
    double d = fmod(fabs(om1_deg - om2_deg), 180.0);
    if (d > 90.0) d = 180.0 - d;
    return d;
}

int main(int argc, char** argv) {
    if (argc < 10) {
        fprintf(stderr, "usage: %s M_earth a_AU e inc_deg Omega_deg T_Myr dt_out_Myr seed out [ic] [full|fast_j2]\n", argv[0]);
        return 2;
    }
    double M_earth = atof(argv[1]);
    double M_py = M_earth * M_EARTH_IN_MSUN;
    double a_py = atof(argv[2]), e_py = atof(argv[3]);
    double inc_py = atof(argv[4]) * DEG, Om_py = atof(argv[5]) * DEG;
    double T_myr = atof(argv[6]);
    double dt_out_myr = atof(argv[7]);
    uint64_t seed = strtoull(argv[8], NULL, 10);
    const char* out_path = argv[9];
    const char* ic = argc > 10 ? argv[10] : "ic/ss_rebound523.txt";
    int fast_j2 = !(argc > 11 && strcmp(argv[11], "full") == 0);

    struct py_cart all[16];
    int nall = py_read_ic(ic, all, 16);
    if (nall != 9) { fprintf(stderr, "expected 9 bodies, got %d\n", nall); return 2; }
    struct py_cart giants[5] = {all[0], all[5], all[6], all[7], all[8]};
    double Msun = giants[0].m;

    double inv_nx, inv_ny, inv_nz, R_inv[9];
    py_invariable_normal(giants, 5, &inv_nx, &inv_ny, &inv_nz);
    py_rot_from_normal(inv_nx, inv_ny, inv_nz, R_inv);

    double M_bary5 = 0.0, b5x = 0, b5y = 0, b5z = 0, b5vx = 0, b5vy = 0, b5vz = 0;
    for (int i = 0; i < 5; i++) {
        M_bary5 += giants[i].m;
        b5x  += giants[i].m * giants[i].x;  b5y  += giants[i].m * giants[i].y;  b5z  += giants[i].m * giants[i].z;
        b5vx += giants[i].m * giants[i].vx; b5vy += giants[i].m * giants[i].vy; b5vz += giants[i].m * giants[i].vz;
    }
    b5x /= M_bary5; b5y /= M_bary5; b5z /= M_bary5;
    b5vx /= M_bary5; b5vy /= M_bary5; b5vz /= M_bary5;
    struct reb_particle bary_ref = {0};
    bary_ref.m = M_bary5 + M_py;

    struct py_cart mass[6];
    int nmass = 5, py_idx = 5, has_py = (M_py > 0.0);
    if (!fast_j2) {
        for (int i = 0; i < 5; i++) mass[i] = giants[i];
        nmass = 5; py_idx = 5;
    } else {
        struct reb_particle p0 = {.m=giants[0].m,.x=giants[0].x,.y=giants[0].y,.z=giants[0].z,.vx=giants[0].vx,.vy=giants[0].vy,.vz=giants[0].vz};
        struct reb_particle pJ = {.m=giants[1].m,.x=giants[1].x,.y=giants[1].y,.z=giants[1].z,.vx=giants[1].vx,.vy=giants[1].vy,.vz=giants[1].vz};
        struct reb_particle pS = {.m=giants[2].m,.x=giants[2].x,.y=giants[2].y,.z=giants[2].z,.vx=giants[2].vx,.vy=giants[2].vy,.vz=giants[2].vz};
        struct reb_orbit oJ = reb_orbit_from_particle(1.0, pJ, p0);
        struct reb_orbit oS = reb_orbit_from_particle(1.0, pS, p0);
        Msun = giants[0].m + giants[1].m + giants[2].m;
        mass[0].m  = Msun;
        mass[0].x  = (giants[0].m * giants[0].x  + giants[1].m * giants[1].x  + giants[2].m * giants[2].x)  / Msun;
        mass[0].y  = (giants[0].m * giants[0].y  + giants[1].m * giants[1].y  + giants[2].m * giants[2].y)  / Msun;
        mass[0].z  = (giants[0].m * giants[0].z  + giants[1].m * giants[1].z  + giants[2].m * giants[2].z)  / Msun;
        mass[0].vx = (giants[0].m * giants[0].vx + giants[1].m * giants[1].vx + giants[2].m * giants[2].vx) / Msun;
        mass[0].vy = (giants[0].m * giants[0].vy + giants[1].m * giants[1].vy + giants[2].m * giants[2].vy) / Msun;
        mass[0].vz = (giants[0].m * giants[0].vz + giants[1].m * giants[1].vz + giants[2].m * giants[2].vz) / Msun;
        mass[1] = giants[3];
        mass[2] = giants[4];
        nmass = 3; py_idx = 3;
        g_q2 = 0.5 * (giants[1].m * oJ.a * oJ.a * (1.0 + 1.5 * oJ.e * oJ.e)
                    + giants[2].m * oS.a * oS.a * (1.0 + 1.5 * oS.e * oS.e));
        g_j2_nx = inv_nx; g_j2_ny = inv_ny; g_j2_nz = inv_nz;
    }
    if (has_py) {
        struct reb_particle b5_ref = {0}; b5_ref.m = M_bary5;
        struct reb_particle py_loc = reb_particle_from_orbit(1.0, b5_ref, M_py, a_py, e_py, inc_py, Om_py, 0.0, 0.0);
        py_apply_rot(R_inv, &py_loc.x, &py_loc.y, &py_loc.z);
        py_apply_rot(R_inv, &py_loc.vx, &py_loc.vy, &py_loc.vz);
        mass[nmass].m  = M_py;
        mass[nmass].x  = b5x  + py_loc.x;
        mass[nmass].y  = b5y  + py_loc.y;
        mass[nmass].z  = b5z  + py_loc.z;
        mass[nmass].vx = b5vx + py_loc.vx;
        mass[nmass].vy = b5vy + py_loc.vy;
        mass[nmass].vz = b5vz + py_loc.vz;
        nmass++;
    }
    double c0_dx = b5x - mass[0].x, c0_dy = b5y - mass[0].y, c0_dz = b5z - mass[0].z;
    double c0_dvx = b5vx - mass[0].vx, c0_dvy = b5vy - mass[0].vy, c0_dvz = b5vz - mass[0].vz;
    int np = nmass - 1;

    const double dt_yr = fast_j2 ? 3.6 : 0.6, dt = dt_yr * PY_YR;
    struct reb_simulation* P = py_build_cart(mass, nmass, NULL, 0, dt_yr, PY_WHFAST);
    if (fast_j2) {
        P->additional_forces = j2_force_cb;
        P->force_is_velocity_dependent = 0;
    }
    P->exact_finish_time = 0;
    P->dt = 0.5 * dt;
    reb_simulation_steps(P, 1);
    P->dt = dt;

    double rcrit2[PY_ENS_MAXPERT] = {0};
    for (int j = 0; j < np; j++) {
        struct reb_orbit oj = reb_orbit_from_particle(1.0, P->particles[1 + j], P->particles[0]);
        double rh = oj.a * cbrt(P->particles[1 + j].m / (3.0 * Msun));
        double rc = 3.0 * rh;
        rcrit2[j] = rc * rc;
    }

    int nt = N_TOT;
    double* buf = calloc((size_t)(6 * nt), sizeof(double));
    double *x = buf, *y = x + nt, *z = y + nt;
    double *vx = z + nt, *vy = vx + nt, *vz = vy + nt;
    uint8_t* alive = calloc((size_t)nt, sizeof(uint8_t));
    uint8_t* cflag = calloc((size_t)nt, sizeof(uint8_t));

    double t1_inc_inv[PY_N_SIRAJ_TABLE1];
    for (int j = 0; j < PY_N_SIRAJ_TABLE1; j++) {
        double ie = PY_SIRAJ_TABLE1[j].inc_ecl_deg * DEG;
        double Oe = PY_SIRAJ_TABLE1[j].Om_ecl_deg * DEG;
        double jx = sin(ie) * sin(Oe), jy = -sin(ie) * cos(Oe), jz = cos(ie);
        double c = jx * inv_nx + jy * inv_ny + jz * inv_nz;
        if (c > 1.0) c = 1.0; else if (c < -1.0) c = -1.0;
        t1_inc_inv[j] = acos(c);
    }

    for (int m = 0; m < N_Z1_PER_CLONE; m++) {
        int k = m;
        double a = 50.0 + 30.0 * urand(&seed);
        double qmax = a * 0.92 < 48.0 ? a * 0.92 : 48.0;
        double q = 30.5 + (qmax - 30.5) * urand(&seed);
        double e = 1.0 - q / a;
        double inc = sample_vmf_inc(&seed, 20.0);
        double Om = 2.0 * M_PI * urand(&seed);
        double om = 2.0 * M_PI * urand(&seed);
        double f  = 2.0 * M_PI * urand(&seed);
        struct reb_particle tp = reb_particle_from_orbit(1.0, bary_ref, 0.0, a, e, inc, Om, om, f);
        py_apply_rot(R_inv, &tp.x, &tp.y, &tp.z);
        py_apply_rot(R_inv, &tp.vx, &tp.vy, &tp.vz);
        x[k] = tp.x + c0_dx; y[k] = tp.y + c0_dy; z[k] = tp.z + c0_dz;
        vx[k] = tp.vx + c0_dvx; vy[k] = tp.vy + c0_dvy; vz[k] = tp.vz + c0_dvz;
        alive[k] = 1;
    }
    for (int j = 0; j < PY_N_SIRAJ_TABLE1; j++) {
        int k = N_Z1_PER_CLONE + j;
        double a = PY_SIRAJ_TABLE1[j].a;
        double q = PY_SIRAJ_TABLE1[j].q;
        double e = 1.0 - q / a;
        double inc = t1_inc_inv[j];
        double Om = 2.0 * M_PI * urand(&seed);
        double om = 2.0 * M_PI * urand(&seed);
        double f  = 2.0 * M_PI * urand(&seed);
        struct reb_particle tp = reb_particle_from_orbit(1.0, bary_ref, 0.0, a, e, inc, Om, om, f);
        py_apply_rot(R_inv, &tp.x, &tp.y, &tp.z);
        py_apply_rot(R_inv, &tp.vx, &tp.vy, &tp.vz);
        x[k] = tp.x + c0_dx; y[k] = tp.y + c0_dy; z[k] = tp.z + c0_dz;
        vx[k] = tp.vx + c0_dvx; vy[k] = tp.vy + c0_dvy; vz[k] = tp.vz + c0_dvz;
        alive[k] = 1;
    }

    struct py_ens ens = {.n = nt, .Msun = Msun, .dt = dt, .synchronized = 1,
                         .x = x, .y = y, .z = z, .vx = vx, .vy = vy, .vz = vz};

    long total_steps = (long)(T_myr * 1.0e6 / dt_yr + 0.5);
    long out_steps = (long)(dt_out_myr * 1.0e6 / dt_yr + 0.5);
    if (out_steps < 1) out_steps = 1;

    FILE* f = fopen(out_path, "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", out_path); return 2; }
    fprintf(f, "t_Myr\tn_80_200\ts_80_200\ti0_80_200_deg\tOm0_80_200_deg\tpy_Om_deg\tdOm_axis_deg\tn_80_400\ts_80_400\ti0_80_400_deg\n");

    double pm[PY_ENS_MAXPERT], px[PY_ENS_MAXPERT], py[PY_ENS_MAXPERT], pz[PY_ENS_MAXPERT];

    for (long s = 0; s <= total_steps; s++) {
        if ((s % out_steps) == 0) {
            py_ens_sync_c(&ens);
            double py_Om_deg = 0.0;
            if (has_py) {
                struct reb_orbit oy = reb_orbit_from_particle(1.0, P->particles[py_idx], P->particles[0]);
                double hx = oy.hvec.x, hy = oy.hvec.y, hz = oy.hvec.z;
                double hm = sqrt(hx * hx + hy * hy + hz * hz);
                if (hm > 0.0) { hx /= hm; hy /= hm; hz /= hm; }
                py_apply_rot_t(R_inv, &hx, &hy, &hz);
                py_Om_deg = atan2(hx, -hy) / DEG;
            }
            double s0x = P->particles[0].x, s0y = P->particles[0].y, s0z = P->particles[0].z;
            double s0vx = P->particles[0].vx, s0vy = P->particles[0].vy, s0vz = P->particles[0].vz;
            double rx1[64], ry1[64], rz1[64], jx1[64], jy1[64], jz1[64];
            double rx2[64], ry2[64], rz2[64], jx2[64], jy2[64], jz2[64];
            int n1 = 0, n2 = 0;
            for (int k = 0; k < nt; k++) {
                if (!alive[k]) continue;
                double bx_k = s0x + x[k], by_k = s0y + y[k], bz_k = s0z + z[k];
                double r2 = bx_k * bx_k + by_k * by_k + bz_k * bz_k;
                struct reb_particle tp = {0};
                tp.x = bx_k; tp.y = by_k; tp.z = bz_k;
                tp.vx = s0vx + vx[k]; tp.vy = s0vy + vy[k]; tp.vz = s0vz + vz[k];
                struct reb_orbit o = reb_orbit_from_particle(1.0, tp, bary_ref);
                double q = o.a * (1.0 - o.e);
                if (!(r2 < 1.0e6) || o.a <= 0.0 || o.a > 1200.0 || o.e >= 0.995 || q < 5.0) {
                    alive[k] = 0;
                    park_lane(Msun, k, x, y, z, vx, vy, vz);
                    continue;
                }
                if (q <= 30.0 || o.a < 80.0 || o.a >= 400.0) continue;
                double hm = sqrt(o.hvec.x * o.hvec.x + o.hvec.y * o.hvec.y + o.hvec.z * o.hvec.z);
                if (hm <= 0.0) continue;
                double hx = o.hvec.x / hm, hy = o.hvec.y / hm, hz = o.hvec.z / hm;
                py_apply_rot_t(R_inv, &hx, &hy, &hz);
                double rm = sqrt(r2);
                double rxl = bx_k / rm, ryl = by_k / rm, rzl = bz_k / rm;
                py_apply_rot_t(R_inv, &rxl, &ryl, &rzl);
                if (o.a < 200.0) {
                    rx1[n1] = rxl; ry1[n1] = ryl; rz1[n1] = rzl;
                    jx1[n1] = hx;  jy1[n1] = hy;  jz1[n1] = hz;
                    n1++;
                }
                rx2[n2] = rxl; ry2[n2] = ryl; rz2[n2] = rzl;
                jx2[n2] = hx;  jy2[n2] = hy;  jz2[n2] = hz;
                n2++;
            }
            struct py_mle_res m1 = py_siraj_mle(n1, rx1, ry1, rz1, jx1, jy1, jz1);
            struct py_mle_res m2 = py_siraj_mle(n2, rx2, ry2, rz2, jx2, jy2, jz2);
            double om1 = m1.Omega_ref / DEG;
            double dom = wrap_axis_diff_deg(om1, py_Om_deg);
            double t_now = (double)s * dt_yr * 1.0e-6;
            fprintf(f, "%.2f\t%d\t%.4f\t%.3f\t%.2f\t%.2f\t%.2f\t%d\t%.4f\t%.3f\n",
                    t_now, n1, m1.snr_sigma, m1.tilt_ref / DEG, om1, py_Om_deg, dom,
                    n2, m2.snr_sigma, m2.tilt_ref / DEG);
            if ((s % (out_steps * 100)) == 0) fflush(f);
        }
        if (s == total_steps) break;

        double smx = P->particles[0].x, smy = P->particles[0].y, smz = P->particles[0].z;
        for (int j = 0; j < np; j++) {
            pm[j] = P->particles[1 + j].m;
            px[j] = P->particles[1 + j].x - smx;
            py[j] = P->particles[1 + j].y - smy;
            pz[j] = P->particles[1 + j].z - smz;
        }
        int nc = py_ens_step_ex_c(&ens, np, pm, px, py, pz, rcrit2, cflag);
        if (fast_j2) {
            for (int k = 0; k < nt; k++) {
                if (!alive[k] || (nc > 0 && cflag[k])) continue;
                double jax, jay, jaz;
                py_j2_accel(g_q2, inv_nx, inv_ny, inv_nz, x[k], y[k], z[k], &jax, &jay, &jaz);
                vx[k] += dt * jax; vy[k] += dt * jay; vz[k] += dt * jaz;
            }
        }
        if (nc > 0) {
            double kx[8] = {0}, ky[8] = {0}, kz[8] = {0}, kvx[8] = {0}, kvy[8] = {0}, kvz[8] = {0}, M8[8];
            double s0vx = P->particles[0].vx, s0vy = P->particles[0].vy, s0vz = P->particles[0].vz;
            for (int i = 0; i < 8; i++) M8[i] = Msun;
            for (int j = 0; j < np; j++) {
                kx[j] = px[j]; ky[j] = py[j]; kz[j] = pz[j];
                kvx[j] = P->particles[1 + j].vx - s0vx;
                kvy[j] = P->particles[1 + j].vy - s0vy;
                kvz[j] = P->particles[1 + j].vz - s0vz;
                M8[j] = Msun + pm[j];
            }
            w512_kepler_only_c(kx, ky, kz, kvx, kvy, kvz, M8, -0.5 * dt);
            struct py_cart pt0[PY_ENS_MAXPERT];
            for (int j = 0; j < np; j++) {
                pt0[j].m = pm[j];
                pt0[j].x = kx[j]; pt0[j].y = ky[j]; pt0[j].z = kz[j];
                pt0[j].vx = kvx[j]; pt0[j].vy = kvy[j]; pt0[j].vz = kvz[j];
            }
            for (int k = 0; k < nt; k++) {
                if (!cflag[k]) continue;
                if (!alive[k]) { park_lane(Msun, k, x, y, z, vx, vy, vz); continue; }
                py_hybrid_ias15_step(Msun, dt, np, pt0, &x[k], &y[k], &z[k], &vx[k], &vy[k], &vz[k]);
                if (fast_j2) {
                    double jax, jay, jaz;
                    py_j2_accel(g_q2, inv_nx, inv_ny, inv_nz, x[k], y[k], z[k], &jax, &jay, &jaz);
                    vx[k] += dt * jax; vy[k] += dt * jay; vz[k] += dt * jaz;
                }
            }
        }
        reb_simulation_steps(P, 1);
    }

    fclose(f);
    free(buf); free(alive); free(cflag);
    reb_simulation_free(P);
    return 0;
}
