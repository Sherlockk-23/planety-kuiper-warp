// planety_verdict.c: Four-Zone Sandwich Warp + Cold-Classical Heating + Hill-Sphere Scattering
// Crucial-Experiment runner for the Planet Y hypothesis (Siraj, Chyba & Tremaine 2025).
//
// Evaluates one Planet Y parameter point on a stratified four-zone Kuiper-belt chunk initialized
// around the giant planets' true invariable plane:
//   Zone 0: [42,  47) AU  Cold Classical belt (primordial razor-thin disk, i_free in [0.2, 1.8] deg)
//   Zone 1: [50,  80) AU  Inner distant belt  (observed unwarped)
//   Zone 2: [80, 200) AU  Target warped belt  (observed ~15 deg warp; sub-bins 80-120, 120-160, 160-200)
//   Zone 3: [200,400) AU  Outer distant belt  (observed returning toward invariable plane)
//
// Uses the vectorized ensemble MVS propagator (SVE on ARM compute nodes when built with SVE=1,
// portable C otherwise) for the >99.9% distant steps and seamlessly branches single lanes into
// adaptive 15th-order IAS15 whenever |r - r_pert| < 5 * R_Hill.
//
// Usage: planety_verdict M_earth a_AU e inc_deg Omega_deg T_Myr n_per_zone seed out [ic_path]
#include "planety.h"
#include "py_ens.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define M_EARTH_IN_MSUN 3.0034896e-6
#define DEG (M_PI / 180.0)

#ifdef PY_USE_SVE
#define STEP_EX py_ens_step_ex_sve
#define SYNC_ENS py_ens_sync_sve
#define BACKEND_NAME "sve"
#else
#define STEP_EX py_ens_step_ex_c
#define SYNC_ENS py_ens_sync_c
#define BACKEND_NAME "c"
#endif

static double urand(uint64_t* s) {
    *s += 0x9E3779B97F4A7C15ull;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return (z >> 11) * (1.0 / 9007199254740992.0);
}

static void park_lane(double Msun, int idx,
                      double* x, double* y, double* z, double* vx, double* vy, double* vz) {
    double r = 2000.0 + (double)(idx % 256);
    x[idx] = r; y[idx] = 0.0; z[idx] = 0.0;
    vx[idx] = 0.0; vy[idx] = sqrt(Msun / r); vz[idx] = 0.0;
}

int main(int argc, char** argv) {
    if (argc < 10) {
        fprintf(stderr,
                "usage: %s M_earth a_AU e inc_deg Omega_deg T_Myr n_per_zone seed out [ic]\n",
                argv[0]);
        return 2;
    }
    double M_earth = atof(argv[1]);
    double M_py = M_earth * M_EARTH_IN_MSUN;
    double a_py = atof(argv[2]), e_py = atof(argv[3]);
    double inc_py = atof(argv[4]) * DEG, Om_py = atof(argv[5]) * DEG;
    double T_myr = atof(argv[6]);
    int npz = atoi(argv[7]);
    if (npz <= 0) { fprintf(stderr, "verdict: n_per_zone must be > 0\n"); return 2; }
    uint64_t seed = strtoull(argv[8], NULL, 10);
    const char* out = argv[9];
    const char* ic = argc > 10 ? argv[10] : "ic/ss_rebound523.txt";

    struct py_cart all[16];
    int nall = py_read_ic(ic, all, 16);
    if (nall != 9) { fprintf(stderr, "verdict: expected 9 bodies, got %d\n", nall); return 2; }
    struct py_cart giants[5] = {all[0], all[5], all[6], all[7], all[8]};
    double Msun = giants[0].m;

    // Reference invariable plane of Sun + 4 giant planets (before adding Planet Y).
    double inv_nx, inv_ny, inv_nz, R_inv[9];
    py_invariable_normal(giants, 5, &inv_nx, &inv_ny, &inv_nz);
    py_rot_from_normal(inv_nx, inv_ny, inv_nz, R_inv);

    // Build perturber simulation (Sun + 4 giants + optional Planet Y tilted relative to invariable plane).
    struct reb_particle sun_ref = {0};
    sun_ref.m = Msun;
    struct py_cart mass[6];
    for (int i = 0; i < 5; i++) mass[i] = giants[i];
    int nmass = 5;
    if (M_py > 0.0) {
        struct reb_particle py_loc = reb_particle_from_orbit(1.0, sun_ref, M_py,
                                                             a_py, e_py, inc_py, Om_py, 0.0, 0.0);
        py_apply_rot(R_inv, &py_loc.x, &py_loc.y, &py_loc.z);
        py_apply_rot(R_inv, &py_loc.vx, &py_loc.vy, &py_loc.vz);
        mass[5].m  = M_py;
        mass[5].x  = giants[0].x  + py_loc.x;
        mass[5].y  = giants[0].y  + py_loc.y;
        mass[5].z  = giants[0].z  + py_loc.z;
        mass[5].vx = giants[0].vx + py_loc.vx;
        mass[5].vy = giants[0].vy + py_loc.vy;
        mass[5].vz = giants[0].vz + py_loc.vz;
        nmass = 6;
    }
    int np = nmass - 1;

    const double dt_yr = 0.4, dt = dt_yr * PY_YR;
    // Step perturbers at exact half-steps (0.2 yr) with exact_finish_time=0 to eliminate fractional IAS15 calls.
    struct reb_simulation* P = py_build_cart(mass, nmass, NULL, 0, 0.5 * dt_yr, PY_WHFAST);
    P->exact_finish_time = 0;

    // Hill-sphere close-encounter squared radii (Chambers 1999 standard 3 * R_Hill) for giants + Planet Y.
    double rcrit2[PY_ENS_MAXPERT] = {0};
    for (int j = 0; j < np; j++) {
        struct reb_orbit oj = reb_orbit_from_particle(1.0, P->particles[1 + j], P->particles[0]);
        double rh = oj.a * cbrt(P->particles[1 + j].m / (3.0 * Msun));
        double rc = 3.0 * rh;
        rcrit2[j] = rc * rc;
    }

    // Stratified 4-zone initialization in the giant planets' invariable plane.
    const struct { double alo, ahi, elo, ehi, ilo_deg, ihi_deg; } Z[4] = {
        { 42.0,  47.0, 0.01, 0.06, 0.2, 1.8},   // Zone 0: Cold Classical KBOs
        { 50.0,  80.0, 0.05, 0.20, 1.0, 4.0},   // Zone 1: Inner unwarped belt
        { 80.0, 200.0, 0.05, 0.25, 1.0, 4.0},   // Zone 2: Target 15-deg warped belt
        {200.0, 400.0, 0.05, 0.30, 1.0, 4.0},   // Zone 3: Outer belt
    };
    int nt = 4 * npz;
    int npad = (nt + 7) / 8 * 8;

    double* buf = calloc((size_t)(6 * npad), sizeof(double));
    double *x = buf, *y = x + npad, *z = y + npad;
    double *vx = z + npad, *vy = vx + npad, *vz = vy + npad;
    double* a0 = calloc((size_t)nt, sizeof(double));
    double* ax = calloc((size_t)nt, sizeof(double));
    double* ay = calloc((size_t)nt, sizeof(double));
    double* az = calloc((size_t)nt, sizeof(double));
    uint8_t* alive = calloc((size_t)nt, sizeof(uint8_t));
    long* enc_cnt = calloc((size_t)nt, sizeof(long));
    uint8_t* cflag = calloc((size_t)npad, sizeof(uint8_t));

    for (int zidx = 0; zidx < 4; zidx++) {
        for (int m = 0; m < npz; m++) {
            int k = zidx * npz + m;
            double a = Z[zidx].alo + (Z[zidx].ahi - Z[zidx].alo) * urand(&seed);
            double e = Z[zidx].elo + (Z[zidx].ehi - Z[zidx].elo) * urand(&seed);
            double inc = (Z[zidx].ilo_deg + (Z[zidx].ihi_deg - Z[zidx].ilo_deg) * urand(&seed)) * DEG;
            double Om = 2.0 * M_PI * urand(&seed);
            double om = 2.0 * M_PI * urand(&seed);
            double f  = 2.0 * M_PI * urand(&seed);
            struct reb_particle tp = reb_particle_from_orbit(1.0, sun_ref, 0.0, a, e, inc, Om, om, f);
            py_apply_rot(R_inv, &tp.x, &tp.y, &tp.z);
            py_apply_rot(R_inv, &tp.vx, &tp.vy, &tp.vz);
            x[k] = tp.x; y[k] = tp.y; z[k] = tp.z;
            vx[k] = tp.vx; vy[k] = tp.vy; vz[k] = tp.vz;
            a0[k] = a;
            alive[k] = 1;
        }
    }
    for (int k = nt; k < npad; k++) park_lane(Msun, k, x, y, z, vx, vy, vz);

    struct py_ens ens = {.n = npad, .Msun = Msun, .dt = dt, .synchronized = 1,
                         .x = x, .y = y, .z = z, .vx = vx, .vy = vy, .vz = vz};

    long total_steps = (long)(T_myr * 1.0e6 / dt_yr + 0.5);
    long sample_steps = (long)(2000.0 / dt_yr + 0.5);   // sample & check ejection every 2000 yr
    if (sample_steps < 1) sample_steps = 1;
    // Accumulate the forced plane over the second half [T/2, T] so converged precession dominates.
    long avg_start_step = total_steps / 2;
    long nsamp = 0, total_enc = 0;

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    double pm[PY_ENS_MAXPERT], px[PY_ENS_MAXPERT], py[PY_ENS_MAXPERT], pz[PY_ENS_MAXPERT];
    struct py_cart pt0[PY_ENS_MAXPERT];

    for (long s = 0; s < total_steps; s++) {
        double s0x = P->particles[0].x, s0y = P->particles[0].y, s0z = P->particles[0].z;
        double s0vx = P->particles[0].vx, s0vy = P->particles[0].vy, s0vz = P->particles[0].vz;
        for (int j = 0; j < np; j++) {
            pt0[j].m  = P->particles[1 + j].m;
            pt0[j].x  = P->particles[1 + j].x  - s0x;
            pt0[j].y  = P->particles[1 + j].y  - s0y;
            pt0[j].z  = P->particles[1 + j].z  - s0z;
            pt0[j].vx = P->particles[1 + j].vx - s0vx;
            pt0[j].vy = P->particles[1 + j].vy - s0vy;
            pt0[j].vz = P->particles[1 + j].vz - s0vz;
        }

        reb_simulation_steps(P, 1);   // t_{s + 1/2}
        double smx = P->particles[0].x, smy = P->particles[0].y, smz = P->particles[0].z;
        for (int j = 0; j < np; j++) {
            pm[j] = P->particles[1 + j].m;
            px[j] = P->particles[1 + j].x - smx;
            py[j] = P->particles[1 + j].y - smy;
            pz[j] = P->particles[1 + j].z - smz;
        }

        int nc = STEP_EX(&ens, np, pm, px, py, pz, rcrit2, cflag);
        if (nc > 0) {
            for (int k = 0; k < nt; k++) {
                if (!cflag[k]) continue;
                if (!alive[k]) { park_lane(Msun, k, x, y, z, vx, vy, vz); continue; }
                enc_cnt[k]++;
                total_enc++;
                py_hybrid_ias15_step(Msun, dt, np, pt0,
                                     &x[k], &y[k], &z[k], &vx[k], &vy[k], &vz[k]);
            }
        }
        reb_simulation_steps(P, 1);   // t_{s + 1}

        if ((s + 1) % sample_steps == 0 || s + 1 == total_steps) {
            SYNC_ENS(&ens);
            int do_avg = ((s + 1) >= avg_start_step);
            if (do_avg) nsamp++;
            for (int k = 0; k < nt; k++) {
                if (!alive[k]) continue;
                double r2 = x[k] * x[k] + y[k] * y[k] + z[k] * z[k];
                struct reb_particle tp = {0};
                tp.x = x[k]; tp.y = y[k]; tp.z = z[k];
                tp.vx = vx[k]; tp.vy = vy[k]; tp.vz = vz[k];
                struct reb_orbit o = reb_orbit_from_particle(1.0, tp, sun_ref);
                double q = o.a * (1.0 - o.e);
                // Scattered out / unbound / inner-giant-crossing check.
                if (!(r2 < 1.0e6) || o.a <= 0.0 || o.a > 1000.0 || o.e >= 0.99 || q < 5.0) {
                    alive[k] = 0;
                    park_lane(Msun, k, x, y, z, vx, vy, vz);
                    continue;
                }
                if (do_avg) {
                    double hm = sqrt(o.hvec.x * o.hvec.x + o.hvec.y * o.hvec.y + o.hvec.z * o.hvec.z);
                    if (hm > 0.0) {
                        ax[k] += o.hvec.x / hm;
                        ay[k] += o.hvec.y / hm;
                        az[k] += o.hvec.z / hm;
                    }
                }
            }
        }
    }
    SYNC_ENS(&ens);

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double csec = (ts1.tv_sec - ts0.tv_sec) + (ts1.tv_nsec - ts0.tv_nsec) * 1e-9;

    const double bins[][2] = {
        {42.0,  47.0},   // Zone 0: Cold Classical razor-thin disk
        {50.0,  80.0},   // Zone 1: Inner flat zone
        {80.0, 200.0},   // Zone 2: Target 15-deg warped zone (full)
        {200.0, 400.0},  // Zone 3: Outer flat zone
        {80.0, 120.0},   // Zone 2a sub-bin
        {120.0, 160.0},  // Zone 2b sub-bin
        {160.0, 200.0},  // Zone 2c sub-bin
    };

    FILE* f = fopen(out, "w");
    if (!f) { fprintf(stderr, "verdict: cannot write %s\n", out); return 2; }
    fprintf(f, "# backend=%s M_earth=%g a_py=%g e_py=%g inc_py_deg=%g Omega_py_deg=%g "
               "T_Myr=%g npz=%d nsamp=%ld total_enc=%ld inv_n=(%.8f,%.8f,%.8f) core_s=%.2f\n",
            BACKEND_NAME, M_earth, a_py, e_py, atof(argv[4]), atof(argv[5]),
            T_myr, npz, nsamp, total_enc, inv_nx, inv_ny, inv_nz, csec);
    fprintf(f, "# abin_lo abin_hi n_init n_surv n_inzone n_enc "
               "sx sy sz isx isy isz forced_tilt_inv_deg forced_Omega_deg sigma_inc_deg\n");

    for (int b = 0; b < 7; b++) {
        double blo = bins[b][0], bhi = bins[b][1];
        int n_init = 0, n_surv = 0, n_inzone = 0;
        long n_enc = 0;
        double sx = 0, sy = 0, sz = 0, isx = 0, isy = 0, isz = 0;
        for (int k = 0; k < nt; k++) {
            if (a0[k] < blo || a0[k] >= bhi) continue;
            n_init++;
            n_enc += enc_cnt[k];
            if (!alive[k]) continue;
            struct reb_particle tp = {0};
            tp.x = x[k]; tp.y = y[k]; tp.z = z[k];
            tp.vx = vx[k]; tp.vy = vy[k]; tp.vz = vz[k];
            struct reb_orbit o = reb_orbit_from_particle(1.0, tp, sun_ref);
            double hm = sqrt(o.hvec.x * o.hvec.x + o.hvec.y * o.hvec.y + o.hvec.z * o.hvec.z);
            if (hm <= 0.0) continue;
            n_surv++;
            if (o.a >= 0.85 * blo && o.a <= 1.15 * bhi) n_inzone++;
            isx += o.hvec.x / hm; isy += o.hvec.y / hm; isz += o.hvec.z / hm;
            double am = sqrt(ax[k] * ax[k] + ay[k] * ay[k] + az[k] * az[k]);
            if (am > 0.0) { sx += ax[k] / am; sy += ay[k] / am; sz += az[k] / am; }
        }
        double tilt_inv = py_plane_tilt_to(sx, sy, sz, inv_nx, inv_ny, inv_nz) / DEG;
        struct py_plane pl = py_plane_of_sum(sx, sy, sz, n_surv);
        double sig_deg = py_dispersion_of_sum(isx, isy, isz, n_surv) / DEG;
        fprintf(f, "%g %g %d %d %d %ld %.6e %.6e %.6e %.6e %.6e %.6e %.4f %.4f %.4f\n",
                blo, bhi, n_init, n_surv, n_inzone, n_enc,
                sx, sy, sz, isx, isy, isz, tilt_inv, pl.Omega / DEG, sig_deg);
    }

    fclose(f);
    free(buf); free(a0); free(ax); free(ay); free(az);
    free(alive); free(enc_cnt); free(cflag);
    reb_simulation_free(P);
    return 0;
}
