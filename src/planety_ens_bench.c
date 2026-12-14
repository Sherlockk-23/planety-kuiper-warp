// planety_ens_bench.c: throughput of the ensemble test-particle kernel (the acceleration metric).
// Usage: planety_ens_bench [N_test] [T_years] [dt_years] [ic_path]
// Reports particle-steps/s and ns/particle-step for N test particles in the field of Sun + 4 giants,
// to compare against the REBOUND all-in-one baseline (planety_bench, ~454 ns/particle-step on ARM).
// Build the C backend by default; SVE=1 (Makefile) adds -DPY_BENCH_SVE to use the SVE backend.
#include "planety.h"
#include "py_ens.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#ifdef PY_BENCH_SVE
#define STEP py_ens_step_sve
#define SYNC py_ens_sync_sve
#define BACKEND "sve"
#else
#define STEP py_ens_step_c
#define SYNC py_ens_sync_c
#define BACKEND "c"
#endif

int main(int argc, char** argv) {
    long Nin = argc > 1 ? atol(argv[1]) : 1000;
    double T = argc > 2 ? atof(argv[2]) : 1.0e4;
    double dt_yr = argc > 3 ? atof(argv[3]) : 0.4;
    const char* ic = argc > 4 ? argv[4] : "ic/ss_rebound523.txt";

    struct py_cart all[16];
    int nall = py_read_ic(ic, all, 16);
    if (nall != 9) { fprintf(stderr, "bench: expected 9 bodies, got %d\n", nall); return 2; }
    struct py_cart g[5] = {all[0], all[5], all[6], all[7], all[8]};
    double Msun = g[0].m;

    long N = (Nin + 7) / 8 * 8;   // pad up to a multiple of 8
    double* buf = calloc(6 * N, sizeof(double));
    double *x = buf, *y = x + N, *z = y + N, *vx = z + N, *vy = vx + N, *vz = vy + N;
    struct reb_particle sun = {0}; sun.m = Msun;
    for (long k = 0; k < N; k++) {
        double u = (double)k / (double)N;
        struct reb_particle p = reb_particle_from_orbit(1.0, sun, 0.0, 100.0 + 100.0 * u,
                                   0.05 + 0.1 * u, 0.1 + 0.3 * u, 6.2831853 * u, 3.1415927 * u, 3.1415927 * u);
        x[k] = p.x; y[k] = p.y; z[k] = p.z; vx[k] = p.vx; vy[k] = p.vy; vz[k] = p.vz;
    }
    double dt = dt_yr * PY_YR;
    struct py_ens e = {.n = (int)N, .Msun = Msun, .dt = dt, .synchronized = 1,
                       .x = x, .y = y, .z = z, .vx = vx, .vy = vy, .vz = vz};

    // Perturbers: Sun + 4 giants, WHFast stepped cleanly at exact half-steps (0.5*dt_yr) without
    // exact_finish_time IAS15 fallback overhead.
    struct reb_simulation* P = py_build_cart(g, 5, NULL, 0, 0.5 * dt_yr, PY_WHFAST);
    P->exact_finish_time = 0;
    long nsteps = (long)(T * PY_YR / dt + 0.5);

    double pm[4], px[4], py[4], pz[4];
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    // Initial half-step to t = 0.5*dt; each subsequent full step advances P by two half-steps.
    reb_simulation_steps(P, 1);
    for (long s = 0; s < nsteps; s++) {
        double sx = P->particles[0].x, sy = P->particles[0].y, sz = P->particles[0].z;
        for (int j = 0; j < 4; j++) {
            pm[j] = P->particles[1 + j].m;
            px[j] = P->particles[1 + j].x - sx; py[j] = P->particles[1 + j].y - sy;
            pz[j] = P->particles[1 + j].z - sz;
        }
        STEP(&e, 4, pm, px, py, pz);
        if (s + 1 < nsteps) reb_simulation_steps(P, 2);
    }
    SYNC(&e);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    double psteps = (double)N * (double)nsteps;
    printf("backend=%s N=%ld(pad %ld) T=%.3g yr dt=%.3g yr steps=%ld wall=%.3f s  "
           "%.3e particle-steps/s  %.2f ns/particle-step\n",
           BACKEND, Nin, N, T, dt_yr, nsteps, sec, psteps / sec, sec / psteps * 1e9);
    free(buf);
    reb_simulation_free(P);
    return 0;
}
