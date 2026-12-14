// planety_bench.c: measure test-particle integration throughput (the acceleration metric).
// Usage: planety_bench [N_test] [T_years] [dt_years] [ic_path]
// Reports particle-steps/s and ns per particle-step for Sun + 4 giants + N test particles (WHFast).
#include "planety.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(int argc, char** argv) {
    long N   = argc > 1 ? atol(argv[1]) : 1000;
    double T = argc > 2 ? atof(argv[2]) : 1.0e4;
    double dt = argc > 3 ? atof(argv[3]) : 0.4;
    const char* ic = argc > 4 ? argv[4] : "ic/ss_rebound523.txt";

    struct py_cart all[16];
    int n = py_read_ic(ic, all, 16);
    if (n != 9) { fprintf(stderr, "bench: expected 9 bodies, got %d\n", n); return 2; }
    struct py_cart g[5] = {all[0], all[5], all[6], all[7], all[8]};

    struct py_orbit* tp = malloc((size_t)N * sizeof *tp);
    for (long k = 0; k < N; k++) {
        double u = (double)k / (double)N;
        tp[k] = (struct py_orbit){.a = 100.0 + 100.0 * u, .e = 0.05 + 0.1 * u, .inc = 0.1 + 0.3 * u,
                                  .Omega = 6.2831853 * u, .omega = 3.1415927 * u, .f = 3.1415927 * u};
    }
    struct reb_simulation* r = py_build_cart(g, 5, tp, N, dt, PY_WHFAST);

    double steps = T / dt;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    py_integrate(r, T);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    double psteps = (double)N * steps;
    printf("N=%ld T=%.3g yr dt=%.3g yr steps=%.0f wall=%.3f s  %.3e particle-steps/s  %.2f ns/particle-step\n",
           N, T, dt, steps, sec, psteps / sec, sec / psteps * 1e9);
    free(tp);
    reb_simulation_free(r);
    return 0;
}
