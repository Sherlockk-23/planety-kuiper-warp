// planety_grid.c: one Planet Y grid point. Sun + 4 giants (+ optional Planet Y) perturb a belt of
// distant test particles; we integrate and measure the belt's FORCED plane as the time-average of
// each particle's unit specific-angular-momentum vector (converges to the forced/Laplace plane over
// ~a nodal precession period, unlike an instantaneous snapshot). One invocation = one work unit.
//
// Usage: planety_grid M_earth a_AU e inc_deg Omega_deg T_Myr nbelt seed out [ic_path]
//   M_earth=0 -> no Planet Y (the calibration baseline: forced plane ~ the giants' invariable plane).
// Output (out): a header line of settings, then "abin_lo abin_hi n forced_inc_deg forced_Omega_deg"
// for each semi-major-axis bin, plus a whole-belt row and the elapsed core-seconds.
#include "planety.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define M_EARTH_IN_MSUN 3.0034896e-6
#define DEG (M_PI / 180.0)

// deterministic uniform in [0,1) from a 64-bit state (splitmix64)
static double urand(uint64_t* s) {
    *s += 0x9E3779B97F4A7C15ull;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return (z >> 11) * (1.0 / 9007199254740992.0);
}

int main(int argc, char** argv) {
    if (argc < 10) {
        fprintf(stderr, "usage: %s M_earth a_AU e inc_deg Omega_deg T_Myr nbelt seed out [ic]\n", argv[0]);
        return 2;
    }
    double M_py = atof(argv[1]) * M_EARTH_IN_MSUN;
    double a_py = atof(argv[2]), e_py = atof(argv[3]);
    double inc_py = atof(argv[4]) * DEG, Om_py = atof(argv[5]) * DEG;
    double T_myr = atof(argv[6]);
    int nbelt = atoi(argv[7]);
    uint64_t seed = strtoull(argv[8], NULL, 10);
    const char* out = argv[9];
    const char* ic = argc > 10 ? argv[10] : "ic/ss_rebound523.txt";

    struct py_cart all[16];
    int nall = py_read_ic(ic, all, 16);
    if (nall != 9) { fprintf(stderr, "grid: expected 9 bodies, got %d\n", nall); return 2; }
    struct py_cart giants[5] = {all[0], all[5], all[6], all[7], all[8]};

    // Build: giants (Cartesian) + optional Planet Y (orbit) as active bodies, then the test belt.
    struct reb_simulation* r = reb_simulation_create();
    r->G = 1.0;
    for (int i = 0; i < 5; i++) {
        struct reb_particle p = {0};
        p.m = giants[i].m; p.x = giants[i].x; p.y = giants[i].y; p.z = giants[i].z;
        p.vx = giants[i].vx; p.vy = giants[i].vy; p.vz = giants[i].vz;
        reb_simulation_add(r, p);
    }
    if (M_py > 0) {
        reb_simulation_add(r, reb_particle_from_orbit(r->G, r->particles[0], M_py,
                           a_py, e_py, inc_py, Om_py, 0.0, 0.0));
    }
    r->N_active = (M_py > 0) ? 6 : 5;

    // Distant belt: a in [80,200] AU, small e, small free inclination, random node & anomaly (seeded).
    const double A_LO = 80.0, A_HI = 200.0;
    for (int k = 0; k < nbelt; k++) {
        double a = A_LO + (A_HI - A_LO) * urand(&seed);
        double e = 0.05 + 0.10 * urand(&seed);
        double inc = (2.0 + 4.0 * urand(&seed)) * DEG;        // small free inclination to the ecliptic
        double Om = 2.0 * M_PI * urand(&seed);
        double om = 2.0 * M_PI * urand(&seed);
        double f = 2.0 * M_PI * urand(&seed);
        reb_simulation_add(r, reb_particle_from_orbit(r->G, r->particles[0], 0.0, a, e, inc, Om, om, f));
    }
    reb_simulation_set_integrator(r, "whfast");
    r->dt = 0.4 * PY_YR;
    reb_simulation_move_to_com(r);

    int n0 = (int)r->N_active;                 // first test-particle index
    int nt = (int)r->N - n0;
    double* ax = calloc(nt, sizeof(double));   // time-averaged unit angular-momentum vector per particle
    double* ay = calloc(nt, sizeof(double));
    double* az = calloc(nt, sizeof(double));
    double* a0 = calloc(nt, sizeof(double));   // initial semi-major axis (bin assignment)
    for (int k = 0; k < nt; k++) a0[k] = py_orbit_of(r, n0 + k).a;

    double T = T_myr * 1.0e6 * PY_YR;          // total time in code units
    double sample = 2000.0 * PY_YR;            // average the angular-momentum direction every ~2000 yr
    long nsamp = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (double t = sample; t <= T + 0.5 * sample; t += sample) {
        reb_simulation_integrate(r, t);
        for (int k = 0; k < nt; k++) {
            struct reb_orbit o = reb_orbit_from_particle(r->G, r->particles[n0 + k], r->particles[0]);
            double hm = sqrt(o.hvec.x * o.hvec.x + o.hvec.y * o.hvec.y + o.hvec.z * o.hvec.z);
            if (hm > 0) { ax[k] += o.hvec.x / hm; ay[k] += o.hvec.y / hm; az[k] += o.hvec.z / hm; }
        }
        nsamp++;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double csec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;

    // Forced plane in a-bins: direction of the summed time-averaged unit-h over the bin's particles.
    const double bins[][2] = {{80, 120}, {120, 160}, {160, 200}, {80, 200}};
    FILE* f = fopen(out, "w");
    if (!f) { fprintf(stderr, "grid: cannot write %s\n", out); return 2; }
    fprintf(f, "# M_earth=%g a_py=%g e_py=%g inc_py_deg=%g Omega_py_deg=%g T_Myr=%g nbelt=%d nsamp=%ld core_s=%.1f\n",
            atof(argv[1]), a_py, e_py, atof(argv[4]), atof(argv[5]), T_myr, nbelt, nsamp, csec);
    // Raw sum vector (sx,sy,sz) is emitted so independent particle chunks of one config can be
    // combined downstream (add the sums across chunks, then reduce once).
    fprintf(f, "# abin_lo abin_hi n sx sy sz forced_inc_deg forced_Omega_deg\n");
    for (int b = 0; b < 4; b++) {
        double sx, sy, sz;
        int n = py_sum_from_accum(ax, ay, az, a0, nt, bins[b][0], bins[b][1], &sx, &sy, &sz);
        struct py_plane pl = py_plane_of_sum(sx, sy, sz, n);
        fprintf(f, "%g %g %d %.6e %.6e %.6e %.4f %.4f\n",
                bins[b][0], bins[b][1], n, sx, sy, sz, pl.inc / DEG, pl.Omega / DEG);
    }
    fclose(f);
    free(ax); free(ay); free(az); free(a0);
    reb_simulation_free(r);
    return 0;
}
