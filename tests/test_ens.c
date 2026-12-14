// test_ens.c: ensemble test-particle kernel (sve/py_ens.c), C backend.
//   1. py_ens_accel matches the analytic direct+indirect perturbation.
//   2. Sun-only (no perturbers): the Kepler drift conserves a, e, inc over many steps.
//   3. Cross-check vs REBOUND all-in-one (Sun + 4 giants + 1 test particle): the test particle's
//      heliocentric a, e, inc agree after a secular stretch of integration.
#include "planety.h"
#include "py_ens.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEG (M_PI / 180.0)
static int fails = 0;
static void chk(int ok, const char* msg, double got, double want, double tol) {
    if (!ok) { printf("FAIL %s: got %.9g want %.9g (tol %.3g)\n", msg, got, want, tol); fails++; }
    else printf("ok   %s (%.6g ~ %.6g)\n", msg, got, want);
}

// Heliocentric orbit of a state (x,v) about a central mass M (G=1).
static struct reb_orbit helio_orbit(double M, double x, double y, double z,
                                    double vx, double vy, double vz) {
    struct reb_particle sun = {0}; sun.m = M;
    struct reb_particle p = {0}; p.x = x; p.y = y; p.z = z; p.vx = vx; p.vy = vy; p.vz = vz;
    return reb_orbit_from_particle(1.0, p, sun);
}

static void test_accel(void) {
    // One perturber mass m at (R,0,0); test particle at (x0,0,0), x0<R, on the axis.
    double m = 1e-3, R = 10.0, x0 = 3.0;
    double pm[1] = {m}, px[1] = {R}, py[1] = {0}, pz[1] = {0};
    double ax, ay, az;
    py_ens_accel(x0, 0, 0, 1, pm, px, py, pz, &ax, &ay, &az);
    double want = m / ((R - x0) * (R - x0)) - m / (R * R);   // direct (toward +x) + indirect (-x)
    chk(fabs(ax - want) < 1e-12 * fabs(want) + 1e-15, "accel axis a_x", ax, want, 1e-12);
    chk(fabs(ay) + fabs(az) < 1e-15, "accel axis a_perp", ay + az, 0.0, 1e-15);

    // Off-axis perturber at (0,R,0), particle at origin: direct = m*(0,R,0)/R^3 = (0, m/R^2, 0);
    // indirect = -m*(0,R,0)/R^3 = (0,-m/R^2,0); net 0.
    px[0] = 0; py[0] = R; pz[0] = 0;
    py_ens_accel(0, 0, 0, 1, pm, px, py, pz, &ax, &ay, &az);
    chk(fabs(ax) + fabs(ay) + fabs(az) < 1e-14, "accel at Sun = 0 (direct cancels indirect)",
        ay, 0.0, 1e-14);
}

// Fill an 8-lane ensemble: lane 0 the real particle, lanes 1..7 a benign far circular orbit.
static void fill_pad(struct py_ens* e, double x, double y, double z, double vx, double vy, double vz) {
    for (int i = 1; i < 8; i++) {
        double rpad = 1000.0 + i;
        e->x[i] = rpad; e->y[i] = 0; e->z[i] = 0;
        e->vx[i] = 0; e->vy[i] = sqrt(e->Msun / rpad); e->vz[i] = 0;
    }
    e->x[0] = x; e->y[0] = y; e->z[0] = z; e->vx[0] = vx; e->vy[0] = vy; e->vz[0] = vz;
}

static void test_sun_only(void) {
    double X[8], Y[8], Z[8], VX[8], VY[8], VZ[8];
    struct py_ens e = {.n = 8, .Msun = 1.0, .dt = 0.4 * PY_YR, .synchronized = 1,
                       .x = X, .y = Y, .z = Z, .vx = VX, .vy = VY, .vz = VZ};
    // a=150, e=0.1, inc=5 deg test particle, heliocentric state from REBOUND's orbit helper.
    struct reb_particle sun = {0}; sun.m = 1.0;
    struct reb_particle p = reb_particle_from_orbit(1.0, sun, 0.0, 150.0, 0.1, 5.0 * DEG,
                                                    0.7, 1.1, 2.0);
    fill_pad(&e, p.x, p.y, p.z, p.vx, p.vy, p.vz);
    struct reb_orbit o0 = helio_orbit(1.0, X[0], Y[0], Z[0], VX[0], VY[0], VZ[0]);
    long nsteps = 200000;   // ~ a few orbital periods sampled finely
    for (long k = 0; k < nsteps; k++) py_ens_step_c(&e, 0, NULL, NULL, NULL, NULL);
    py_ens_sync_c(&e);
    struct reb_orbit o1 = helio_orbit(1.0, X[0], Y[0], Z[0], VX[0], VY[0], VZ[0]);
    chk(fabs(o1.a - o0.a) < 1e-9 * o0.a, "sun-only a conserved", o1.a, o0.a, 1e-9);
    chk(fabs(o1.e - o0.e) < 1e-9, "sun-only e conserved", o1.e, o0.e, 1e-9);
    chk(fabs(o1.inc - o0.inc) < 1e-9, "sun-only inc conserved", o1.inc, o0.inc, 1e-9);
}

static void test_vs_rebound(void) {
    struct py_cart all[16];
    int nall = py_read_ic("ic/ss_rebound523.txt", all, 16);
    if (nall != 9) { printf("FAIL ic: got %d bodies\n", nall); fails++; return; }
    struct py_cart g[5] = {all[0], all[5], all[6], all[7], all[8]};   // Sun + 4 giants

    double a = 150.0, ecc = 0.1, inc = 5.0 * DEG, Om = 0.7, om = 1.1, f = 2.0;
    struct py_orbit tp = {.m = 0, .a = a, .e = ecc, .inc = inc, .Omega = Om, .omega = om, .f = f};
    double T_yr = 1.0e4, dt = 0.4 * PY_YR, T = T_yr * PY_YR;

    // Reference: REBOUND all-in-one WHFast (same setup as the grid runner).
    struct reb_simulation* R = py_build_cart(g, 5, &tp, 1, 0.4, PY_WHFAST);
    py_integrate(R, T_yr);
    struct reb_orbit oref = reb_orbit_from_particle(R->G, R->particles[5], R->particles[0]);

    // Perturber trajectory for the kernel: Sun + 4 giants, WHFast at a finer step, heliocentric
    // sampling at each kick time (monotonically increasing t, so integrate() advances efficiently).
    struct reb_simulation* P = py_build_cart(g, 5, NULL, 0, 0.1, PY_WHFAST);

    // Ensemble: the single test particle (heliocentric state from a fresh build at t=0).
    struct reb_simulation* S0 = py_build_cart(g, 5, &tp, 1, 0.4, PY_WHFAST);
    double sx = S0->particles[0].x, sy = S0->particles[0].y, sz = S0->particles[0].z;
    double svx = S0->particles[0].vx, svy = S0->particles[0].vy, svz = S0->particles[0].vz;
    struct reb_particle t0 = S0->particles[5];
    double X[8], Y[8], Z[8], VX[8], VY[8], VZ[8];
    struct py_ens e = {.n = 8, .Msun = g[0].m, .dt = dt, .synchronized = 1,
                       .x = X, .y = Y, .z = Z, .vx = VX, .vy = VY, .vz = VZ};
    fill_pad(&e, t0.x - sx, t0.y - sy, t0.z - sz, t0.vx - svx, t0.vy - svy, t0.vz - svz);

    long nsteps = (long)(T / dt + 0.5);
    double pm[4], pxx[4], pyy[4], pzz[4];
    for (long k = 0; k < nsteps; k++) {
        double tk = (k + 0.5) * dt;                 // kick time
        reb_simulation_integrate(P, tk);
        double psx = P->particles[0].x, psy = P->particles[0].y, psz = P->particles[0].z;
        for (int j = 0; j < 4; j++) {               // 4 giants = perturbers 1..4 (heliocentric)
            pm[j]  = P->particles[1 + j].m;
            pxx[j] = P->particles[1 + j].x - psx;
            pyy[j] = P->particles[1 + j].y - psy;
            pzz[j] = P->particles[1 + j].z - psz;
        }
        py_ens_step_c(&e, 4, pm, pxx, pyy, pzz);
    }
    py_ens_sync_c(&e);
    struct reb_orbit oens = helio_orbit(e.Msun, X[0], Y[0], Z[0], VX[0], VY[0], VZ[0]);

    chk(fabs(oens.a - oref.a) < 1e-3 * oref.a, "vs REBOUND: a", oens.a, oref.a, 1e-3 * oref.a);
    chk(fabs(oens.e - oref.e) < 5e-3, "vs REBOUND: e", oens.e, oref.e, 5e-3);
    chk(fabs(oens.inc - oref.inc) < 0.1 * DEG, "vs REBOUND: inc", oens.inc / DEG, oref.inc / DEG, 0.1);

    reb_simulation_free(R); reb_simulation_free(P); reb_simulation_free(S0);
}

int main(void) {
    test_accel();
    test_sun_only();
    test_vs_rebound();
    printf(fails ? "\nFAILED %d\n" : "\nPASS\n", fails);
    return fails ? 1 : 0;
}
