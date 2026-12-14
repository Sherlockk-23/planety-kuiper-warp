// test_meanplane.c: the forced-plane observable. (1) Test particles sharing one orbital plane
// (same inc, Omega) must yield a mean plane equal to that plane. (2) The semi-major-axis bin filter
// must select the right particles. No integration — this checks the geometry of py_mean_plane.
#include "planety.h"
#include "check.h"

int main(void) {
    const double I = 0.25, Om = 1.1;                        // the shared plane
    struct py_orbit mass[1] = {{.m = 1.0}};

    // 12 coplanar test particles at a~30 AU, varied omega/f (and so varied position in-plane)
    struct py_orbit tp[16];
    int nt = 0;
    for (int k = 0; k < 12; k++) {
        tp[nt++] = (struct py_orbit){.a = 30.0, .e = 0.05, .inc = I, .Omega = Om,
                                     .omega = 0.5 * k, .f = 0.3 * k};
    }
    // 4 decoys in a different plane at a~120 AU, which the a-bin must exclude
    for (int k = 0; k < 4; k++) {
        tp[nt++] = (struct py_orbit){.a = 120.0, .e = 0.1, .inc = 0.9, .Omega = 2.5,
                                     .omega = 0.7 * k, .f = 0.2 * k};
    }

    struct reb_simulation* r = py_build(mass, 1, tp, nt, 0.1, PY_IAS15);
    struct py_plane pl = py_mean_plane(r, 1, 20.0, 60.0);   // bin selects only the 12 coplanar ones
    CHECK(pl.n == 12, "bin count %d != 12", pl.n);
    CHECK(fabs(pl.inc - I) < 1e-9, "mean-plane inc %.6f != %.6f", pl.inc, I);
    double dO = fabs(pl.Omega - Om);
    if (dO > M_PI) dO = 2 * M_PI - dO;
    CHECK(dO < 1e-9, "mean-plane node %.6f != %.6f", pl.Omega, Om);
    reb_simulation_free(r);
    return CHECK_DONE("meanplane");
}
