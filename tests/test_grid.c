// test_grid.c: the forced-plane reduction used by planety_grid. py_plane_of_sum turns a summed set
// of unit normals into (inc, Omega); py_forced_from_accum normalises per-particle time-averaged
// vectors, bins them by initial semi-major axis, and reduces each bin. No integration here — this
// pins the pure geometry/binning deterministically.
#include "planety.h"
#include "check.h"

int main(void) {
    // (1) py_plane_of_sum: a normal tilted by inc about the x-axis -> (sin i in -y? ) build directly.
    // A plane with normal n=(sin I * sin Om, -sin I * cos Om, cos I) has inclination I and node Om.
    const double I = 0.3, Om = 2.0;
    double nx = sin(I) * sin(Om), ny = -sin(I) * cos(Om), nz = cos(I);
    struct py_plane pl = py_plane_of_sum(5.0 * nx, 5.0 * ny, 5.0 * nz, 7);  // magnitude & n passthrough
    CHECK(pl.n == 7, "plane_of_sum n %d != 7", pl.n);
    CHECK(fabs(pl.inc - I) < 1e-12, "plane_of_sum inc %.12f != %.12f", pl.inc, I);
    double dO = fabs(pl.Omega - Om); if (dO > M_PI) dO = 2 * M_PI - dO;
    CHECK(dO < 1e-12, "plane_of_sum node %.12f != %.12f", pl.Omega, Om);

    // Zero vector -> inc=Omega=0 but n preserved (degenerate bin).
    struct py_plane z = py_plane_of_sum(0, 0, 0, 3);
    CHECK(z.n == 3 && z.inc == 0 && z.Omega == 0, "plane_of_sum zero vec not handled");

    // (2) py_forced_from_accum: 5 particles. Three in bin [100,160) share the plane (I,Om) with
    // differing vector magnitudes (normalisation must cancel them); two decoys outside the bin.
    double ax[5], ay[5], az[5], a0[5];
    double mags[3] = {0.2, 3.0, 11.0};
    for (int k = 0; k < 3; k++) { ax[k] = mags[k]*nx; ay[k] = mags[k]*ny; az[k] = mags[k]*nz; a0[k] = 110.0 + 10.0*k; }
    ax[3] = 1; ay[3] = 0; az[3] = 0; a0[3] = 50.0;    // decoy below bin (equatorial plane)
    ax[4] = 1; ay[4] = 0; az[4] = 0; a0[4] = 200.0;   // decoy above bin
    struct py_plane fp = py_forced_from_accum(ax, ay, az, a0, 5, 100.0, 160.0);
    CHECK(fp.n == 3, "forced_from_accum bin count %d != 3", fp.n);
    CHECK(fabs(fp.inc - I) < 1e-12, "forced inc %.12f != %.12f (magnitudes must normalise out)", fp.inc, I);
    double dO2 = fabs(fp.Omega - Om); if (dO2 > M_PI) dO2 = 2 * M_PI - dO2;
    CHECK(dO2 < 1e-12, "forced node %.12f != %.12f", fp.Omega, Om);

    // py_sum_from_accum: the three in-bin vectors are parallel, so after normalisation their sum has
    // magnitude exactly 3 (this |sum| is what carries each chunk's statistical weight downstream).
    double sx, sy, sz;
    int ns = py_sum_from_accum(ax, ay, az, a0, 5, 100.0, 160.0, &sx, &sy, &sz);
    CHECK(ns == 3, "sum_from_accum n %d != 3", ns);
    CHECK(fabs(sqrt(sx*sx + sy*sy + sz*sz) - 3.0) < 1e-12, "parallel sum magnitude != 3");

    // Empty bin -> n=0.
    struct py_plane eb = py_forced_from_accum(ax, ay, az, a0, 5, 300.0, 400.0);
    CHECK(eb.n == 0, "empty bin n %d != 0", eb.n);

    return CHECK_DONE("grid");
}
