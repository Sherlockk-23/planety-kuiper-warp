// w512.h: port of REBOUND 5.2.3's WHFast512 v2 kernel (Jacobi coordinates, x86 AVX-512 assembly in
// integrator_whfast512.s, Dagli & Rein in prep.) to Arm SVE (fixed 512-bit) with a plain-C reference backend.
// Scope: one system of exactly 8 planets (N=9, G=1), optional GR potential, no correctors, no exit checks.
// Function names carry the backend suffix so both backends can be linked into one test binary.
#ifndef W512_H
#define W512_H
#include <stdint.h>
#include "rebound.h"

struct w512 {
    double M[8], M0[8], m[8], gr_prefac[8], dt;
    double x[8], y[8], z[8], vx[8], vy[8], vz[8];   // Jacobi coordinates (COM frame)
    double i2j[64], j2h[64], j2i[64];               // mat[i + 8*j]: output lane i, input lane j
    struct reb_particle com;                         // COM at load time
    uint64_t steps;                                  // full steps since load
    int synchronized;                                // 1 until the first step (half drift pending)
};

#define W512_DECLARE(sfx)                                                                             \
    void w512_load_##sfx(struct w512* w, struct reb_simulation* r, int gr);                           \
    void w512_steps_##sfx(struct w512* w, uint64_t n);                                                 \
    void w512_store_##sfx(const struct w512* w, struct reb_simulation* r);                             \
    void w512_kepler_only_##sfx(double* x, double* y, double* z, double* vx, double* vy, double* vz,   \
                                const double* M, double dt);
W512_DECLARE(c)
W512_DECLARE(sve)
#endif
