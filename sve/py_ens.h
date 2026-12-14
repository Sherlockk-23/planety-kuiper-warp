// py_ens.h: ensemble test-particle propagator, lane = test particle.
// Heliocentric Wisdom-Holman (MVS), DKD: drift = Kepler about the Sun (reuses the vectorized
// solver w512_kepler_only from solar/sve/w512.c), kick = perturbation from the Sun's companions
// (direct + indirect), vectorized across test particles, with optional Hill-sphere close-encounter
// detection for per-lane adaptive IAS15 fallback. See planetY/ACCEL_zh.md.
// Units: AU, Msun, time unit yr/2pi (G=1). Backend suffix (_c / _sve) as in w512.
#ifndef PY_ENS_H
#define PY_ENS_H
#include <stdint.h>
#include "planety.h"

#define PY_ENS_MAXPERT 8   // Sun's companions (4 giants + optional Planet Y); the Sun is the central mass

// Ensemble of test particles in heliocentric coordinates (Sun at the origin). Arrays have length n,
// which MUST be a multiple of 8 (SVE is fixed 512-bit = 8 doubles; pad tail lanes with a benign
// distant orbit and ignore their output).
struct py_ens {
    int n;              // test-particle count, multiple of 8
    double Msun;        // central mass (G=1)
    double dt;          // full timestep (code units)
    double *x, *y, *z, *vx, *vy, *vz;   // heliocentric state, length n
    int synchronized;   // 1 at an integer-step boundary (leading half-drift pending); 0 mid-leapfrog
};

// Advance every test particle one leapfrog step: a drift (half on the first step after a sync, full
// otherwise) followed by a kick of dt. The caller supplies the np perturbers' heliocentric positions
// (pm = mass, px/py/pz = position) sampled at THIS kick's time, i.e. (step + 1/2)*dt; see ACCEL_zh.md.
//
// In py_ens_step_ex_*, if rcrit2 != NULL and close_flag != NULL, any lane whose squared distance d2
// to perturber j falls below rcrit2[j] skips the fixed-step kick (leaving that lane at K_{+dt/2}(S_k)),
// sets close_flag[lane] = 1, and increments the returned close-encounter count so the caller can
// advance only those lanes across [k*dt, (k+1)*dt] via py_hybrid_ias15_step.
#define PY_ENS_DECLARE(sfx)                                                                       \
    void py_ens_step_##sfx(struct py_ens* e, int np, const double* pm,                            \
                           const double* px, const double* py, const double* pz);                 \
    int  py_ens_step_ex_##sfx(struct py_ens* e, int np, const double* pm,                         \
                              const double* px, const double* py, const double* pz,               \
                              const double* rcrit2, uint8_t* close_flag);                         \
    /* Apply the trailing half-drift in place so the state sits at an integer-step boundary and   \
       set synchronized=1; a no-op if already synchronized. Safe to resume stepping afterwards. */ \
    void py_ens_sync_##sfx(struct py_ens* e);
PY_ENS_DECLARE(c)
PY_ENS_DECLARE(sve)

// Perturbation acceleration on a test particle at heliocentric (x,y,z) from np perturbers:
// a = sum_j pm[j] * [ (r_j - r)/|r_j - r|^3 - r_j/|r_j|^3 ]. Scalar reference used by the tests.
void py_ens_accel(double x, double y, double z, int np, const double* pm,
                  const double* px, const double* py, const double* pz,
                  double* ax, double* ay, double* az);

// Exact adaptive IAS15 fallback for a single close-encounter lane flagged by py_ens_step_ex_*.
// Given lane state (*x..*vz) = K_{+dt/2}(S_k) and the np perturbers' heliocentric Cartesian states
// pert_t0[0..np-1] at step start t_k, unwinds K_{-dt/2} -> integrates [0, dt] with IAS15 -> rewinds
// K_{-dt/2}(S_{k+1}) so the lane rejoins the mid-leapfrog ensemble seamlessly without touching siblings.
void py_hybrid_ias15_step(double Msun, double dt, int np, const struct py_cart* pert_t0,
                          double* x, double* y, double* z, double* vx, double* vy, double* vz);

#endif
