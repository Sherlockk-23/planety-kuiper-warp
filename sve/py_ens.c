// py_ens.c: ensemble test-particle propagator (lane = test particle) with fast pipelined 53-bit SVE
// rsqrt kick and predicated Hill-sphere close-encounter detection for per-lane IAS15 fallback.
// Compile with -DW512_SVE (and -march=...+sve -msve-vector-bits=512) for the SVE backend, otherwise
// the plain-C backend is built. Reuses w512_kepler_only_{c,sve} from solar/sve/w512.c.
#include <math.h>
#include <string.h>
#include "py_ens.h"
#include "w512.h"

#ifdef W512_SVE
#include <arm_sve.h>
#if __ARM_FEATURE_SVE_BITS != 512
#error "compile with -msve-vector-bits=512"
#endif
#define SFX(name) name##_sve
typedef svfloat64_t v8 __attribute__((arm_sve_vector_bits(512)));
typedef svbool_t m8 __attribute__((arm_sve_vector_bits(512)));
#define PT svptrue_b64()
static inline v8 vld(const double* p) { return svld1_f64(PT, p); }
static inline void vst(double* p, v8 a) { svst1_f64(PT, p, a); }
static inline v8 vset(double a) { return svdup_n_f64(a); }
static inline v8 vadd(v8 a, v8 b) { return svadd_f64_x(PT, a, b); }
static inline v8 vsub(v8 a, v8 b) { return svsub_f64_x(PT, a, b); }
static inline v8 vmul(v8 a, v8 b) { return svmul_f64_x(PT, a, b); }
static inline v8 vfma(v8 a, v8 b, v8 c) { return svmla_f64_x(PT, c, a, b); }   // a*b + c
static inline m8 mfalse(void) { return svpfalse_b(); }
static inline m8 mor(m8 a, m8 b) { return svorr_b_z(PT, a, b); }
static inline m8 vlt(v8 a, v8 b) { return svcmplt_f64(PT, a, b); }
static inline v8 vsel(m8 m, v8 a, v8 b) { return svsel_f64(m, a, b); }
static inline int vany(m8 m) { return svptest_any(PT, m); }
static inline int store_mask(m8 m, uint8_t* out) {
    uint64_t t[8];
    svst1_u64(PT, t, svdup_n_u64_z(m, 1));
    int c = 0;
    for (int i = 0; i < 8; i++) { out[i] = (uint8_t)t[i]; c += (int)t[i]; }
    return c;
}
// Full 53-bit double-precision 1/sqrt(a): 8-bit hardware estimate + 3 Newton-Raphson steps (8->16->32->53 bits).
// Eliminates all non-pipelined svsqrt/svdiv instructions from the inner perturber loop.
static inline v8 vrsqrt53(v8 a) {
    v8 y = svrsqrte_f64(a);
    y = vmul(y, svrsqrts_f64(vmul(a, y), y));
    y = vmul(y, svrsqrts_f64(vmul(a, y), y));
    y = vmul(y, svrsqrts_f64(vmul(a, y), y));
    return y;
}
#else
#define SFX(name) name##_c
typedef struct { double l[8]; } v8;
typedef struct { uint8_t l[8]; } m8;
#define LOOP for (int i = 0; i < 8; i++)
static inline v8 vld(const double* p) { v8 r; LOOP r.l[i] = p[i]; return r; }
static inline void vst(double* p, v8 a) { LOOP p[i] = a.l[i]; }
static inline v8 vset(double a) { v8 r; LOOP r.l[i] = a; return r; }
static inline v8 vadd(v8 a, v8 b) { v8 r; LOOP r.l[i] = a.l[i] + b.l[i]; return r; }
static inline v8 vsub(v8 a, v8 b) { v8 r; LOOP r.l[i] = a.l[i] - b.l[i]; return r; }
static inline v8 vmul(v8 a, v8 b) { v8 r; LOOP r.l[i] = a.l[i] * b.l[i]; return r; }
static inline v8 vfma(v8 a, v8 b, v8 c) { v8 r; LOOP r.l[i] = fma(a.l[i], b.l[i], c.l[i]); return r; }
static inline m8 mfalse(void) { m8 r; LOOP r.l[i] = 0; return r; }
static inline m8 mor(m8 a, m8 b) { m8 r; LOOP r.l[i] = (uint8_t)(a.l[i] | b.l[i]); return r; }
static inline m8 vlt(v8 a, v8 b) { m8 r; LOOP r.l[i] = (uint8_t)(a.l[i] < b.l[i]); return r; }
static inline v8 vsel(m8 m, v8 a, v8 b) { v8 r; LOOP r.l[i] = m.l[i] ? a.l[i] : b.l[i]; return r; }
static inline int vany(m8 m) { int any = 0; LOOP any |= m.l[i]; return any; }
static inline int store_mask(m8 m, uint8_t* out) {
    int c = 0;
    LOOP { out[i] = m.l[i]; c += (int)m.l[i]; }
    return c;
}
static inline v8 vrsqrt53(v8 a) { v8 r; LOOP r.l[i] = 1.0 / sqrt(a.l[i]); return r; }
#undef LOOP
#endif

// Half/full drift about the Sun for all lanes (reuses the vectorized Kepler solver).
static inline void drift(struct py_ens* e, double ddt) {
    double M8[8];
    for (int i = 0; i < 8; i++) M8[i] = e->Msun;
    for (int g = 0; g < e->n; g += 8)
        SFX(w512_kepler_only)(e->x + g, e->y + g, e->z + g, e->vx + g, e->vy + g, e->vz + g, M8, ddt);
}

// Velocity kick of dt from np perturbers, optionally detecting Hill-sphere close encounters.
static inline int kick(struct py_ens* e, int np, const double* pm,
                       const double* px, const double* py, const double* pz,
                       const double* rcrit2, uint8_t* close_flag) {
    double indx[PY_ENS_MAXPERT], indy[PY_ENS_MAXPERT], indz[PY_ENS_MAXPERT];
    for (int j = 0; j < np; j++) {
        double rj2 = px[j] * px[j] + py[j] * py[j] + pz[j] * pz[j];
        double rj3 = sqrt(rj2) * rj2;
        indx[j] = pm[j] * px[j] / rj3; indy[j] = pm[j] * py[j] / rj3; indz[j] = pm[j] * pz[j] / rj3;
    }
    const v8 zero = vset(0.0), vdt = vset(e->dt);
    const int check_close = (rcrit2 != NULL && close_flag != NULL);
    int nclose = 0;

    for (int g = 0; g < e->n; g += 8) {
        v8 X = vld(e->x + g), Y = vld(e->y + g), Z = vld(e->z + g);
        v8 ax = zero, ay = zero, az = zero;
        m8 mclose = mfalse();
        for (int j = 0; j < np; j++) {
            v8 dx = vsub(vset(px[j]), X), dy = vsub(vset(py[j]), Y), dz = vsub(vset(pz[j]), Z);
            v8 d2 = vfma(dz, dz, vfma(dy, dy, vmul(dx, dx)));
            if (check_close && rcrit2[j] > 0.0)
                mclose = mor(mclose, vlt(d2, vset(rcrit2[j])));
            v8 invd = vrsqrt53(d2);
            v8 invd3 = vmul(invd, vmul(invd, invd));
            v8 pref = vmul(vset(pm[j]), invd3);
            ax = vadd(ax, vsub(vmul(pref, dx), vset(indx[j])));
            ay = vadd(ay, vsub(vmul(pref, dy), vset(indy[j])));
            az = vadd(az, vsub(vmul(pref, dz), vset(indz[j])));
        }
        if (check_close) {
            if (vany(mclose)) {
                ax = vsel(mclose, zero, ax);
                ay = vsel(mclose, zero, ay);
                az = vsel(mclose, zero, az);
                nclose += store_mask(mclose, close_flag + g);
            } else {
                memset(close_flag + g, 0, 8);
            }
        }
        vst(e->vx + g, vfma(vdt, ax, vld(e->vx + g)));
        vst(e->vy + g, vfma(vdt, ay, vld(e->vy + g)));
        vst(e->vz + g, vfma(vdt, az, vld(e->vz + g)));
    }
    return nclose;
}

int SFX(py_ens_step_ex)(struct py_ens* e, int np, const double* pm,
                        const double* px, const double* py, const double* pz,
                        const double* rcrit2, uint8_t* close_flag) {
    drift(e, e->synchronized ? 0.5 * e->dt : e->dt);
    int nc = kick(e, np, pm, px, py, pz, rcrit2, close_flag);
    e->synchronized = 0;
    return nc;
}

void SFX(py_ens_step)(struct py_ens* e, int np, const double* pm,
                      const double* px, const double* py, const double* pz) {
    (void)SFX(py_ens_step_ex)(e, np, pm, px, py, pz, NULL, NULL);
}

void SFX(py_ens_sync)(struct py_ens* e) {
    if (!e->synchronized) { drift(e, 0.5 * e->dt); e->synchronized = 1; }
}

#ifndef W512_SVE   // scalar reference & IAS15 close-encounter fallback, defined once
void py_ens_accel(double x, double y, double z, int np, const double* pm,
                  const double* px, const double* py, const double* pz,
                  double* ax, double* ay, double* az) {
    double sx = 0, sy = 0, sz = 0;
    for (int j = 0; j < np; j++) {
        double dx = px[j] - x, dy = py[j] - y, dz = pz[j] - z;
        double d2 = dx * dx + dy * dy + dz * dz, d3 = sqrt(d2) * d2;
        double rj2 = px[j] * px[j] + py[j] * py[j] + pz[j] * pz[j], rj3 = sqrt(rj2) * rj2;
        sx += pm[j] * (dx / d3 - px[j] / rj3);
        sy += pm[j] * (dy / d3 - py[j] / rj3);
        sz += pm[j] * (dz / d3 - pz[j] / rj3);
    }
    *ax = sx; *ay = sy; *az = sz;
}

static void kepler_one(double Msun, double ddt,
                       double* x, double* y, double* z, double* vx, double* vy, double* vz) {
    double X[8], Y[8], Z[8], VX[8], VY[8], VZ[8], M8[8];
    for (int i = 0; i < 8; i++) M8[i] = Msun;
    X[0] = *x; Y[0] = *y; Z[0] = *z; VX[0] = *vx; VY[0] = *vy; VZ[0] = *vz;
    for (int i = 1; i < 8; i++) {
        double r = 1000.0 + i;
        X[i] = r; Y[i] = 0; Z[i] = 0; VX[i] = 0; VY[i] = sqrt(Msun / r); VZ[i] = 0;
    }
    w512_kepler_only_c(X, Y, Z, VX, VY, VZ, M8, ddt);
    *x = X[0]; *y = Y[0]; *z = Z[0]; *vx = VX[0]; *vy = VY[0]; *vz = VZ[0];
}

void py_hybrid_ias15_step(double Msun, double dt, int np, const struct py_cart* pert_t0,
                          double* x, double* y, double* z, double* vx, double* vy, double* vz) {
    // 1. Unwind K_{-dt/2} from mid-step to integer step start t_k.
    kepler_one(Msun, -0.5 * dt, x, y, z, vx, vy, vz);

    // 2. Adaptive 15th-order Gauss-Radau integration across [0, dt] in exact Sun + perturber field.
    struct reb_simulation* sub = reb_simulation_create();
    sub->G = 1.0;
    struct reb_particle sun = {0};
    sun.m = Msun;
    reb_simulation_add(sub, sun);
    for (int j = 0; j < np; j++) {
        struct reb_particle p = {0};
        p.m  = pert_t0[j].m;
        p.x  = pert_t0[j].x;  p.y  = pert_t0[j].y;  p.z  = pert_t0[j].z;
        p.vx = pert_t0[j].vx; p.vy = pert_t0[j].vy; p.vz = pert_t0[j].vz;
        reb_simulation_add(sub, p);
    }
    sub->N_active = 1 + np;
    struct reb_particle tp = {0};
    tp.x = *x; tp.y = *y; tp.z = *z; tp.vx = *vx; tp.vy = *vy; tp.vz = *vz;
    reb_simulation_add(sub, tp);
    reb_simulation_set_integrator(sub, "ias15");
    sub->dt = 0.02 * dt;
    reb_simulation_integrate(sub, dt);

    struct reb_particle s1 = sub->particles[0];
    struct reb_particle p1 = sub->particles[1 + np];
    *x  = p1.x  - s1.x;  *y  = p1.y  - s1.y;  *z  = p1.z  - s1.z;
    *vx = p1.vx - s1.vx; *vy = p1.vy - s1.vy; *vz = p1.vz - s1.vz;
    reb_simulation_free(sub);

    // 3. Rewind K_{-dt/2}(S_{k+1}) so the lane sits in the exact post-kick mid-leapfrog representation.
    kepler_one(Msun, -0.5 * dt, x, y, z, vx, vy, vz);
}
#endif
