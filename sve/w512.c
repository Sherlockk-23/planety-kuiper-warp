// w512.c: WHFast512 v2 kernel (REBOUND 5.2.3 integrator_whfast512.s) ported operation by operation.
// Compile with -DW512_SVE (and -march=...+sve -msve-vector-bits=512) for the SVE backend, otherwise the
// plain-C backend is built. Both use the same instruction sequence (FMA where the assembly uses FMA), so
// the Kepler step is bit-identical between backends; the interaction step differs only through the
// reciprocal square-root estimate (vrsqrt14pd on x86, frsqrte on SVE, exact 1/sqrt in C).
// Build the C backend with -ffp-contract=off so the compiler does not fuse additional operations.
#include <math.h>
#include <stdlib.h>
#include <string.h>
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
static inline v8 vdiv(v8 a, v8 b) { return svdiv_f64_x(PT, a, b); }
static inline v8 vsqrt(v8 a) { return svsqrt_f64_x(PT, a); }
static inline v8 vabs(v8 a) { return svabs_f64_x(PT, a); }
static inline v8 vfma(v8 a, v8 b, v8 c) { return svmla_f64_x(PT, c, a, b); }    // a*b + c
static inline v8 vfms(v8 a, v8 b, v8 c) { return svnmls_f64_x(PT, c, a, b); }   // a*b - c
static inline v8 vfnma(v8 a, v8 b, v8 c) { return svmls_f64_x(PT, c, a, b); }   // -(a*b) + c
static inline v8 vperm(v8 a, const uint64_t* idx) { return svtbl_f64(a, svld1_u64(PT, idx)); }
static inline m8 vlt(v8 a, v8 b) { return svcmplt_f64(PT, a, b); }             // ordered: NaN -> false
static inline v8 vsel(m8 m, v8 a, v8 b) { return svsel_f64(m, a, b); }
static inline int vany(m8 m) { return svptest_any(PT, m); }
static inline int vlane(m8 m, int i) {
    uint64_t t[8];
    svst1_u64(PT, t, svdup_n_u64_z(m, 1));
    return (int)t[i];
}
// 1/sqrt(a): 8-bit estimate + 3 Newton steps (x86 uses a 14-bit estimate + 2 steps of the same form).
static inline v8 vrsqrt(v8 a) {
    v8 y = svrsqrte_f64(a);
    y = vmul(y, svrsqrts_f64(vmul(a, y), y));
    return y;
}
#else
#define SFX(name) name##_c
typedef struct { double l[8]; } v8;
typedef struct { unsigned char l[8]; } m8;
#define LOOP for (int i = 0; i < 8; i++)
static inline v8 vld(const double* p) { v8 r; LOOP r.l[i] = p[i]; return r; }
static inline void vst(double* p, v8 a) { LOOP p[i] = a.l[i]; }
static inline v8 vset(double a) { v8 r; LOOP r.l[i] = a; return r; }
static inline v8 vadd(v8 a, v8 b) { v8 r; LOOP r.l[i] = a.l[i] + b.l[i]; return r; }
static inline v8 vsub(v8 a, v8 b) { v8 r; LOOP r.l[i] = a.l[i] - b.l[i]; return r; }
static inline v8 vmul(v8 a, v8 b) { v8 r; LOOP r.l[i] = a.l[i] * b.l[i]; return r; }
static inline v8 vdiv(v8 a, v8 b) { v8 r; LOOP r.l[i] = a.l[i] / b.l[i]; return r; }
static inline v8 vsqrt(v8 a) { v8 r; LOOP r.l[i] = sqrt(a.l[i]); return r; }
static inline v8 vabs(v8 a) { v8 r; LOOP r.l[i] = fabs(a.l[i]); return r; }
static inline v8 vfma(v8 a, v8 b, v8 c) { v8 r; LOOP r.l[i] = fma(a.l[i], b.l[i], c.l[i]); return r; }
static inline v8 vfms(v8 a, v8 b, v8 c) { v8 r; LOOP r.l[i] = fma(a.l[i], b.l[i], -c.l[i]); return r; }
static inline v8 vfnma(v8 a, v8 b, v8 c) { v8 r; LOOP r.l[i] = fma(-a.l[i], b.l[i], c.l[i]); return r; }
static inline v8 vperm(v8 a, const uint64_t* idx) { v8 r; LOOP r.l[i] = a.l[idx[i]]; return r; }
static inline m8 vlt(v8 a, v8 b) { m8 r; LOOP r.l[i] = a.l[i] < b.l[i]; return r; }
static inline v8 vsel(m8 m, v8 a, v8 b) { v8 r; LOOP r.l[i] = m.l[i] ? a.l[i] : b.l[i]; return r; }
static inline int vany(m8 m) { int any = 0; LOOP any |= m.l[i]; return any; }
static inline int vlane(m8 m, int i) { return m.l[i]; }
static inline v8 vrsqrt(v8 a) { v8 r; LOOP r.l[i] = 1.0 / sqrt(a.l[i]); return r; }
#undef LOOP
#endif

static inline double lane(v8 a, int i) {
    double t[8];
    vst(t, a);
    return t[i];
}

// Inverse factorials 1/k! and their rounding errors, bit-identical to the .IF0/.IF0_err tables.
static const uint64_t IF_BITS[20] = {
    0x3ff0000000000000, 0x3ff0000000000000, 0x3fe0000000000000, 0x3fc5555555555555, 0x3fa5555555555555,
    0x3f81111111111111, 0x3f56c16c16c16c17, 0x3f2a01a01a01a01a, 0x3efa01a01a01a01a, 0x3ec71de3a556c734,
    0x3e927e4fb7789f5c, 0x3e5ae64567f544e4, 0x3e21eed8eff8d898, 0x3de6124613a86d09, 0x3da93974a8c07c9d,
    0x3d6ae7f3e733b81f, 0x3d2ae7f3e733b81f, 0x3ce952c77030ad4a, 0x3ca6827863b97d97, 0x3c62f49b46814157};
static const uint64_t IF_ERR_BITS[6] = {0, 0, 0, 0xbc65555555555555, 0xbc45555555555555, 0xbc01111111111111};
static double IF[20], IF_ERR[6];
static void init_tables(void) {
    memcpy(IF, IF_BITS, sizeof IF);
    memcpy(IF_ERR, IF_ERR_BITS, sizeof IF_ERR);
}

static const uint64_t P4B[8] = {3, 2, 0, 1, 7, 6, 4, 5};  // vpermpd $0x4B
static const uint64_t P1E[8] = {2, 3, 1, 0, 6, 7, 5, 4};  // vpermpd $0x1E
static const uint64_t P55[8] = {1, 0, 3, 2, 5, 4, 7, 6};  // vshufpd $0x55
static const uint64_t P93[8] = {3, 0, 1, 2, 7, 4, 5, 6};  // vpermpd $0x93
static const uint64_t B3[8] = {4, 5, 6, 7, 1, 2, 3, 0};
static const uint64_t B4[8] = {5, 6, 7, 4, 2, 3, 0, 1};
static const uint64_t B34[8] = {7, 4, 5, 6, 0, 1, 2, 3};

// ---------------------------------------------------------------- Stiefel functions (mm_stiefel_*)
// Low accuracy (Gs0..Gs3) for the Halley iterations. n odd.
static inline void gs03(int n, v8 X, v8 beta, v8* G0, v8* G1, v8* G2, v8* G3) {
    int off = n;
    v8 X2 = vmul(X, X);
    v8 c3 = vset(IF[off--]);
    v8 c4 = vset(IF[off--]);
    v8 z = vmul(X2, beta);
    int it = (off - 1) / 2 - 1;
    for (int k = 0; k < it; k++) {
        c3 = vfnma(z, c3, vset(IF[off--]));
        c4 = vfnma(z, c4, vset(IF[off--]));
    }
    c3 = vfnma(z, c3, vset(IF[3]));
    v8 g0 = c4;
    c4 = vfnma(z, c4, vset(IF[2]));
    *G0 = vfnma(z, g0, vset(IF[1]));
    *G2 = vmul(c4, X2);
    c3 = vmul(c3, X);
    *G3 = vmul(c3, X2);
    *G1 = vfnma(z, c3, X);
}

// High accuracy (Gs1..Gs3), plain Horner, 19 terms (bisection fallback).
static inline void gs13(v8 X, v8 beta, v8* G1, v8* G2, v8* G3) {
    int off = 19;
    v8 X2 = vmul(X, X);
    v8 c3 = vset(IF[off--]);
    v8 c4 = vset(IF[off--]);
    v8 z = vmul(X2, beta);
    int it = (off - 1) / 2;
    for (int k = 0; k < it; k++) {
        c3 = vfnma(z, c3, vset(IF[off--]));
        c4 = vfnma(z, c4, vset(IF[off--]));
    }
    *G2 = vmul(c4, X2);
    c3 = vmul(c3, X);
    *G3 = vmul(c3, X2);
    *G1 = vfnma(z, c3, X);
}

// One compensated Horner step (comp_horner_step).
static inline void comp_step(v8 z, v8* C, v8* CLO, int k, int has_err) {
    v8 P = vmul(z, *C);
    v8 pe = vfms(z, *C, P);
    v8 ifk = vset(IF[k]);
    v8 Cn = vsub(ifk, P);
    v8 se = vsub(vsub(ifk, Cn), P);
    if (has_err) se = vsub(se, vset(IF_ERR[k]));
    *CLO = vfnma(z, *CLO, vsub(se, pe));
    *C = Cn;
}

// High accuracy (Gs1..Gs3), 19 terms with the last four Horner steps compensated.
static inline void gs13_comp(v8 X, v8 beta, v8* G1, v8* G2, v8* G3) {
    int off = 19;
    v8 X2 = vmul(X, X);
    v8 c3 = vset(IF[off--]);
    v8 c4 = vset(IF[off--]);
    v8 z = vmul(X2, beta);
    int it = (off - 1) / 2 - 2;
    for (int k = 0; k < it; k++) {
        c3 = vfnma(z, c3, vset(IF[off--]));
        c4 = vfnma(z, c4, vset(IF[off--]));
    }
    v8 lo3 = vset(0.0), lo4 = vset(0.0);
    comp_step(z, &c3, &lo3, 5, 1);
    comp_step(z, &c4, &lo4, 4, 1);
    comp_step(z, &c3, &lo3, 3, 1);
    comp_step(z, &c4, &lo4, 2, 0);
    c3 = vadd(c3, lo3);
    c4 = vadd(c4, lo4);
    *G2 = vmul(c4, X2);
    c3 = vmul(c3, X);
    *G3 = vmul(c3, X2);
    *G1 = vfnma(z, c3, X);
}

// ---------------------------------------------------------------- Kepler step (kepler_step)
// Bisection fallback for lanes that did not converge after 5 Newton iterations. Rare; done per lane on
// scalars with the same operation sequence as the vector code in the assembly.
static double fallback_lane(double X, double x, double y, double z, double vx, double vy, double vz, double r0,
                            double eta, double zeta, double beta, double M, double dt) {
    const double twopi = 6.283185307179586;
    double xmin = 0.0, xmax;
    int hyper = !(beta > 0.0);
    if (!hyper) {
        double sb = sqrt(beta);
        double invper = sb * beta / (twopi * M);
        double fl = floor(invper * dt);
        double xper = twopi / sb;
        xmin = xper * fl;
        xmax = xmin + xper;
    } else {
        double hx = fma(-z, vy, y * vz), hy = fma(-x, vz, z * vx), hz = fma(-y, vx, x * vy);
        double h2 = fma(hz, hz, fma(hy, hy, hx * hx));
        double ope = sqrt(1.0 - beta * h2 / (M * M)) + 1.0;
        double q = h2 / M / ope;
        double vq = sqrt(h2) / q;
        xmin = dt / (fabs(vq * dt) + r0);
        xmax = dt / q;
        if (dt < 0) { double t = xmin; xmin = xmax; xmax = t; }
    }
    X = (xmin + xmax) * 0.5;
    for (int it = 0;; it++) {
        v8 G1, G2, G3;
        gs13(vset(X), vset(beta), &G1, &G2, &G3);
        double s = fma(lane(G3, 0), zeta, fma(lane(G2, 0), eta, r0 * X));
        if (s > dt) xmax = X;
        else xmin = X;
        X = (xmin + xmax) * 0.5;
        if (it + 1 >= 52 && (!hyper || !(1e-15 * fabs(xmax + xmin) < fabs(xmax - xmin)))) break;
    }
    return X;
}

static inline void kepler(v8* X_, v8* Y_, v8* Z_, v8* VX_, v8* VY_, v8* VZ_, v8 M, v8 dt) {
    v8 x = *X_, y = *Y_, z = *Z_, vx = *VX_, vy = *VY_, vz = *VZ_;
    const v8 one = vset(1.0), half = vset(0.5);
    v8 r2 = vfma(z, z, vfma(y, y, vmul(x, x)));
    v8 v2 = vfma(vz, vz, vfma(vy, vy, vmul(vx, vx)));
    v8 r = vsqrt(r2);
    v8 ir = vdiv(one, r);
    v8 beta = vfms(vadd(M, M), ir, v2);
    v8 eta = vfma(vz, z, vfma(vy, y, vmul(vx, x)));
    v8 zeta = vfnma(beta, r, M);
    v8 X = vmul(dt, ir);
    v8 G0, G1, G2, G3;
    for (int h = 0; h < 2; h++) {  // mm_stiefel_Gs03 9 / 11 + halley
        gs03(h == 0 ? 9 : 11, X, beta, &G0, &G1, &G2, &G3);
        v8 f = vfma(r, X, vfma(eta, G2, vfms(zeta, G3, dt)));
        v8 fp = vfma(eta, G1, vfma(G2, zeta, r));
        v8 fpp = vfma(G1, zeta, vmul(G0, eta));
        v8 ffpp = vmul(vmul(fpp, f), half);
        v8 den = vfms(fp, fp, ffpp);
        X = vsub(X, vdiv(vmul(f, fp), den));
    }
    // Newton iterations on lanes that are still active (k4).
    m8 active = vlt(vset(-1.0), vset(0.0));  // all true
    const v8 eps = vset(1e-11);
    int converged = 0;
    for (int it = 0; it < 5; it++) {
        v8 Xold = X;
        gs13_comp(X, beta, &G1, &G2, &G3);
        v8 s = vfma(zeta, G2, vmul(G1, eta));
        v8 Xs = vsel(active, vmul(X, s), X);
        v8 num = vadd(vfnma(zeta, G3, vfnma(G2, eta, Xs)), dt);
        v8 Xn = vmul(num, vdiv(one, vadd(s, r)));
        X = vsel(active, Xn, Xold);
        active = vlt(eps, vabs(vsub(Xold, X)));
        if (!vany(active)) { converged = 1; break; }
    }
    if (!converged) {
        double Xa[8];
        vst(Xa, X);
        for (int i = 0; i < 8; i++)
            if (vlane(active, i))
                Xa[i] = fallback_lane(Xa[i], lane(x, i), lane(y, i), lane(z, i), lane(vx, i), lane(vy, i),
                                      lane(vz, i), lane(r, i), lane(eta, i), lane(zeta, i), lane(beta, i),
                                      lane(M, i), lane(dt, i));
        X = vld(Xa);
    }
    gs13_comp(X, beta, &G1, &G2, &G3);
    v8 rn = vfma(zeta, G2, vfma(eta, G1, r));
    v8 irn = vdiv(one, rn);
    v8 mg2 = vmul(G2, M);
    v8 nf = vmul(ir, mg2);        // 1 - f
    v8 ngd = vmul(mg2, irn);      // 1 - gd
    v8 g = vfnma(M, G3, dt);
    v8 nfd = vmul(irn, vmul(ir, vmul(G1, M)));  // -fd
    *X_ = vfma(vx, g, vfnma(nf, x, x));
    *Y_ = vfma(vy, g, vfnma(nf, y, y));
    *Z_ = vfma(vz, g, vfnma(nf, z, z));
    *VX_ = vfnma(nfd, x, vfnma(ngd, vx, vx));
    *VY_ = vfnma(nfd, y, vfnma(ngd, vy, vy));
    *VZ_ = vfnma(nfd, z, vfnma(ngd, vz, vz));
}

// ---------------------------------------------------------------- Interaction step (interaction_step)
static inline void mat8_mul3(const double* mat, v8 a0, v8 a1, v8 a2, v8* o0, v8* o1, v8* o2) {
    double b0[8], b1[8], b2[8];
    vst(b0, a0);
    vst(b1, a1);
    vst(b2, a2);
    v8 row = vld(mat);
    v8 e0 = vmul(vset(b0[0]), row), e1 = vmul(vset(b1[0]), row), e2 = vmul(vset(b2[0]), row);
    row = vld(mat + 8);
    v8 d0 = vmul(vset(b0[1]), row), d1 = vmul(vset(b1[1]), row), d2 = vmul(vset(b2[1]), row);
    for (int k = 2; k < 8; k += 2) {
        row = vld(mat + 8 * k);
        e0 = vfma(vset(b0[k]), row, e0); e1 = vfma(vset(b1[k]), row, e1); e2 = vfma(vset(b2[k]), row, e2);
        row = vld(mat + 8 * (k + 1));
        d0 = vfma(vset(b0[k + 1]), row, d0); d1 = vfma(vset(b1[k + 1]), row, d1); d2 = vfma(vset(b2[k + 1]), row, d2);
    }
    *o0 = vadd(e0, d0);
    *o1 = vadd(e1, d1);
    *o2 = vadd(e2, d2);
}

// gravity_prefactor: mult / r^3 for separation (dx,dy,dz); mult==NULL means 1.
static inline v8 grav_pref(v8 dx, v8 dy, v8 dz, const v8* mult) {
    v8 a = vfma(dz, dz, vfma(dy, dy, vmul(dx, dx)));
    v8 y = vrsqrt(a);
    v8 ha = vmul(vset(0.5), a);
    for (int k = 0; k < 2; k++) y = vmul(y, vfnma(ha, vmul(y, y), vset(1.5)));
    v8 y2 = vmul(y, y);
    return mult ? vmul(y2, vmul(*mult, y)) : vmul(y2, y);
}

static inline void interaction(const struct w512* w, v8 x, v8 y, v8 z, v8* VX, v8* VY, v8* VZ, v8 M, v8 dt,
                               v8 mm0dt, v8 grpre, v8 m) {
    v8 r2 = vfma(z, z, vfma(y, y, vmul(x, x)));
    v8 r3 = vmul(vsqrt(r2), r2);
    v8 t6 = vdiv(vmul(dt, M), r3);
    v8 vx = vfma(x, t6, *VX), vy = vfma(y, t6, *VY), vz = vfma(z, t6, *VZ);
    v8 hx, hy, hz;
    mat8_mul3(w->j2h, x, y, z, &hx, &hy, &hz);
    v8 h2 = vfma(hz, hz, vfma(hy, hy, vmul(hx, hx)));
    v8 h3 = vmul(vsqrt(h2), h2);
    v8 t8 = vdiv(mm0dt, h3);
    v8 hvx = vmul(t8, hx), hvy = vmul(t8, hy), hvz = vmul(t8, hz);
    v8 t7 = vdiv(vmul(grpre, dt), vmul(h2, h2));
    hvx = vfma(t7, hx, hvx); hvy = vfma(t7, hy, hvy); hvz = vfma(t7, hz, hvz);
    v8 dtm = vmul(m, dt);
    v8 dx, dy, dz, pf, t5;
    // Block A: pairs (0,3),(1,2),(0,2),(1,3) per 256-bit half.
    dx = vsub(hx, vperm(hx, P4B)); dy = vsub(hy, vperm(hy, P4B)); dz = vsub(hz, vperm(hz, P4B));
    pf = grav_pref(dx, dy, dz, NULL);
    t5 = vmul(pf, vperm(dtm, P4B));
    hvx = vfnma(t5, dx, hvx); hvy = vfnma(t5, dy, hvy); hvz = vfnma(t5, dz, hvz);
    t5 = vperm(vmul(pf, dtm), P1E);
    hvx = vfma(t5, vperm(dx, P1E), hvx); hvy = vfma(t5, vperm(dy, P1E), hvy); hvz = vfma(t5, vperm(dz, P1E), hvz);
    // Block B: neighbouring pairs, each computed twice.
    v8 dtms = vperm(dtm, P55);
    dx = vsub(hx, vperm(hx, P55)); dy = vsub(hy, vperm(hy, P55)); dz = vsub(hz, vperm(hz, P55));
    pf = grav_pref(dx, dy, dz, &dtms);
    hvx = vfnma(pf, dx, hvx); hvy = vfnma(pf, dy, hvy); hvz = vfnma(pf, dz, hvz);
    // Block C: cross-half pairs.
    dx = vsub(hx, vperm(hx, B3)); dy = vsub(hy, vperm(hy, B3)); dz = vsub(hz, vperm(hz, B3));
    pf = grav_pref(dx, dy, dz, NULL);
    t5 = vmul(pf, vperm(dtm, B3));
    hvx = vfnma(t5, dx, hvx); hvy = vfnma(t5, dy, hvy); hvz = vfnma(t5, dz, hvz);
    t5 = vmul(pf, dtm);
    v8 cx = vmul(t5, dx), cy = vmul(t5, dy), cz = vmul(t5, dz);
    // Block D.
    dx = vsub(hx, vperm(hx, B4)); dy = vsub(hy, vperm(hy, B4)); dz = vsub(hz, vperm(hz, B4));
    pf = grav_pref(dx, dy, dz, NULL);
    t5 = vmul(pf, vperm(dtm, B4));
    hvx = vfnma(t5, dx, hvx); hvy = vfnma(t5, dy, hvy); hvz = vfnma(t5, dz, hvz);
    t5 = vperm(vmul(pf, dtm), P93);
    cx = vfma(t5, vperm(dx, P93), cx); cy = vfma(t5, vperm(dy, P93), cy); cz = vfma(t5, vperm(dz, P93), cz);
    hvx = vadd(hvx, vperm(cx, B34)); hvy = vadd(hvy, vperm(cy, B34)); hvz = vadd(hvz, vperm(cz, B34));
    // Heliocentric delta-v to Jacobi, then kick.
    v8 dvx, dvy, dvz;
    mat8_mul3(w->i2j, hvx, hvy, hvz, &dvx, &dvy, &dvz);
    *VX = vadd(dvx, vx);
    *VY = vadd(dvy, vy);
    *VZ = vadd(dvz, vz);
}

// ---------------------------------------------------------------- public API
void SFX(w512_kepler_only)(double* x, double* y, double* z, double* vx, double* vy, double* vz, const double* M,
                           double dt) {
    init_tables();
    v8 X = vld(x), Y = vld(y), Z = vld(z), VX = vld(vx), VY = vld(vy), VZ = vld(vz);
    kepler(&X, &Y, &Z, &VX, &VY, &VZ, vld(M), vset(dt));
    vst(x, X); vst(y, Y); vst(z, Z); vst(vx, VX); vst(vy, VY); vst(vz, VZ);
}

void SFX(w512_steps)(struct w512* w, uint64_t n) {
    if (n == 0) return;
    init_tables();
    v8 x = vld(w->x), y = vld(w->y), z = vld(w->z), vx = vld(w->vx), vy = vld(w->vy), vz = vld(w->vz);
    const v8 M = vld(w->M), m = vld(w->m), dt = vset(w->dt), grpre = vld(w->gr_prefac);
    const v8 mm0dt = vmul(vset(-1.0), vmul(vld(w->M0), dt));  // sign flip of M0*dt is exact
    uint64_t k = 0;
    if (w->synchronized) {  // first half drift, then the loop starts with an interaction
        kepler(&x, &y, &z, &vx, &vy, &vz, M, vset(0.5 * w->dt));
        interaction(w, x, y, z, &vx, &vy, &vz, M, dt, mm0dt, grpre, m);
        w->synchronized = 0;
        k = 1;
    }
    for (; k < n; k++) {
        kepler(&x, &y, &z, &vx, &vy, &vz, M, dt);
        interaction(w, x, y, z, &vx, &vy, &vz, M, dt, mm0dt, grpre, m);
    }
    vst(w->x, x); vst(w->y, y); vst(w->z, z); vst(w->vx, vx); vst(w->vy, vy); vst(w->vz, vz);
    w->steps += n;
}

// recalculate_constants + inertial_to_jacobi_posvel of integrator_whfast512.c for N_systems=1, N=9.
void SFX(w512_load)(struct w512* w, struct reb_simulation* r, int gr) {
    if (r->N != 9 || r->G != 1.0) abort();
    memset(w, 0, sizeof *w);
    const struct reb_particle* p = r->particles;
    double i2h[64] = {0};
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < i + 2; j++) w->M[i] += p[j].m;
    double ms = p[0].m;
    for (int i = 1; i < 9; i++) {
        for (int j = i; j < 9; j++) w->i2j[(i - 1) + 8 * (j - 1)] += p[j].m / ms;
        for (int j = 1; j < 9; j++) i2h[(i - 1) + 8 * (j - 1)] += p[j].m / p[0].m;
        i2h[(i - 1) + 8 * (i - 1)] += 1.0;
        w->i2j[(i - 1) + 8 * (i - 1)] += 1.0;
        w->j2i[(i - 1) + 8 * (i - 1)] += ms / (ms + p[i].m);
        ms += p[i].m;
        if (i < 8)
            for (int ii = i; ii > 0; ii--) w->j2i[(ii - 1) + 8 * i] -= p[i + 1].m / (ms + p[i + 1].m);
        w->M0[i - 1] = p[0].m;
    }
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++)
            for (int k = 0; k < 8; k++) w->j2h[i + 8 * j] += i2h[i + 8 * k] * w->j2i[k + 8 * j];
    const double c = 10065.32;
    for (int i = 0; i < 8; i++) w->gr_prefac[i] = gr ? -6. * p[0].m * p[0].m / (c * c) : 0.0;
    w->dt = r->dt;
    w->com = reb_simulation_com(r);
    double t[6][9];
    for (int i = 0; i < 9; i++) {
        t[0][i] = p[i].x - w->com.x; t[1][i] = p[i].y - w->com.y; t[2][i] = p[i].z - w->com.z;
        t[3][i] = p[i].vx - w->com.vx; t[4][i] = p[i].vy - w->com.vy; t[5][i] = p[i].vz - w->com.vz;
    }
    double* dst[6] = {w->x, w->y, w->z, w->vx, w->vy, w->vz};
    for (int q = 0; q < 6; q++)
        for (int i = 0; i < 8; i++) {
            double s = 0;
            for (int j = 0; j < 8; j++) s += t[q][j + 1] * w->i2j[8 * j + i];
            dst[q][i] = s;
        }
    for (int i = 0; i < 8; i++) w->m[i] = p[i + 1].m;
    w->synchronized = 1;
}

// Synchronized inertial state into r (half drift on a copy, Jacobi -> inertial, COM drift).
void SFX(w512_store)(const struct w512* w, struct reb_simulation* r) {
    v8 x = vld(w->x), y = vld(w->y), z = vld(w->z), vx = vld(w->vx), vy = vld(w->vy), vz = vld(w->vz);
    if (!w->synchronized) {
        init_tables();
        kepler(&x, &y, &z, &vx, &vy, &vz, vld(w->M), vset(0.5 * w->dt));
    }
    double s[6][8];
    vst(s[0], x); vst(s[1], y); vst(s[2], z); vst(s[3], vx); vst(s[4], vy); vst(s[5], vz);
    struct reb_particle* p = r->particles;
    double out[6][9] = {{0}};
    for (int q = 0; q < 6; q++) {
        for (int i = 0; i < 8; i++) {
            double acc = 0;
            for (int j = 0; j < 8; j++) acc += s[q][j] * w->j2i[8 * j + i];
            out[q][i + 1] = acc;
        }
        for (int i = 1; i < 9; i++) out[q][0] -= p[i].m / p[0].m * out[q][i];
    }
    const double tc = w->steps * w->dt;
    for (int i = 0; i < 9; i++) {
        p[i].x = out[0][i] + (w->com.x + w->com.vx * tc);
        p[i].y = out[1][i] + (w->com.y + w->com.vy * tc);
        p[i].z = out[2][i] + (w->com.z + w->com.vz * tc);
        p[i].vx = out[3][i] + w->com.vx;
        p[i].vy = out[4][i] + w->com.vy;
        p[i].vz = out[5][i] + w->com.vz;
    }
    r->t = w->steps * w->dt;
}
