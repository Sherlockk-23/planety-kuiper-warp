// test_verdict.c: Unit tests for four-zone mean-plane observables and the Hybrid
// SVE-MVS + Hill-sphere IAS15 close-encounter propagator.
//   1. Invariable-plane rotation & tilt/dispersion reductions (chunk additivity, zero baseline tilt).
//   2. Close-encounter hybrid fallback: a test particle passing deep inside a 10-M_earth Planet Y
//      Hill sphere (~0.35 AU << R_Hill ~ 2.16 AU) matches the full REBOUND IAS15 oracle while the
//      other 7 SIMD sibling lanes remain bit-identical to undisturbed py_ens_step_c.
#include "planety.h"
#include "py_ens.h"
#include "check.h"
#include <math.h>
#include <string.h>

#define DEG (M_PI / 180.0)
#define M_EARTH_IN_MSUN 3.0034896e-6

static struct reb_orbit helio_orbit(double M, double x, double y, double z,
                                    double vx, double vy, double vz) {
    struct reb_particle sun = {0}; sun.m = M;
    struct reb_particle p = {0}; p.x = x; p.y = y; p.z = z; p.vx = vx; p.vy = vy; p.vz = vz;
    return reb_orbit_from_particle(1.0, p, sun);
}

static void test_invariable_and_dispersion(void) {
    struct py_cart all[16];
    int nall = py_read_ic("ic/ss_rebound523.txt", all, 16);
    CHECK(nall == 9, "expected 9 bodies in solar IC, got %d", nall);
    struct py_cart g[5] = {all[0], all[5], all[6], all[7], all[8]};

    double nx, ny, nz;
    py_invariable_normal(g, 5, &nx, &ny, &nz);
    double nm = sqrt(nx * nx + ny * ny + nz * nz);
    CHECK(fabs(nm - 1.0) < 1e-14, "invariable normal not unit: %.15g", nm);
    // Solar System giant-planet invariable plane is tilted ~1.58 deg from J2000 ecliptic.
    double tilt_deg = acos(nz) / DEG;
    CHECK(tilt_deg > 1.2 && tilt_deg < 2.0, "unexpected invariable plane tilt %.4f deg", tilt_deg);

    double R[9];
    py_rot_from_normal(nx, ny, nz, R);
    double zx = 0, zy = 0, zz = 1;
    py_apply_rot(R, &zx, &zy, &zz);
    CHECK(fabs(zx - nx) + fabs(zy - ny) + fabs(zz - nz) < 1e-14,
          "rotation did not map +z to invariable normal");

    // Build a ring of 24 Cold-Classical particles with free inclination 1.5 deg around (nx,ny,nz).
    const int N = 24;
    const double ifree = 1.5 * DEG;
    struct reb_particle sun = {0}; sun.m = g[0].m;
    double sx1 = 0, sy1 = 0, sz1 = 0, sx2 = 0, sy2 = 0, sz2 = 0;
    for (int k = 0; k < N; k++) {
        double Om = 2.0 * M_PI * k / N;
        struct reb_particle p = reb_particle_from_orbit(1.0, sun, 0.0, 44.0, 0.03, ifree, Om, 0.5, 1.0);
        py_apply_rot(R, &p.x, &p.y, &p.z);
        py_apply_rot(R, &p.vx, &p.vy, &p.vz);
        struct reb_orbit o = reb_orbit_from_particle(1.0, p, sun);
        double hm = sqrt(o.hvec.x * o.hvec.x + o.hvec.y * o.hvec.y + o.hvec.z * o.hvec.z);
        double hx = o.hvec.x / hm, hy = o.hvec.y / hm, hz = o.hvec.z / hm;
        if (k < N / 2) { sx1 += hx; sy1 += hy; sz1 += hz; }
        else           { sx2 += hx; sy2 += hy; sz2 += hz; }
    }
    double sx = sx1 + sx2, sy = sy1 + sy2, sz = sz1 + sz2;
    double dtilt = py_plane_tilt_to(sx, sy, sz, nx, ny, nz);
    CHECK(dtilt < 1e-12, "ring mean plane drifted from invariable normal by %.3e rad", dtilt);

    double disp = py_dispersion_of_sum(sx, sy, sz, N);
    double want_disp = 2.0 * sin(0.5 * ifree);   // exact spherical chordal RMS for uniform ring
    CHECK(fabs(disp - want_disp) < 1e-12, "dispersion %.12g != %.12g", disp, want_disp);
    CHECK(fabs(disp / DEG - 1.5) < 0.002, "dispersion %.4f deg != 1.5 deg", disp / DEG);
}

static void test_close_encounter_hybrid(void) {
    const double Msun = 1.0;
    const double mpy = 10.0 * M_EARTH_IN_MSUN;
    const double apy = 100.0;
    const double rhill = apy * cbrt(mpy / (3.0 * Msun));   // ~2.155 AU
    const double rcrit = 5.0 * rhill;
    const double dt_yr = 0.4, dt = dt_yr * PY_YR;
    const long nsteps = 500;                                // 200 yr window straddling deep encounter

    // Planet Y at a = 100 AU circular in xy-plane, starting near f = 0.
    struct reb_particle sun0 = {0}; sun0.m = Msun;
    struct reb_particle py0 = reb_particle_from_orbit(1.0, sun0, mpy, apy, 0.0, 0.0, 0.0, 0.0, -0.06);

    // Place a test particle on an inclined crossing orbit arranged to pass within ~0.35 AU of Planet Y
    // near t ~ 100 yr (250 steps): integrate backward 100 yr from the closest-approach state with IAS15!
    double t_ca = 100.0 * PY_YR;
    struct reb_simulation* fwd = reb_simulation_create();
    fwd->G = 1.0;
    reb_simulation_add(fwd, sun0);
    reb_simulation_add(fwd, py0);
    reb_simulation_set_integrator(fwd, "ias15");
    reb_simulation_integrate(fwd, t_ca);
    struct reb_particle s_ca = fwd->particles[0], p_ca = fwd->particles[1];

    // At closest approach, offset test particle by +0.35 AU in z and give it tilted crossing velocity.
    struct reb_simulation* bwd = reb_simulation_create();
    bwd->G = 1.0;
    reb_simulation_add(bwd, s_ca);
    reb_simulation_add(bwd, p_ca);
    bwd->N_active = 2;
    struct reb_particle tp_ca = {0};
    tp_ca.x  = p_ca.x + 0.25;
    tp_ca.y  = p_ca.y;
    tp_ca.z  = p_ca.z + 0.25;
    tp_ca.vx = p_ca.vx - 0.015;
    tp_ca.vy = p_ca.vy * 0.94;
    tp_ca.vz = p_ca.vz + 0.012;
    reb_simulation_add(bwd, tp_ca);
    reb_simulation_set_integrator(bwd, "ias15");
    bwd->dt = -0.01 * dt;
    reb_simulation_integrate(bwd, -t_ca);

    // Extract exact heliocentric initial conditions at t = 0.
    struct reb_particle bs = bwd->particles[0], bp = bwd->particles[1], bt = bwd->particles[2];
    struct py_cart py_init = {mpy, bp.x - bs.x, bp.y - bs.y, bp.z - bs.z,
                              bp.vx - bs.vx, bp.vy - bs.vy, bp.vz - bs.vz};
    double tx0 = bt.x - bs.x, ty0 = bt.y - bs.y, tz0 = bt.z - bs.z;
    double tvx0 = bt.vx - bs.vx, tvy0 = bt.vy - bs.vy, tvz0 = bt.vz - bs.vz;
    reb_simulation_free(fwd);
    reb_simulation_free(bwd);

    // 1. Oracle: full REBOUND IAS15 over [0, 200 yr].
    struct reb_simulation* ref = reb_simulation_create();
    ref->G = 1.0;
    reb_simulation_add(ref, sun0);
    struct reb_particle py_p = {0};
    py_p.m = py_init.m; py_p.x = py_init.x; py_p.y = py_init.y; py_p.z = py_init.z;
    py_p.vx = py_init.vx; py_p.vy = py_init.vy; py_p.vz = py_init.vz;
    reb_simulation_add(ref, py_p);
    ref->N_active = 2;
    struct reb_particle tp_p = {0};
    tp_p.x = tx0; tp_p.y = ty0; tp_p.z = tz0; tp_p.vx = tvx0; tp_p.vy = tvy0; tp_p.vz = tvz0;
    reb_simulation_add(ref, tp_p);
    reb_simulation_set_integrator(ref, "ias15");
    reb_simulation_integrate(ref, nsteps * dt);
    struct reb_orbit o_ref = reb_orbit_from_particle(1.0, ref->particles[2], ref->particles[0]);

    // 2. Plain fixed-step MVS (no Hill fallback) vs 3. Hybrid SVE-MVS + Hill-IAS15 fallback.
    double Xm[8], Ym[8], Zm[8], VXm[8], VYm[8], VZm[8];
    double Xh[8], Yh[8], Zh[8], VXh[8], VYh[8], VZh[8];
    Xm[0] = Xh[0] = tx0;  Ym[0] = Yh[0] = ty0;  Zm[0] = Zh[0] = tz0;
    VXm[0] = VXh[0] = tvx0; VYm[0] = VYh[0] = tvy0; VZm[0] = VZh[0] = tvz0;
    for (int i = 1; i < 8; i++) {
        struct reb_particle sp = reb_particle_from_orbit(1.0, sun0, 0.0, 140.0 + 10.0 * i,
                                                         0.08, (3.0 + i) * DEG, 0.5 * i, 1.0, 2.0);
        Xm[i] = Xh[i] = sp.x;   Ym[i] = Yh[i] = sp.y;   Zm[i] = Zh[i] = sp.z;
        VXm[i] = VXh[i] = sp.vx; VYm[i] = VYh[i] = sp.vy; VZm[i] = VZh[i] = sp.vz;
    }
    struct py_ens em = {8, Msun, dt, Xm, Ym, Zm, VXm, VYm, VZm, 1};
    struct py_ens eh = {8, Msun, dt, Xh, Yh, Zh, VXh, VYh, VZh, 1};

    // Perturber simulation stepped cleanly by half-steps dt/2 without IAS15 exact_finish_time overhead.
    struct py_cart pcart[2] = {{Msun, 0, 0, 0, 0, 0, 0}, py_init};
    struct reb_simulation* P = py_build_cart(pcart, 2, NULL, 0, 0.5 * dt_yr, PY_WHFAST);
    P->exact_finish_time = 0;

    double rcrit2[1] = {rcrit * rcrit};
    uint8_t cflag[8];
    long total_enc = 0, sibling_enc = 0;
    for (long s = 0; s < nsteps; s++) {
        // Record perturber heliocentric state at integer step start t_s = s * dt.
        struct py_cart pt0[1];
        pt0[0].m  = P->particles[1].m;
        pt0[0].x  = P->particles[1].x  - P->particles[0].x;
        pt0[0].y  = P->particles[1].y  - P->particles[0].y;
        pt0[0].z  = P->particles[1].z  - P->particles[0].z;
        pt0[0].vx = P->particles[1].vx - P->particles[0].vx;
        pt0[0].vy = P->particles[1].vy - P->particles[0].vy;
        pt0[0].vz = P->particles[1].vz - P->particles[0].vz;

        // Step P by dt/2 to t_{s + 1/2} for the MVS kick.
        reb_simulation_steps(P, 1);
        double pm[1] = {P->particles[1].m};
        double px[1] = {P->particles[1].x - P->particles[0].x};
        double py[1] = {P->particles[1].y - P->particles[0].y};
        double pz[1] = {P->particles[1].z - P->particles[0].z};

        py_ens_step_c(&em, 1, pm, px, py, pz);
        int nc = py_ens_step_ex_c(&eh, 1, pm, px, py, pz, rcrit2, cflag);
        if (nc > 0) {
            for (int i = 0; i < 8; i++) {
                if (!cflag[i]) continue;
                if (i == 0) total_enc++; else sibling_enc++;
                py_hybrid_ias15_step(Msun, dt, 1, pt0,
                                     &Xh[i], &Yh[i], &Zh[i], &VXh[i], &VYh[i], &VZh[i]);
            }
        }
        // Step P by another dt/2 to reach integer boundary t_{s+1}.
        reb_simulation_steps(P, 1);
    }
    py_ens_sync_c(&em);
    py_ens_sync_c(&eh);

    CHECK(total_enc > 0, "expected Hill-sphere encounter trigger on lane 0, got 0");
    CHECK(sibling_enc == 0, "unexpected encounter trigger on distant sibling lanes: %ld", sibling_enc);

    // Sibling lanes 1..7 must be bit-identical between plain MVS and Hybrid!
    for (int i = 1; i < 8; i++) {
        CHECK(Xm[i] == Xh[i] && Ym[i] == Yh[i] && Zm[i] == Zh[i] &&
              VXm[i] == VXh[i] && VYm[i] == VYh[i] && VZm[i] == VZh[i],
              "sibling lane %d altered by lane 0 hybrid fallback", i);
    }

    struct reb_orbit o_mvs = helio_orbit(Msun, Xm[0], Ym[0], Zm[0], VXm[0], VYm[0], VZm[0]);
    struct reb_orbit o_hyb = helio_orbit(Msun, Xh[0], Yh[0], Zh[0], VXh[0], VYh[0], VZh[0]);
    double err_mvs_a = fabs(o_mvs.a - o_ref.a);
    double err_hyb_a = fabs(o_hyb.a - o_ref.a);
    CHECK(err_hyb_a < 0.05, "hybrid post-encounter |da| %.6g AU too large (ref a=%.4f)", err_hyb_a, o_ref.a);
    CHECK(fabs(o_hyb.inc - o_ref.inc) < 0.05 * DEG,
          "hybrid post-encounter |dinc| %.6g deg too large", fabs(o_hyb.inc - o_ref.inc) / DEG);
    CHECK(err_hyb_a < 0.1 * err_mvs_a,
          "hybrid |da|=%.4g not >=10x better than plain MVS |da|=%.4g", err_hyb_a, err_mvs_a);

    reb_simulation_free(ref);
    reb_simulation_free(P);
}

int main(void) {
    test_invariable_and_dispersion();
    test_close_encounter_hybrid();
    return CHECK_DONE("verdict");
}
