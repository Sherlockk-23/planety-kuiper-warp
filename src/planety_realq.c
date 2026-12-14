// planety_realq.c: Real-Observed-Perihelion (Siraj, Chyba & Tremaine 2025 Table 1, q > 30 AU) +
// Bias-Free Bessel-I0 von Mises MLE + Co-Rotating Nodal Frame + Multi-Epoch (0.1..4.5 Gyr)
// Crucial-Experiment runner for the Planet Y hypothesis.
//
// Closes all three physical/observational loopholes identified in the adversarial audit of verdict_1gyr:
//   1. Initializes distant TNOs from the EXACT 46 observed high-eccentricity (q > 30 AU) non-resonant
//      orbits of Siraj, Chyba & Tremaine (2025, Table 1) with randomized (Omega, omega, M), alongside
//      a primordial razor-thin Cold Classical cohort (42-47 AU) and realistic q in [30.5, 48] AU
//      inner distant TNOs (50-80 AU, von Mises gamma = 20).
//   2. Bins distant TNOs by PRESENT-DAY barycentric/heliocentric (a(t), q(t) > 30 AU) at multiple
//      milestone epochs (100, 250, 500, 1000, 2000, 3000, 4500 Myr) in a single continuous run,
//      recording giant-planet back-reaction (Neptune tilt & 4-giant angular-momentum drift).
//   3. Evaluates BOTH chunk-additive Planet-Y-nodal-frame snapshot & co-rotating time-averaged forced
//      vectors (eliminating inertial precession cancellation) AND Siraj+2025's exact Eq. (17) Bessel-I0
//      von Mises maximum-likelihood estimator across independent finite-N Table-1 mock surveys.
//
// Usage: planety_realq M_earth a_AU e inc_deg Omega_deg T_Myr n_clones seed out [ic_path] [full|fast_j2]
#include "planety.h"
#include "py_ens.h"
#include "w512.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define M_EARTH_IN_MSUN 3.0034896e-6
#define DEG (M_PI / 180.0)

#ifdef PY_USE_SVE
#define STEP_EX py_ens_step_ex_sve
#define SYNC_ENS py_ens_sync_sve
#define BACKEND_NAME "sve"
#else
#define STEP_EX py_ens_step_ex_c
#define SYNC_ENS py_ens_sync_c
#define BACKEND_NAME "c"
#endif

#define N_CC_PER_CLONE  16
#define N_Z1_PER_CLONE  18
#define N_T1_PER_CLONE  PY_N_SIRAJ_TABLE1   // 46 (33 in 80-200 AU + 13 in 200-400 AU)
#define N_PER_CLONE     (N_CC_PER_CLONE + N_Z1_PER_CLONE + N_T1_PER_CLONE)   // 80 (exact multiple of 8)

static double urand(uint64_t* s) {
    *s += 0x9E3779B97F4A7C15ull;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return (z >> 11) * (1.0 / 9007199254740992.0);
}

// Sample inclination from von Mises-Fisher exp(gamma * cos(inc)) around +z.
static double sample_vmf_inc(uint64_t* s, double gamma) {
    double u = urand(s);
    if (u < 1e-15) u = 1e-15;
    double cth = 1.0 + log(u + (1.0 - u) * exp(-2.0 * gamma)) / gamma;
    if (cth < -1.0) cth = -1.0;
    if (cth >  1.0) cth =  1.0;
    return acos(cth);
}

static void park_lane(double Msun, int idx,
                      double* x, double* y, double* z, double* vx, double* vy, double* vz) {
    double r = 2000.0 + (double)(idx % 256);
    x[idx] = r; y[idx] = 0.0; z[idx] = 0.0;
    vx[idx] = 0.0; vy[idx] = sqrt(Msun / r); vz[idx] = 0.0;
}

static double g_q2 = 0.0, g_j2_nx = 0.0, g_j2_ny = 0.0, g_j2_nz = 1.0;
static void j2_force_cb(struct reb_simulation* const r) {
    const struct reb_particle s0 = r->particles[0];
    for (int j = 1; j < r->N_active; j++) {
        double ax, ay, az;
        py_j2_accel(g_q2, g_j2_nx, g_j2_ny, g_j2_nz,
                    r->particles[j].x - s0.x, r->particles[j].y - s0.y, r->particles[j].z - s0.z,
                    &ax, &ay, &az);
        r->particles[j].ax += ax; r->particles[j].ay += ay; r->particles[j].az += az;
        double f = r->particles[j].m / s0.m;
        r->particles[0].ax -= f * ax; r->particles[0].ay -= f * ay; r->particles[0].az -= f * az;
    }
}

static void get_py_nodal_dir(const struct reb_simulation* P, int has_py, int py_idx, const double R_inv[9],
                             double* py_hx, double* py_hy,
                             double* py_a, double* py_e, double* py_inc_deg, double* py_Om_deg) {
    if (!has_py) {
        *py_hx = 1.0; *py_hy = 0.0;
        *py_a = 0.0; *py_e = 0.0; *py_inc_deg = 0.0; *py_Om_deg = 0.0;
        return;
    }
    struct reb_orbit oy = reb_orbit_from_particle(1.0, P->particles[py_idx], P->particles[0]);
    double hx = oy.hvec.x, hy = oy.hvec.y, hz = oy.hvec.z;
    double hm = sqrt(hx * hx + hy * hy + hz * hz);
    if (hm > 0.0) { hx /= hm; hy /= hm; hz /= hm; }
    else { hx = 0; hy = 0; hz = 1; }
    py_apply_rot_t(R_inv, &hx, &hy, &hz);
    *py_hx = hx; *py_hy = hy;
    *py_a = oy.a; *py_e = oy.e;
    if (hz > 1.0) hz = 1.0; else if (hz < -1.0) hz = -1.0;
    *py_inc_deg = acos(hz) / DEG;
    *py_Om_deg  = atan2(hx, -hy) / DEG;
}

int main(int argc, char** argv) {
    if (argc < 10) {
        fprintf(stderr,
                "usage: %s M_earth a_AU e inc_deg Omega_deg T_Myr n_clones seed out [ic]\n",
                argv[0]);
        return 2;
    }
    double M_earth = atof(argv[1]);
    double M_py = M_earth * M_EARTH_IN_MSUN;
    double a_py = atof(argv[2]), e_py = atof(argv[3]);
    double inc_py = atof(argv[4]) * DEG, Om_py = atof(argv[5]) * DEG;
    double T_myr = atof(argv[6]);
    int n_clones = atoi(argv[7]);
    if (n_clones <= 0) { fprintf(stderr, "realq: n_clones must be > 0\n"); return 2; }
    uint64_t seed = strtoull(argv[8], NULL, 10);
    const char* out_path = argv[9];
    const char* ic = argc > 10 ? argv[10] : "ic/ss_rebound523.txt";
    int fast_j2 = (argc > 11 && strcmp(argv[11], "fast_j2") == 0);

    struct py_cart all[16];
    int nall = py_read_ic(ic, all, 16);
    if (nall != 9) { fprintf(stderr, "realq: expected 9 bodies, got %d\n", nall); return 2; }
    struct py_cart giants[5] = {all[0], all[5], all[6], all[7], all[8]};
    double Msun = giants[0].m;

    // Initial giant-planet invariable plane normal, rotation matrix, and 5-body barycenter.
    double inv_nx, inv_ny, inv_nz, R_inv[9];
    py_invariable_normal(giants, 5, &inv_nx, &inv_ny, &inv_nz);
    py_rot_from_normal(inv_nx, inv_ny, inv_nz, R_inv);

    double M_bary5 = 0.0, b5x = 0, b5y = 0, b5z = 0, b5vx = 0, b5vy = 0, b5vz = 0;
    for (int i = 0; i < 5; i++) {
        M_bary5 += giants[i].m;
        b5x  += giants[i].m * giants[i].x;  b5y  += giants[i].m * giants[i].y;  b5z  += giants[i].m * giants[i].z;
        b5vx += giants[i].m * giants[i].vx; b5vy += giants[i].m * giants[i].vy; b5vz += giants[i].m * giants[i].vz;
    }
    b5x /= M_bary5; b5y /= M_bary5; b5z /= M_bary5;
    b5vx /= M_bary5; b5vy /= M_bary5; b5vz /= M_bary5;
    struct reb_particle bary_ref = {0};
    bary_ref.m = M_bary5 + M_py;

    struct reb_particle sun_ref = {0};
    struct py_cart mass[6];
    int nmass = 5, nep_idx = 4, py_idx = 5, n_gnow = 5, has_py = (M_py > 0.0);
    if (!fast_j2) {
        sun_ref.m = Msun;
        for (int i = 0; i < 5; i++) mass[i] = giants[i];
        nmass = 5; nep_idx = 4; py_idx = 5; n_gnow = 5;
    } else {
        struct reb_particle p0 = {.m=giants[0].m,.x=giants[0].x,.y=giants[0].y,.z=giants[0].z,.vx=giants[0].vx,.vy=giants[0].vy,.vz=giants[0].vz};
        struct reb_particle pJ = {.m=giants[1].m,.x=giants[1].x,.y=giants[1].y,.z=giants[1].z,.vx=giants[1].vx,.vy=giants[1].vy,.vz=giants[1].vz};
        struct reb_particle pS = {.m=giants[2].m,.x=giants[2].x,.y=giants[2].y,.z=giants[2].z,.vx=giants[2].vx,.vy=giants[2].vy,.vz=giants[2].vz};
        struct reb_orbit oJ = reb_orbit_from_particle(1.0, pJ, p0);
        struct reb_orbit oS = reb_orbit_from_particle(1.0, pS, p0);
        Msun = giants[0].m + giants[1].m + giants[2].m;
        sun_ref.m = Msun;
        mass[0].m  = Msun;
        mass[0].x  = (giants[0].m * giants[0].x  + giants[1].m * giants[1].x  + giants[2].m * giants[2].x)  / Msun;
        mass[0].y  = (giants[0].m * giants[0].y  + giants[1].m * giants[1].y  + giants[2].m * giants[2].y)  / Msun;
        mass[0].z  = (giants[0].m * giants[0].z  + giants[1].m * giants[1].z  + giants[2].m * giants[2].z)  / Msun;
        mass[0].vx = (giants[0].m * giants[0].vx + giants[1].m * giants[1].vx + giants[2].m * giants[2].vx) / Msun;
        mass[0].vy = (giants[0].m * giants[0].vy + giants[1].m * giants[1].vy + giants[2].m * giants[2].vy) / Msun;
        mass[0].vz = (giants[0].m * giants[0].vz + giants[1].m * giants[1].vz + giants[2].m * giants[2].vz) / Msun;
        mass[1] = giants[3];   // Uranus
        mass[2] = giants[4];   // Neptune
        nmass = 3; nep_idx = 2; py_idx = 3; n_gnow = 3;
        g_q2 = 0.5 * (giants[1].m * oJ.a * oJ.a * (1.0 + 1.5 * oJ.e * oJ.e)
                    + giants[2].m * oS.a * oS.a * (1.0 + 1.5 * oS.e * oS.e));
        g_j2_nx = inv_nx; g_j2_ny = inv_ny; g_j2_nz = inv_nz;
    }
    if (has_py) {
        struct reb_particle b5_ref = {0}; b5_ref.m = M_bary5;
        struct reb_particle py_loc = reb_particle_from_orbit(1.0, b5_ref, M_py,
                                                             a_py, e_py, inc_py, Om_py, 0.0, 0.0);
        py_apply_rot(R_inv, &py_loc.x, &py_loc.y, &py_loc.z);
        py_apply_rot(R_inv, &py_loc.vx, &py_loc.vy, &py_loc.vz);
        mass[nmass].m  = M_py;
        mass[nmass].x  = b5x  + py_loc.x;
        mass[nmass].y  = b5y  + py_loc.y;
        mass[nmass].z  = b5z  + py_loc.z;
        mass[nmass].vx = b5vx + py_loc.vx;
        mass[nmass].vy = b5vy + py_loc.vy;
        mass[nmass].vz = b5vz + py_loc.vz;
        nmass++;
    }
    // Offset from 5-body barycenter to central body mass[0] at t=0 (invariant under COM shift).
    double c0_dx = b5x - mass[0].x, c0_dy = b5y - mass[0].y, c0_dz = b5z - mass[0].z;
    double c0_dvx = b5vx - mass[0].vx, c0_dvy = b5vy - mass[0].vy, c0_dvz = b5vz - mass[0].vz;
    int np = nmass - 1;

    // dt = 0.6 yr (full 4-giant) or 3.6 yr (fast_j2: J2(J+S) + live Uranus, Neptune, Planet Y).
    const double dt_yr = fast_j2 ? 3.6 : 0.6, dt = dt_yr * PY_YR;
    struct reb_simulation* P = py_build_cart(mass, nmass, NULL, 0, dt_yr, PY_WHFAST);
    if (fast_j2) {
        P->additional_forces = j2_force_cb;
        P->force_is_velocity_dependent = 0;
    }
    P->exact_finish_time = 0;
    P->dt = 0.5 * dt;
    reb_simulation_steps(P, 1);   // P now sits at midpoint t_{1/2} = 0.5 * dt
    P->dt = dt;

    double rcrit2[PY_ENS_MAXPERT] = {0};
    for (int j = 0; j < np; j++) {
        struct reb_orbit oj = reb_orbit_from_particle(1.0, P->particles[1 + j], P->particles[0]);
        double rh = oj.a * cbrt(P->particles[1 + j].m / (3.0 * Msun));
        double rc = 3.0 * rh;
        rcrit2[j] = rc * rc;
    }

    int nt = n_clones * N_PER_CLONE;   // already a multiple of 8
    double* buf = calloc((size_t)(6 * nt), sizeof(double));
    double *x = buf, *y = x + nt, *z = y + nt;
    double *vx = z + nt, *vy = vx + nt, *vz = vy + nt;
    double* csx_acc = calloc((size_t)nt, sizeof(double));
    double* csy_acc = calloc((size_t)nt, sizeof(double));
    double* csz_acc = calloc((size_t)nt, sizeof(double));
    uint8_t* alive = calloc((size_t)nt, sizeof(uint8_t));
    uint8_t* role  = calloc((size_t)nt, sizeof(uint8_t));   // 0=CC, 1=50-80, 2=Table1(80-200), 3=Table1(200-400)
    int* clone_id  = calloc((size_t)nt, sizeof(int));
    uint8_t* cflag = calloc((size_t)nt, sizeof(uint8_t));

    // Precompute exact invariable-plane inclinations of the 46 Siraj+2025 Table-1 TNOs.
    double t1_inc_inv[PY_N_SIRAJ_TABLE1];
    for (int j = 0; j < PY_N_SIRAJ_TABLE1; j++) {
        double ie = PY_SIRAJ_TABLE1[j].inc_ecl_deg * DEG;
        double Oe = PY_SIRAJ_TABLE1[j].Om_ecl_deg * DEG;
        double jx = sin(ie) * sin(Oe), jy = -sin(ie) * cos(Oe), jz = cos(ie);
        double c = jx * inv_nx + jy * inv_ny + jz * inv_nz;
        if (c > 1.0) c = 1.0; else if (c < -1.0) c = -1.0;
        t1_inc_inv[j] = acos(c);
    }

    for (int c = 0; c < n_clones; c++) {
        int base = c * N_PER_CLONE;
        // 1. Cold Classical cohort (42-47 AU, razor-thin primordial disk)
        for (int m = 0; m < N_CC_PER_CLONE; m++) {
            int k = base + m;
            double a = 42.0 + 5.0 * urand(&seed);
            double e = 0.01 + 0.05 * urand(&seed);
            double inc = (0.2 + 1.6 * urand(&seed)) * DEG;
            double Om = 2.0 * M_PI * urand(&seed);
            double om = 2.0 * M_PI * urand(&seed);
            double f  = 2.0 * M_PI * urand(&seed);
            struct reb_particle tp = reb_particle_from_orbit(1.0, bary_ref, 0.0, a, e, inc, Om, om, f);
            py_apply_rot(R_inv, &tp.x, &tp.y, &tp.z);
            py_apply_rot(R_inv, &tp.vx, &tp.vy, &tp.vz);
            x[k] = tp.x + c0_dx; y[k] = tp.y + c0_dy; z[k] = tp.z + c0_dz;
            vx[k] = tp.vx + c0_dvx; vy[k] = tp.vy + c0_dvy; vz[k] = tp.vz + c0_dvz;
            alive[k] = 1; role[k] = 0; clone_id[k] = c;
        }
        // 2. Realistic 50-80 AU non-resonant TNOs (q in [30.5, 48] AU, von Mises gamma = 20)
        for (int m = 0; m < N_Z1_PER_CLONE; m++) {
            int k = base + N_CC_PER_CLONE + m;
            double a = 50.0 + 30.0 * urand(&seed);
            double qmax = a * 0.92 < 48.0 ? a * 0.92 : 48.0;
            double q = 30.5 + (qmax - 30.5) * urand(&seed);
            double e = 1.0 - q / a;
            double inc = sample_vmf_inc(&seed, 20.0);
            double Om = 2.0 * M_PI * urand(&seed);
            double om = 2.0 * M_PI * urand(&seed);
            double f  = 2.0 * M_PI * urand(&seed);
            struct reb_particle tp = reb_particle_from_orbit(1.0, bary_ref, 0.0, a, e, inc, Om, om, f);
            py_apply_rot(R_inv, &tp.x, &tp.y, &tp.z);
            py_apply_rot(R_inv, &tp.vx, &tp.vy, &tp.vz);
            x[k] = tp.x + c0_dx; y[k] = tp.y + c0_dy; z[k] = tp.z + c0_dz;
            vx[k] = tp.vx + c0_dvx; vy[k] = tp.vy + c0_dvy; vz[k] = tp.vz + c0_dvz;
            alive[k] = 1; role[k] = 1; clone_id[k] = c;
        }
        // 3. Exact 46 Siraj+2025 Table-1 TNOs with randomized Omega, omega, M (Sec. 4 protocol)
        for (int j = 0; j < PY_N_SIRAJ_TABLE1; j++) {
            int k = base + N_CC_PER_CLONE + N_Z1_PER_CLONE + j;
            double a = PY_SIRAJ_TABLE1[j].a;
            double q = PY_SIRAJ_TABLE1[j].q;
            double e = 1.0 - q / a;
            double inc = t1_inc_inv[j];
            double Om = 2.0 * M_PI * urand(&seed);
            double om = 2.0 * M_PI * urand(&seed);
            double f  = 2.0 * M_PI * urand(&seed);
            struct reb_particle tp = reb_particle_from_orbit(1.0, bary_ref, 0.0, a, e, inc, Om, om, f);
            py_apply_rot(R_inv, &tp.x, &tp.y, &tp.z);
            py_apply_rot(R_inv, &tp.vx, &tp.vy, &tp.vz);
            x[k] = tp.x + c0_dx; y[k] = tp.y + c0_dy; z[k] = tp.z + c0_dz;
            vx[k] = tp.vx + c0_dvx; vy[k] = tp.vy + c0_dvy; vz[k] = tp.vz + c0_dvz;
            alive[k] = 1;
            role[k] = (a < 200.0) ? 2 : 3;
            clone_id[k] = c;
        }
    }

    struct py_ens ens = {.n = nt, .Msun = Msun, .dt = dt, .synchronized = 1,
                         .x = x, .y = y, .z = z, .vx = vx, .vy = vy, .vz = vz};

    // Milestone epochs (Myr) emitted cleanly during a single run up to T_myr.
    const double base_ms[] = {50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 3000.0, 4500.0};
    long ms_steps[16];
    double ms_myr[16];
    int n_ms = 0;
    for (int i = 0; i < 8; i++) {
        if (base_ms[i] < T_myr - 1e-6) {
            ms_myr[n_ms] = base_ms[i];
            ms_steps[n_ms] = (long)(base_ms[i] * 1.0e6 / dt_yr + 0.5);
            n_ms++;
        }
    }
    ms_myr[n_ms] = T_myr;
    ms_steps[n_ms] = (long)(T_myr * 1.0e6 / dt_yr + 0.5);
    n_ms++;

    long total_steps = ms_steps[n_ms - 1];
    long sample_steps = (long)(2400.0 / dt_yr + 0.5);   // every 2400 yr (4000 steps)
    if (sample_steps < 1) sample_steps = 1;

    FILE* f = fopen(out_path, "w");
    if (!f) { fprintf(stderr, "realq: cannot write %s\n", out_path); return 2; }
    fprintf(f, "# driver=planety_realq backend=%s M_earth=%g a_py=%g e_py=%g inc_py_deg=%g Omega_py_deg=%g "
               "T_Myr=%g n_clones=%d nt=%d dt_yr=%g inv_n=(%.8f,%.8f,%.8f)\n",
            BACKEND_NAME, M_earth, a_py, e_py, atof(argv[4]), atof(argv[5]),
            T_myr, n_clones, nt, dt_yr, inv_nx, inv_ny, inv_nz);
    fprintf(f, "# EPOCH t_Myr py_a py_e py_inc_inv_deg py_Om_inv_deg nep_inc_inv_deg giants_tilt_deg total_enc core_s\n");
    fprintf(f, "# BIN t_Myr bin n_ref n_pres psx psy psz csx csy csz "
               "snap_tilt_deg snap_dOm_py_deg corot_tilt_deg sigma_deg mle_tilt_deg mle_snr_sigma mock_2sig n_clones\n");
    fflush(f);

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    double pm[PY_ENS_MAXPERT], px[PY_ENS_MAXPERT], py[PY_ENS_MAXPERT], pz[PY_ENS_MAXPERT];
    long total_enc = 0;
    int next_ms = 0;

    // Buffers for snapshot evaluation
    double *cur_a = calloc((size_t)nt, sizeof(double));
    double *cur_q = calloc((size_t)nt, sizeof(double));
    double *urx = calloc((size_t)nt, sizeof(double)), *ury = calloc((size_t)nt, sizeof(double)), *urz = calloc((size_t)nt, sizeof(double));
    double *ujx = calloc((size_t)nt, sizeof(double)), *ujy = calloc((size_t)nt, sizeof(double)), *ujz = calloc((size_t)nt, sizeof(double));
    double *brx = calloc((size_t)nt, sizeof(double)), *bry = calloc((size_t)nt, sizeof(double)), *brz = calloc((size_t)nt, sizeof(double));
    double *bjx = calloc((size_t)nt, sizeof(double)), *bjy = calloc((size_t)nt, sizeof(double)), *bjz = calloc((size_t)nt, sizeof(double));

    for (long s = 0; s < total_steps; s++) {
        double smx = P->particles[0].x, smy = P->particles[0].y, smz = P->particles[0].z;
        for (int j = 0; j < np; j++) {
            pm[j] = P->particles[1 + j].m;
            px[j] = P->particles[1 + j].x - smx;
            py[j] = P->particles[1 + j].y - smy;
            pz[j] = P->particles[1 + j].z - smz;
        }

        int nc = STEP_EX(&ens, np, pm, px, py, pz, rcrit2, cflag);
        if (fast_j2) {
            for (int k = 0; k < nt; k++) {
                if (!alive[k] || (nc > 0 && cflag[k])) continue;
                double jax, jay, jaz;
                py_j2_accel(g_q2, inv_nx, inv_ny, inv_nz, x[k], y[k], z[k], &jax, &jay, &jaz);
                vx[k] += dt * jax; vy[k] += dt * jay; vz[k] += dt * jaz;
            }
        }
        if (nc > 0) {
            // Rewind perturbers by -0.5*dt via vectorized Kepler drift to step start t_s.
            double kx[8] = {0}, ky[8] = {0}, kz[8] = {0}, kvx[8] = {0}, kvy[8] = {0}, kvz[8] = {0}, M8[8];
            double s0vx = P->particles[0].vx, s0vy = P->particles[0].vy, s0vz = P->particles[0].vz;
            for (int i = 0; i < 8; i++) M8[i] = Msun;
            for (int j = 0; j < np; j++) {
                kx[j] = px[j]; ky[j] = py[j]; kz[j] = pz[j];
                kvx[j] = P->particles[1 + j].vx - s0vx;
                kvy[j] = P->particles[1 + j].vy - s0vy;
                kvz[j] = P->particles[1 + j].vz - s0vz;
                M8[j] = Msun + pm[j];
            }
            w512_kepler_only_c(kx, ky, kz, kvx, kvy, kvz, M8, -0.5 * dt);
            struct py_cart pt0[PY_ENS_MAXPERT];
            for (int j = 0; j < np; j++) {
                pt0[j].m = pm[j];
                pt0[j].x = kx[j]; pt0[j].y = ky[j]; pt0[j].z = kz[j];
                pt0[j].vx = kvx[j]; pt0[j].vy = kvy[j]; pt0[j].vz = kvz[j];
            }
            for (int k = 0; k < nt; k++) {
                if (!cflag[k]) continue;
                if (!alive[k]) { park_lane(Msun, k, x, y, z, vx, vy, vz); continue; }
                total_enc++;
                py_hybrid_ias15_step(Msun, dt, np, pt0,
                                     &x[k], &y[k], &z[k], &vx[k], &vy[k], &vz[k]);
                if (fast_j2) {
                    double jax, jay, jaz;
                    py_j2_accel(g_q2, inv_nx, inv_ny, inv_nz, x[k], y[k], z[k], &jax, &jay, &jaz);
                    vx[k] += dt * jax; vy[k] += dt * jay; vz[k] += dt * jaz;
                }
            }
        }

        int is_ms = (next_ms < n_ms && (s + 1) == ms_steps[next_ms]);
        int is_samp = (((s + 1) % sample_steps) == 0) || is_ms;

        if (is_samp) {
            SYNC_ENS(&ens);
            double py_hx, py_hy, cur_py_a, cur_py_e, cur_py_inc, cur_py_Om;
            get_py_nodal_dir(P, has_py, py_idx, R_inv, &py_hx, &py_hy,
                             &cur_py_a, &cur_py_e, &cur_py_inc, &cur_py_Om);

            double s0x_now = P->particles[0].x, s0y_now = P->particles[0].y, s0z_now = P->particles[0].z;
            double s0vx_now = P->particles[0].vx, s0vy_now = P->particles[0].vy, s0vz_now = P->particles[0].vz;
            for (int k = 0; k < nt; k++) {
                if (!alive[k]) continue;
                // Convert central-body-centric state to exact Solar System BARYCENTRIC state (COM is at 0).
                double bx_k = s0x_now + x[k], by_k = s0y_now + y[k], bz_k = s0z_now + z[k];
                double r2 = bx_k * bx_k + by_k * by_k + bz_k * bz_k;
                struct reb_particle tp = {0};
                tp.x = bx_k; tp.y = by_k; tp.z = bz_k;
                tp.vx = s0vx_now + vx[k]; tp.vy = s0vy_now + vy[k]; tp.vz = s0vz_now + vz[k];
                struct reb_orbit o = reb_orbit_from_particle(1.0, tp, bary_ref);
                double q = o.a * (1.0 - o.e);
                if (!(r2 < 1.0e6) || o.a <= 0.0 || o.a > 1200.0 || o.e >= 0.995 || q < 5.0) {
                    alive[k] = 0;
                    park_lane(Msun, k, x, y, z, vx, vy, vz);
                    continue;
                }
                double hm = sqrt(o.hvec.x * o.hvec.x + o.hvec.y * o.hvec.y + o.hvec.z * o.hvec.z);
                if (hm <= 0.0) continue;
                double hx = o.hvec.x / hm, hy = o.hvec.y / hm, hz = o.hvec.z / hm;
                py_apply_rot_t(R_inv, &hx, &hy, &hz);

                double cp, cq, cz;
                py_corot_project(hx, hy, hz, py_hx, py_hy, &cp, &cq, &cz);
                csx_acc[k] += cp;
                csy_acc[k] += cq;
                csz_acc[k] += cz;

                if (is_ms) {
                    cur_a[k] = o.a;
                    cur_q[k] = q;
                    double rm = sqrt(r2);
                    double rx_loc = bx_k / rm, ry_loc = by_k / rm, rz_loc = bz_k / rm;
                    py_apply_rot_t(R_inv, &rx_loc, &ry_loc, &rz_loc);
                    urx[k] = rx_loc; ury[k] = ry_loc; urz[k] = rz_loc;
                    ujx[k] = hx;     ujy[k] = hy;     ujz[k] = hz;
                }
            }

            if (is_ms) {
                clock_gettime(CLOCK_MONOTONIC, &ts1);
                double csec = (ts1.tv_sec - ts0.tv_sec) + (ts1.tv_nsec - ts0.tv_nsec) * 1e-9;
                double t_now = ms_myr[next_ms];

                // Measure giant-planet back-reaction: Neptune's inclination & giant-planet L tilt from initial inv_n.
                struct reb_orbit onep = reb_orbit_from_particle(1.0, P->particles[nep_idx], P->particles[0]);
                double nep_inc = py_plane_tilt_to(onep.hvec.x, onep.hvec.y, onep.hvec.z,
                                                  inv_nx, inv_ny, inv_nz) / DEG;
                struct py_cart gnow[5];
                for (int i = 0; i < n_gnow; i++) {
                    gnow[i].m  = P->particles[i].m;
                    gnow[i].x  = P->particles[i].x;  gnow[i].y  = P->particles[i].y;  gnow[i].z  = P->particles[i].z;
                    gnow[i].vx = P->particles[i].vx; gnow[i].vy = P->particles[i].vy; gnow[i].vz = P->particles[i].vz;
                }
                double gnx, gny, gnz;
                py_invariable_normal(gnow, n_gnow, &gnx, &gny, &gnz);
                double gtilt = py_plane_tilt_to(gnx, gny, gnz, inv_nx, inv_ny, inv_nz) / DEG;

                fprintf(f, "EPOCH %.1f %.3f %.4f %.3f %.2f %.4f %.4f %ld %.2f\n",
                        t_now, cur_py_a, cur_py_e, cur_py_inc, cur_py_Om, nep_inc, gtilt, total_enc, csec);

                const struct { const char* name; int cc_only; double alo, ahi; int ref_per_clone; } BINS[5] = {
                    {"CC_42_47", 1,  40.0,  49.0, N_CC_PER_CLONE},
                    {"Z50_80",   0,  50.0,  80.0, N_Z1_PER_CLONE},
                    {"Z80_200",  0,  80.0, 200.0, 33},
                    {"Z200_400", 0, 200.0, 400.0, 13},
                    {"Z80_400",  0,  80.0, 400.0, 46},
                };

                for (int b = 0; b < 5; b++) {
                    int nb = 0;
                    double psx = 0, psy = 0, psz = 0;
                    double csx = 0, csy = 0, csz = 0;
                    double isx = 0, isy = 0, isz = 0;

                    for (int k = 0; k < nt; k++) {
                        if (!alive[k]) continue;
                        if (BINS[b].cc_only) {
                            if (role[k] != 0) continue;
                            if (cur_a[k] < BINS[b].alo || cur_a[k] >= BINS[b].ahi) continue;
                        } else {
                            if (role[k] == 0) continue;
                            // Present-day astronomical selection: barycentric/heliocentric a in [alo, ahi) AND q > 30 AU!
                            if (cur_q[k] <= 30.0) continue;
                            if (cur_a[k] < BINS[b].alo || cur_a[k] >= BINS[b].ahi) continue;
                        }
                        brx[nb] = urx[k]; bry[nb] = ury[k]; brz[nb] = urz[k];
                        bjx[nb] = ujx[k]; bjy[nb] = ujy[k]; bjz[nb] = ujz[k];
                        nb++;

                        isx += ujx[k]; isy += ujy[k]; isz += ujz[k];
                        double cp, cq, cz;
                        py_corot_project(ujx[k], ujy[k], ujz[k], py_hx, py_hy, &cp, &cq, &cz);
                        psx += cp; psy += cq; psz += cz;

                        double cm = sqrt(csx_acc[k] * csx_acc[k] + csy_acc[k] * csy_acc[k] + csz_acc[k] * csz_acc[k]);
                        if (cm > 0.0) {
                            csx += csx_acc[k] / cm;
                            csy += csy_acc[k] / cm;
                            csz += csz_acc[k] / cm;
                        }
                    }

                    double snap_tilt = py_plane_tilt_to(psx, psy, psz, 0, 0, 1) / DEG;
                    double snap_dOm  = (psx != 0.0 || psy != 0.0) ? (atan2(psy, psx) / DEG) : 0.0;
                    double corot_tilt = py_plane_tilt_to(csx, csy, csz, 0, 0, 1) / DEG;
                    double sig_deg = py_dispersion_of_sum(isx, isy, isz, nb) / DEG;
                    struct py_mle_res mle = py_siraj_mle(nb, brx, bry, brz, bjx, bjy, bjz);

                    // Count how many individual N<=46 clones trigger >=2.0-sigma warp in Siraj+2025's MLE.
                    int mock_2sig = 0;
                    for (int c = 0; c < n_clones; c++) {
                        int nc_sub = 0;
                        double srx[64], sry[64], srz[64], sjx[64], sjy[64], sjz[64];
                        int base = c * N_PER_CLONE;
                        for (int m = 0; m < N_PER_CLONE && nc_sub < 64; m++) {
                            int k = base + m;
                            if (!alive[k]) continue;
                            if (BINS[b].cc_only) {
                                if (role[k] != 0 || cur_a[k] < BINS[b].alo || cur_a[k] >= BINS[b].ahi) continue;
                            } else {
                                if (role[k] == 0 || cur_q[k] <= 30.0 || cur_a[k] < BINS[b].alo || cur_a[k] >= BINS[b].ahi) continue;
                            }
                            srx[nc_sub] = urx[k]; sry[nc_sub] = ury[k]; srz[nc_sub] = urz[k];
                            sjx[nc_sub] = ujx[k]; sjy[nc_sub] = ujy[k]; sjz[nc_sub] = ujz[k];
                            nc_sub++;
                        }
                        if (nc_sub >= 3) {
                            struct py_mle_res cmle = py_siraj_mle(nc_sub, srx, sry, srz, sjx, sjy, sjz);
                            // Siraj+2025 Sec. 3: 2 free parameters (p0, q0) => 96% confidence (FAP=4%) is sqrt(2*dlogL) >= 2.52
                            if (cmle.snr_sigma >= 2.52) mock_2sig++;
                        }
                    }

                    fprintf(f, "BIN %.1f %-8s %d %d %.6e %.6e %.6e %.6e %.6e %.6e "
                               "%.3f %.1f %.3f %.3f %.3f %.3f %d %d\n",
                            t_now, BINS[b].name, BINS[b].ref_per_clone * n_clones, nb,
                            psx, psy, psz, csx, csy, csz,
                            snap_tilt, snap_dOm, corot_tilt, sig_deg,
                            mle.tilt_ref / DEG, mle.snr_sigma, mock_2sig, n_clones);
                }
                fflush(f);
                // Reset co-rotating time-average accumulators so each milestone measures converged [t_prev, t_now].
                memset(csx_acc, 0, (size_t)nt * sizeof(double));
                memset(csy_acc, 0, (size_t)nt * sizeof(double));
                memset(csz_acc, 0, (size_t)nt * sizeof(double));
                next_ms++;
            }
        }

        if (s + 1 < total_steps) reb_simulation_steps(P, 1);
    }

    fclose(f);
    free(buf); free(csx_acc); free(csy_acc); free(csz_acc);
    free(alive); free(role); free(clone_id); free(cflag);
    free(cur_a); free(cur_q);
    free(urx); free(ury); free(urz); free(ujx); free(ujy); free(ujz);
    free(brx); free(bry); free(brz); free(bjx); free(bjy); free(bjz);
    reb_simulation_free(P);
    return 0;
}
