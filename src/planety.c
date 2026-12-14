// planety.c: reference backend built on REBOUND + geometric & maximum-likelihood plane reductions.
#include "planety.h"
#include <stdio.h>
#include <stdlib.h>

int py_read_ic(const char* path, struct py_cart* b, int max) {
    FILE* f = fopen(path, "r");
    if (!f) { fprintf(stderr, "py_read_ic: cannot open %s\n", path); exit(2); }
    char line[512];
    int n = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        if (n >= max) { fprintf(stderr, "py_read_ic: more than %d bodies in %s\n", max, path); exit(2); }
        char name[64];
        struct py_cart* c = &b[n];
        if (sscanf(line, "%63s %lf %lf %lf %lf %lf %lf %lf",
                   name, &c->m, &c->x, &c->y, &c->z, &c->vx, &c->vy, &c->vz) != 8) {
            fprintf(stderr, "py_read_ic: malformed line in %s: %s", path, line); exit(2);
        }
        n++;
    }
    fclose(f);
    return n;
}

struct reb_simulation* py_build_cart(const struct py_cart* mass, int nmass,
                                     const struct py_orbit* test, int ntest,
                                     double dt_years, enum py_backend backend) {
    struct reb_simulation* r = reb_simulation_create();
    r->G = 1.0;
    for (int i = 0; i < nmass; i++) {
        struct reb_particle p = {0};
        p.m = mass[i].m;
        p.x = mass[i].x; p.y = mass[i].y; p.z = mass[i].z;
        p.vx = mass[i].vx; p.vy = mass[i].vy; p.vz = mass[i].vz;
        reb_simulation_add(r, p);
    }
    r->N_active = nmass;
    for (int i = 0; i < ntest; i++) {
        struct reb_particle p = reb_particle_from_orbit(r->G, r->particles[0], 0.0,
            test[i].a, test[i].e, test[i].inc, test[i].Omega, test[i].omega, test[i].f);
        reb_simulation_add(r, p);
    }
    reb_simulation_set_integrator(r, backend == PY_WHFAST ? "whfast" : "ias15");
    r->dt = dt_years * PY_YR;
    reb_simulation_move_to_com(r);
    return r;
}

struct reb_simulation* py_build(const struct py_orbit* mass, int nmass,
                                const struct py_orbit* test, int ntest,
                                double dt_years, enum py_backend backend) {
    struct reb_simulation* r = reb_simulation_create();
    r->G = 1.0;

    struct reb_particle sun = {0};
    sun.m = mass[0].m;
    reb_simulation_add(r, sun);
    for (int i = 1; i < nmass; i++) {
        struct reb_particle p = reb_particle_from_orbit(r->G, r->particles[0], mass[i].m,
            mass[i].a, mass[i].e, mass[i].inc, mass[i].Omega, mass[i].omega, mass[i].f);
        reb_simulation_add(r, p);
    }
    r->N_active = nmass;
    for (int i = 0; i < ntest; i++) {
        struct reb_particle p = reb_particle_from_orbit(r->G, r->particles[0], 0.0,
            test[i].a, test[i].e, test[i].inc, test[i].Omega, test[i].omega, test[i].f);
        reb_simulation_add(r, p);
    }

    reb_simulation_set_integrator(r, backend == PY_WHFAST ? "whfast" : "ias15");
    r->dt = dt_years * PY_YR;
    reb_simulation_move_to_com(r);
    return r;
}

void py_integrate(struct reb_simulation* r, double t_years) {
    reb_simulation_integrate(r, t_years * PY_YR);
}

struct reb_orbit py_orbit_of(struct reb_simulation* r, int idx) {
    return reb_orbit_from_particle(r->G, r->particles[idx], r->particles[0]);
}

struct py_plane py_plane_of_sum(double sx, double sy, double sz, int n) {
    struct py_plane pl = {0, 0, n};
    double m = sqrt(sx * sx + sy * sy + sz * sz);
    if (m > 0) {
        double nx = sx / m, ny = sy / m, nz = sz / m;
        if (nz > 1) nz = 1; else if (nz < -1) nz = -1;
        pl.inc = acos(nz);
        pl.Omega = atan2(nx, -ny);
    }
    return pl;
}

struct py_plane py_mean_plane(struct reb_simulation* r, int nmass, double alo, double ahi) {
    double sx = 0, sy = 0, sz = 0;
    int n = 0;
    for (int i = nmass; i < (int)r->N; i++) {
        struct reb_orbit o = reb_orbit_from_particle(r->G, r->particles[i], r->particles[0]);
        if (o.a < alo || o.a > ahi) continue;
        double hx = o.hvec.x, hy = o.hvec.y, hz = o.hvec.z;
        double hm = sqrt(hx * hx + hy * hy + hz * hz);
        if (hm <= 0) continue;
        sx += hx / hm; sy += hy / hm; sz += hz / hm; n++;
    }
    return py_plane_of_sum(sx, sy, sz, n);
}

int py_sum_from_accum(const double* ax, const double* ay, const double* az, const double* a0,
                      int nt, double alo, double ahi, double* sx, double* sy, double* sz) {
    double x = 0, y = 0, z = 0;
    int n = 0;
    for (int k = 0; k < nt; k++) {
        if (a0[k] < alo || a0[k] >= ahi) continue;
        double m = sqrt(ax[k] * ax[k] + ay[k] * ay[k] + az[k] * az[k]);
        if (m <= 0) continue;
        x += ax[k] / m; y += ay[k] / m; z += az[k] / m; n++;
    }
    *sx = x; *sy = y; *sz = z;
    return n;
}

struct py_plane py_forced_from_accum(const double* ax, const double* ay, const double* az,
                                     const double* a0, int nt, double alo, double ahi) {
    double sx, sy, sz;
    int n = py_sum_from_accum(ax, ay, az, a0, nt, alo, ahi, &sx, &sy, &sz);
    return py_plane_of_sum(sx, sy, sz, n);
}

void py_invariable_normal(const struct py_cart* mass, int nmass, double* nx, double* ny, double* nz) {
    double mtot = 0, cx = 0, cy = 0, cz = 0, cvx = 0, cvy = 0, cvz = 0;
    for (int i = 0; i < nmass; i++) {
        mtot += mass[i].m;
        cx  += mass[i].m * mass[i].x;  cy  += mass[i].m * mass[i].y;  cz  += mass[i].m * mass[i].z;
        cvx += mass[i].m * mass[i].vx; cvy += mass[i].m * mass[i].vy; cvz += mass[i].m * mass[i].vz;
    }
    if (mtot > 0) {
        cx /= mtot; cy /= mtot; cz /= mtot;
        cvx /= mtot; cvy /= mtot; cvz /= mtot;
    }
    double lx = 0, ly = 0, lz = 0;
    for (int i = 0; i < nmass; i++) {
        double rx = mass[i].x - cx, ry = mass[i].y - cy, rz = mass[i].z - cz;
        double vx = mass[i].vx - cvx, vy = mass[i].vy - cvy, vz = mass[i].vz - cvz;
        lx += mass[i].m * (ry * vz - rz * vy);
        ly += mass[i].m * (rz * vx - rx * vz);
        lz += mass[i].m * (rx * vy - ry * vx);
    }
    double lm = sqrt(lx * lx + ly * ly + lz * lz);
    if (lm > 0) { *nx = lx / lm; *ny = ly / lm; *nz = lz / lm; }
    else { *nx = 0; *ny = 0; *nz = 1; }
}

void py_rot_from_normal(double nx, double ny, double nz, double R[9]) {
    double m = sqrt(nx * nx + ny * ny + nz * nz);
    if (m <= 0) {
        R[0] = 1; R[1] = 0; R[2] = 0;
        R[3] = 0; R[4] = 1; R[5] = 0;
        R[6] = 0; R[7] = 0; R[8] = 1;
        return;
    }
    nx /= m; ny /= m; nz /= m;
    if (nz > -0.999999) {
        double c = 1.0 / (1.0 + nz);
        R[0] = 1.0 - nx * nx * c; R[1] = -nx * ny * c;      R[2] = nx;
        R[3] = -nx * ny * c;      R[4] = 1.0 - ny * ny * c; R[5] = ny;
        R[6] = -nx;               R[7] = -ny;               R[8] = nz;
    } else {
        R[0] = 1; R[1] = 0;  R[2] = 0;
        R[3] = 0; R[4] = -1; R[5] = 0;
        R[6] = 0; R[7] = 0;  R[8] = -1;
    }
}

void py_apply_rot(const double R[9], double* x, double* y, double* z) {
    double u = *x, v = *y, w = *z;
    *x = R[0] * u + R[1] * v + R[2] * w;
    *y = R[3] * u + R[4] * v + R[5] * w;
    *z = R[6] * u + R[7] * v + R[8] * w;
}

void py_apply_rot_t(const double R[9], double* x, double* y, double* z) {
    double u = *x, v = *y, w = *z;
    *x = R[0] * u + R[3] * v + R[6] * w;
    *y = R[1] * u + R[4] * v + R[7] * w;
    *z = R[2] * u + R[5] * v + R[8] * w;
}

double py_plane_tilt_to(double sx, double sy, double sz, double nx, double ny, double nz) {
    double sm = sqrt(sx * sx + sy * sy + sz * sz);
    double nm = sqrt(nx * nx + ny * ny + nz * nz);
    if (sm <= 0 || nm <= 0) return 0.0;
    double c = (sx * nx + sy * ny + sz * nz) / (sm * nm);
    if (c > 1.0) c = 1.0;
    else if (c < -1.0) c = -1.0;
    return acos(c);
}

double py_dispersion_of_sum(double isx, double isy, double isz, int n) {
    if (n <= 1) return 0.0;
    double im = sqrt(isx * isx + isy * isy + isz * isz);
    double rbar = im / (double)n;
    if (rbar >= 1.0) return 0.0;
    if (rbar < -1.0) rbar = -1.0;
    return sqrt(2.0 * (1.0 - rbar));
}

double py_log_bessel_i0(double x) {
    double u = fabs(x);
    if (u <= 18.0) {
        double q = 0.25 * u * u;
        double sum = 1.0, term = 1.0;
        for (int k = 1; k <= 60; k++) {
            term *= q / ((double)k * (double)k);
            sum += term;
            if (term < 1e-16 * sum) break;
        }
        return log(sum);
    } else {
        // Hankel asymptotic expansion: I_0(u) ~ exp(u) / sqrt(2*pi*u) * sum_{k>=0} ((2k-1)!!)^2 / (k! (8u)^k)
        double inv8u = 0.125 / u;
        double sum = 1.0, term = 1.0;
        for (int k = 1; k <= 14; k++) {
            double odd = (double)(2 * k - 1);
            term *= (odd * odd * inv8u) / (double)k;
            sum += term;
            if (term < 1e-16 * sum) break;
        }
        return u - 0.5 * log(2.0 * M_PI * u) + log(sum);
    }
}

static double mle_eval_gamma(double sj, const double* st, int n, double gamma) {
    double ll = gamma * sj;
    for (int i = 0; i < n; i++) ll -= py_log_bessel_i0(gamma * st[i]);
    return ll;
}

static double mle_opt_for_m(double mx, double my, double mz,
                            int n, const double* rx, const double* ry, const double* rz,
                            double jsx, double jsy, double jsz,
                            double* st_buf, double* best_gamma) {
    double sj = mx * jsx + my * jsy + mz * jsz;
    for (int i = 0; i < n; i++) {
        double c = mx * rx[i] + my * ry[i] + mz * rz[i];
        double s2 = 1.0 - c * c;
        st_buf[i] = s2 > 0.0 ? sqrt(s2) : 0.0;
    }
    // Strictly concave 1D maximization over log(gamma) in [log(0.01), log(400.0)] via golden section.
    const double phi = 0.6180339887498949;
    double a = log(0.01), b = log(400.0);
    double x1 = b - phi * (b - a), x2 = a + phi * (b - a);
    double f1 = mle_eval_gamma(sj, st_buf, n, exp(x1));
    double f2 = mle_eval_gamma(sj, st_buf, n, exp(x2));
    for (int it = 0; it < 34; it++) {
        if (f1 < f2) {
            a = x1; x1 = x2; f1 = f2;
            x2 = a + phi * (b - a);
            f2 = mle_eval_gamma(sj, st_buf, n, exp(x2));
        } else {
            b = x2; x2 = x1; f2 = f1;
            x1 = b - phi * (b - a);
            f1 = mle_eval_gamma(sj, st_buf, n, exp(x1));
        }
    }
    double g = exp(0.5 * (a + b));
    double fg = mle_eval_gamma(sj, st_buf, n, g);
    double f0 = 0.0;   // gamma = 0 gives logL = 0
    if (f0 >= fg) { *best_gamma = 0.0; return 0.0; }
    *best_gamma = g;
    return fg;
}

struct py_mle_res py_siraj_mle(int n,
                               const double* rx, const double* ry, const double* rz,
                               const double* jx, const double* jy, const double* jz) {
    struct py_mle_res res = {0, 0, 1, 0, 0, 0, 0, 0, 0, n};
    if (n <= 0) return res;
    double* st = (double*)malloc((size_t)n * sizeof(double));
    if (!st) return res;

    double jsx = 0, jsy = 0, jsz = 0;
    for (int i = 0; i < n; i++) { jsx += jx[i]; jsy += jy[i]; jsz += jz[i]; }

    double g_ref = 0.0;
    double ll_ref = mle_opt_for_m(0.0, 0.0, 1.0, n, rx, ry, rz, jsx, jsy, jsz, st, &g_ref);
    res.logL_ref = ll_ref;

    double bmx = 0.0, bmy = 0.0, bmz = 1.0, bg = g_ref, bll = ll_ref;

    // Seed 1: normalized orbit-normal sum (with mz >= 0).
    double jm = sqrt(jsx * jsx + jsy * jsy + jsz * jsz);
    if (jm > 0.0) {
        double sx = jsx / jm, sy = jsy / jm, sz = jsz / jm;
        if (sz < 0.0) { sx = -sx; sy = -sy; sz = -sz; }
        double g = 0.0;
        double ll = mle_opt_for_m(sx, sy, sz, n, rx, ry, rz, jsx, jsy, jsz, st, &g);
        if (ll > bll) { bll = ll; bmx = sx; bmy = sy; bmz = sz; bg = g; }
    }

    // Seed 2: multi-ring hemisphere grid (catches strongly sky-biased peaks away from raw J_sum).
    const double degs[3] = {8.0, 20.0, 38.0};
    for (int ir = 0; ir < 3; ir++) {
        double inc = degs[ir] * (M_PI / 180.0);
        double si = sin(inc), ci = cos(inc);
        for (int ia = 0; ia < 12; ia++) {
            double om = (2.0 * M_PI * ia) / 12.0;
            double mx = si * sin(om), my = -si * cos(om), mz = ci;
            double g = 0.0;
            double ll = mle_opt_for_m(mx, my, mz, n, rx, ry, rz, jsx, jsy, jsz, st, &g);
            if (ll > bll) { bll = ll; bmx = mx; bmy = my; bmz = mz; bg = g; }
        }
    }

    // Multi-scale tangent-plane pattern search on S^2 around best seed down to 0.005 deg.
    double step = 4.0 * (M_PI / 180.0);
    while (step >= 5e-5) {
        int improved = 1;
        while (improved) {
            improved = 0;
            // Construct orthonormal tangent basis u1, u2 perpendicular to (bmx, bmy, bmz).
            double ux, uy, uz;
            if (fabs(bmx) < 0.8) { ux = 1.0; uy = 0.0; uz = 0.0; }
            else                 { ux = 0.0; uy = 1.0; uz = 0.0; }
            double dot = ux * bmx + uy * bmy + uz * bmz;
            ux -= dot * bmx; uy -= dot * bmy; uz -= dot * bmz;
            double um = sqrt(ux * ux + uy * uy + uz * uz);
            ux /= um; uy /= um; uz /= um;
            double vx = bmy * uz - bmz * uy;
            double vy = bmz * ux - bmx * uz;
            double vz = bmx * uy - bmy * ux;

            const double dirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            double cs = cos(step), ss = sin(step);
            for (int d = 0; d < 4; d++) {
                double tx = dirs[d][0] * ux + dirs[d][1] * vx;
                double ty = dirs[d][0] * uy + dirs[d][1] * vy;
                double tz = dirs[d][0] * uz + dirs[d][1] * vz;
                double mx = cs * bmx + ss * tx;
                double my = cs * bmy + ss * ty;
                double mz = cs * bmz + ss * tz;
                if (mz < 0.0) { mx = -mx; my = -my; mz = -mz; }
                double mm = sqrt(mx * mx + my * my + mz * mz);
                mx /= mm; my /= mm; mz /= mm;
                double g = 0.0;
                double ll = mle_opt_for_m(mx, my, mz, n, rx, ry, rz, jsx, jsy, jsz, st, &g);
                if (ll > bll + 1e-11) {
                    bll = ll; bmx = mx; bmy = my; bmz = mz; bg = g;
                    improved = 1;
                    break;
                }
            }
        }
        step *= 0.35;
    }

    free(st);
    if (bmz > 1.0) bmz = 1.0;
    if (bmz < 0.0) bmz = 0.0;
    res.mx = bmx; res.my = bmy; res.mz = bmz;
    res.tilt_ref = acos(bmz);
    res.Omega_ref = atan2(bmx, -bmy);
    res.gamma = bg;
    res.logL_max = bll;
    double dll = bll - ll_ref;
    res.snr_sigma = dll > 0.0 ? sqrt(2.0 * dll) : 0.0;
    return res;
}

void py_corot_project(double hx, double hy, double hz, double py_hx, double py_hy,
                      double* c_par, double* c_perp, double* c_z) {
    double pm = sqrt(py_hx * py_hx + py_hy * py_hy);
    if (pm > 1e-12) {
        double ux = py_hx / pm, uy = py_hy / pm;
        *c_par  =  hx * ux + hy * uy;
        *c_perp = -hx * uy + hy * ux;
    } else {
        *c_par  = hx;
        *c_perp = hy;
    }
    *c_z = hz;
}

void py_j2_accel(double Q2, double nx, double ny, double nz,
                 double rx, double ry, double rz,
                 double* ax, double* ay, double* az) {
    double r2 = rx * rx + ry * ry + rz * rz;
    if (r2 <= 1e-12) { *ax = *ay = *az = 0.0; return; }
    double inv_r2 = 1.0 / r2;
    double inv_r  = sqrt(inv_r2);
    double inv_r5 = inv_r2 * inv_r2 * inv_r;
    double rn = rx * nx + ry * ny + rz * nz;
    double c = 1.5 * Q2 * inv_r5;
    double f = 5.0 * rn * rn * inv_r2 - 1.0;
    *ax = c * (f * rx - 2.0 * rn * nx);
    *ay = c * (f * ry - 2.0 * rn * ny);
    *az = c * (f * rz - 2.0 * rn * nz);
}

// Verbatim Table 1 of Siraj, Chyba & Tremaine (2025, arXiv:2508.14156): 46 non-resonant TNOs (q > 30 AU).
const struct py_table1_tno PY_SIRAJ_TABLE1[PY_N_SIRAJ_TABLE1] = {
    { 83.0, 31.6, 14.0,  78.3}, { 86.7, 33.9, 18.4, 213.9}, { 87.4, 39.9, 48.8, 153.1},
    { 88.5, 37.3, 20.9, 109.8}, { 88.8, 38.7, 19.7, 303.4}, { 88.8, 37.9, 25.2,  33.6},
    { 89.5, 34.3, 12.8, 176.8}, { 90.1, 33.2, 17.2, 192.5}, { 91.7, 32.5, 14.1, 125.5},
    { 95.5, 35.9,  4.6, 135.1}, { 97.3, 37.9, 24.8, 107.4}, { 97.9, 33.5, 10.4, 218.2},
    { 98.1, 40.0, 21.3, 212.6}, { 98.4, 39.2, 23.4, 327.1}, {100.6, 34.2, 13.9, 141.0},
    {100.9, 36.0,  4.8,  60.6}, {101.3, 31.7, 18.1, 358.1}, {101.5, 31.0, 25.5, 341.6},
    {104.3, 39.1, 25.4, 239.6}, {107.1, 32.9, 16.7, 157.4}, {108.6, 37.3, 30.5,  69.6},
    {112.1, 30.1, 19.0, 181.2}, {116.8, 35.3, 14.9,  94.5}, {120.8, 40.0, 31.7, 175.7},
    {121.4, 37.7, 15.5,  96.0}, {122.0, 33.6, 18.7, 161.1}, {126.4, 33.5, 19.8, 192.4},
    {138.7, 38.1, 40.8,  60.8}, {143.3, 35.1,  8.6, 185.2}, {159.5, 38.1, 15.5, 197.9},
    {164.8, 33.2, 23.4,  33.6}, {192.0, 35.2, 12.0,  24.4}, {199.4, 34.5, 12.8, 206.2},
    {210.7, 36.0, 14.9, 201.6}, {215.5, 34.3, 30.8, 179.4}, {225.1, 31.3,  6.0, 341.5},
    {233.0, 35.1, 13.2, 119.0}, {252.0, 65.9, 11.0,  72.1}, {262.3, 80.5, 24.1,  90.8},
    {309.4, 34.0, 12.9, 273.1}, {311.2, 38.4,  8.8,  46.1}, {314.3, 38.1,  6.5,  94.7},
    {335.3, 35.0, 23.5, 192.3}, {358.1, 32.2, 15.8, 294.4}, {358.9, 36.1, 29.5,  67.6},
    {372.5, 35.5, 42.9, 149.2}
};
