// planety.h: Planet Y test-particle grid core. Sun + giant planets + a Planet Y perturber, with
// massless test particles standing in for the distant Kuiper belt. We measure the forced (mean)
// plane of the test particles as a function of semi-major axis and scan Planet Y's orbit.
// Units: AU, Msun, time unit yr/2pi (G=1), angles in radians. See DESIGN_zh.md.
#ifndef PLANETY_H
#define PLANETY_H
#include <math.h>
#include "rebound.h"

#define PY_YR (2.0 * M_PI)   // one year in code units

// A massive body or a test particle, given by its orbit about the central mass (array index 0).
// For index 0 (the central Sun) only m is used; it is placed at the origin.
struct py_orbit {
    double m;                              // mass (Msun); 0 for a test particle
    double a, e, inc, Omega, omega, f;     // orbital elements (AU, radians) about the central mass
};

// Integration backend. IAS15 is the adaptive high-accuracy oracle; WHFAST is the symplectic
// production reference (the SVE ensemble kernel is validated against these).
enum py_backend { PY_IAS15 = 0, PY_WHFAST };

// Build a simulation: nmass massive bodies (mass[0] = central Sun at the origin, mass[1..] orbit it),
// then ntest massless test particles. Sets G=1, N_active=nmass, the integrator and timestep, and
// moves to the centre of mass. Caller frees with reb_simulation_free.
struct reb_simulation* py_build(const struct py_orbit* mass, int nmass,
                                const struct py_orbit* test, int ntest,
                                double dt_years, enum py_backend backend);

// A massive body as a Cartesian state (the solar IC format: AU, Msun, yr/2pi, SSB-centred).
struct py_cart { double m, x, y, z, vx, vy, vz; };

// Read bodies from a solar-IC-format file ("name m x y z vx vy vz", '#' comments), filling up to
// `max` entries. Returns the count read. Exits with a message on malformed input.
int py_read_ic(const char* path, struct py_cart* b, int max);

// Build from Cartesian massive bodies (mass[0] = central) plus test-particle orbits about mass[0].
// Same setup as py_build (G=1, N_active=nmass, integrator, dt, move to COM).
struct reb_simulation* py_build_cart(const struct py_cart* mass, int nmass,
                                     const struct py_orbit* test, int ntest,
                                     double dt_years, enum py_backend backend);

// Integrate to absolute simulation time t_years.
void py_integrate(struct reb_simulation* r, double t_years);

// Orbital elements of particle idx about the central mass (index 0).
struct reb_orbit py_orbit_of(struct reb_simulation* r, int idx);

// Mean (forced) plane of the test particles whose semi-major axis is in [alo, ahi]: the plane whose
// normal is the normalised mean of the test particles' unit specific-angular-momentum vectors.
// Returns the inclination and ascending node (radians) of that plane in the simulation frame, and
// the number of test particles in the bin (0 if none, leaving inc=Omega=0).
struct py_plane { double inc, Omega; int n; };
struct py_plane py_mean_plane(struct reb_simulation* r, int nmass, double alo, double ahi);

// Reduce a sum of n unit normals (sx,sy,sz) to the plane (inc, Omega) it defines (radians).
// inc is the normal's tilt from the reference z-axis; Omega is that plane's ascending node.
struct py_plane py_plane_of_sum(double sx, double sy, double sz, int n);

// Sum the normalised per-particle accumulated vectors (ax,ay,az)[k] with a0[k] in [alo, ahi) into
// (*sx,*sy,*sz); returns the count.
int py_sum_from_accum(const double* ax, const double* ay, const double* az, const double* a0,
                      int nt, double alo, double ahi, double* sx, double* sy, double* sz);

// Forced plane of a semi-major-axis bin from time-averaged angular-momentum vectors.
struct py_plane py_forced_from_accum(const double* ax, const double* ay, const double* az,
                                     const double* a0, int nt, double alo, double ahi);

// Unit normal (nx,ny,nz) of the invariable plane of `mass[0..nmass-1]` in their centre-of-mass frame.
void py_invariable_normal(const struct py_cart* mass, int nmass, double* nx, double* ny, double* nz);

// 3x3 proper rotation matrix R (row-major) mapping (0,0,1) -> unit normal (nx,ny,nz).
void py_rot_from_normal(double nx, double ny, double nz, double R[9]);

// Apply row-major 3x3 rotation matrix R in place to vector (*x, *y, *z).
void py_apply_rot(const double R[9], double* x, double* y, double* z);

// Apply transpose R^T in place: maps inertial vector back to invariable-plane local frame (+z = inv_n).
void py_apply_rot_t(const double R[9], double* x, double* y, double* z);

// Mutual tilt angle (radians in [0, pi]) between a summed normal vector (sx,sy,sz) and a unit
// reference normal (nx,ny,nz). Returns 0.0 if |s| == 0.
double py_plane_tilt_to(double sx, double sy, double sz, double nx, double ny, double nz);

// Spherical chordal RMS inclination dispersion (radians) around the mean direction of n summed unit
// normals (isx,isy,isz): sigma = sqrt(max(0, 2 * (1 - |I| / n))). Chunk-additive via (isx,isy,isz,n).
double py_dispersion_of_sum(double isx, double isy, double isz, int n);

// Overflow-free 53-bit log(I_0(|x|)) for the modified Bessel function of the first kind of order 0.
double py_log_bessel_i0(double x);

// Result of Siraj, Chyba & Tremaine (2025, Eq. 17) bias-free von Mises maximum-likelihood plane fit
// evaluated in the local reference frame where n_ref = (0, 0, 1).
struct py_mle_res {
    double mx, my, mz;          // Fitted unit symmetry axis (mz >= 0)
    double tilt_ref;            // arccos(mz) in radians
    double Omega_ref;           // atan2(mx, -my) in radians
    double gamma;               // Best-fit von Mises concentration parameter
    double logL_max, logL_ref;  // Max log-likelihood and null log-likelihood at (0,0,1)
    double snr_sigma;           // Significance sqrt(max(0, 2*(logL_max - logL_ref))) in sigmas
    int n;
};

// Fit the bias-free von Mises mean plane (Siraj, Chyba & Tremaine 2025, Eq. 17) from unit position
// vectors (rx,ry,rz)[0..n-1] and unit angular-momentum vectors (jx,jy,jz)[0..n-1] expressed in the
// reference frame where n_ref = (0, 0, 1).
struct py_mle_res py_siraj_mle(int n,
                               const double* rx, const double* ry, const double* rz,
                               const double* jx, const double* jy, const double* jz);

// Project an invariable-frame unit orbit normal (hx,hy,hz) into Planet Y's instantaneous nodal frame
// defined by Planet Y's invariable-frame normal transverse components (py_hx, py_hy):
//   *c_par  > 0 => tilted in SAME direction (Omega_Y) as Planet Y; < 0 => 180-deg anti-aligned.
//   *c_perp     => quadrature (90-deg) component.
//   *c_z        => hz (component along invariable normal).
// Eliminates inertial precession cancellation when Planet Y's ascending node regresses over Gyr.
void py_corot_project(double hx, double hy, double hz, double py_hx, double py_hy,
                      double* c_par, double* c_perp, double* c_z);

// Quadrupole acceleration from an axisymmetric inner-planet ring of moment Q2 = 0.5 * sum(m_j * a_j^2)
// aligned with unit normal (nx,ny,nz), evaluated at heliocentric position (rx,ry,rz).
void py_j2_accel(double Q2, double nx, double ny, double nz,
                 double rx, double ry, double rz,
                 double* ax, double* ay, double* az);

// Exact 46 non-resonant distant TNOs (80-400 AU, q > 30 AU) from Table 1 of Siraj, Chyba & Tremaine
// (2025, arXiv:2508.14156): 33 in [80, 200) AU and 13 in [200, 400) AU, J2000 ecliptic (i, Omega).
#define PY_N_SIRAJ_TABLE1 46
struct py_table1_tno { double a, q, inc_ecl_deg, Om_ecl_deg; };
extern const struct py_table1_tno PY_SIRAJ_TABLE1[PY_N_SIRAJ_TABLE1];

#endif
