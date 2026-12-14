// test_giants.c: Sun + 4 giant planets (from the solar IC) integrated with WHFast conserve the
// massive subsystem's energy and angular momentum, and distant test particles keep a bounded
// semi-major axis (secular dynamics: a ~ constant). Validates the real perturber setup.
#include "planety.h"
#include "check.h"

int main(void) {
    struct py_cart all[16];
    int n = py_read_ic("ic/ss_rebound523.txt", all, 16);
    CHECK(n == 9, "read %d bodies != 9", n);
    struct py_cart g[5] = {all[0], all[5], all[6], all[7], all[8]};   // Sun, Jupiter..Neptune

    struct py_orbit tp[4];
    for (int k = 0; k < 4; k++)
        tp[k] = (struct py_orbit){.a = 100.0 + 20.0 * k, .e = 0.1, .inc = 0.2,
                                  .Omega = 0.5 * k, .omega = 0.3 * k, .f = 0.7 * k};

    struct reb_simulation* r = py_build_cart(g, 5, tp, 4, 0.4, PY_WHFAST);
    double e0 = reb_simulation_energy(r);
    struct reb_vec3d L0 = reb_simulation_angular_momentum(r);
    double a0[4];
    for (int k = 0; k < 4; k++) a0[k] = py_orbit_of(r, 5 + k).a;

    py_integrate(r, 1.0e4);

    double e1 = reb_simulation_energy(r);
    struct reb_vec3d L1 = reb_simulation_angular_momentum(r);
    // WHFast relative energy error is bounded ~dt^2 (here ~2e-7 at dt=0.4 yr); a broken setup drifts O(1).
    CHECK(fabs((e1 - e0) / e0) < 1e-6, "giants energy drift %.3e", (e1 - e0) / e0);
    double l0 = sqrt(L0.x * L0.x + L0.y * L0.y + L0.z * L0.z);
    double dl = sqrt((L1.x - L0.x) * (L1.x - L0.x) + (L1.y - L0.y) * (L1.y - L0.y) +
                     (L1.z - L0.z) * (L1.z - L0.z));
    CHECK(dl / l0 < 1e-9, "giants angular-momentum drift %.3e", dl / l0);
    for (int k = 0; k < 4; k++) {
        double a1 = py_orbit_of(r, 5 + k).a;
        CHECK(fabs(a1 - a0[k]) / a0[k] < 0.02, "tp%d a drift %.3e", k, (a1 - a0[k]) / a0[k]);
    }
    reb_simulation_free(r);
    return CHECK_DONE("giants");
}
