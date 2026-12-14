// test_twobody.c: a single test particle around the Sun keeps its Keplerian elements (a, e, inc)
// over many orbits. This validates the build/integrate/orbit-readback pipeline against REBOUND.
#include "planety.h"
#include "check.h"

int main(void) {
    struct py_orbit mass[1] = {{.m = 1.0}};                 // Sun only
    struct py_orbit tp[1] = {{.m = 0, .a = 1.0, .e = 0.1, .inc = 0.2, .Omega = 0.3,
                              .omega = 0.4, .f = 0.0}};

    for (int b = 0; b <= 1; b++) {                          // IAS15 oracle, then WHFast
        struct reb_simulation* r = py_build(mass, 1, tp, 1, 0.01, b == 0 ? PY_IAS15 : PY_WHFAST);
        struct reb_orbit o0 = py_orbit_of(r, 1);
        py_integrate(r, 100.0);                             // 100 orbital periods
        struct reb_orbit o1 = py_orbit_of(r, 1);
        const char* nm = b == 0 ? "ias15" : "whfast";
        CHECK(fabs(o1.a - o0.a) < 1e-6, "%s: a drift %.3e", nm, o1.a - o0.a);
        CHECK(fabs(o1.e - o0.e) < 1e-6, "%s: e drift %.3e", nm, o1.e - o0.e);
        CHECK(fabs(o1.inc - o0.inc) < 1e-6, "%s: inc drift %.3e", nm, o1.inc - o0.inc);
        reb_simulation_free(r);
    }
    return CHECK_DONE("twobody");
}
