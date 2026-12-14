#ifndef PLANETY_CHECK_H
#define PLANETY_CHECK_H

#include <stdio.h>
#include <stdlib.h>

static int py_check_failures = 0;
static int py_check_total = 0;

#define CHECK(cond, ...) do { \
    py_check_total++; \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        py_check_failures++; \
    } \
} while (0)

#define CHECK_DONE(suite_name) ( \
    printf("[%s] %d/%d checks passed\n", (suite_name), \
           py_check_total - py_check_failures, py_check_total), \
    (py_check_failures == 0 ? 0 : 1) \
)

#endif /* PLANETY_CHECK_H */
