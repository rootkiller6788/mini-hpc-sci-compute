#include <stdio.h>
#include "ode_solver.h"

static double f_exp(double t, double y) { (void)t; return -y; }

int main(void) {
    printf("start\n"); fflush(stdout);
    double t[10], y[10];
    printf("calling ode_euler\n"); fflush(stdout);
    ode_euler(f_exp, 0.0, 1.0, 0.01, 10, t, y);
    printf("ode_euler done, y[9]=%f\n", y[9]);
    return 0;
}
