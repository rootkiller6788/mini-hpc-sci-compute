#include <stdio.h>
#include <math.h>
#include "./ode_solver.h"

static double f_exp(double t, double y) { return -y; }
static double f_sin(double t, double y) { return cos(t); }
static double f_stiff(double t, double y) { return -100.0 * (y - sin(t)) + cos(t); }
static double dfdy_stiff(double t, double y) { (void)t; return -100.0; }

static double a_hooke(double t, double x) { (void)t; return -x; }

int main(void) {
    printf("=== ODE Solver Examples ===\n\n");

    printf("1. Euler method: y' = -y, y(0)=1\n");
    int n = 100;
    double tout[100], yout[100];
    ode_euler(f_exp, 0, 1.0, 0.1, n, tout, yout);
    printf("   y(10) = %f (exact: %f)\n\n", yout[n-1], exp(-10.0));

    printf("2. RK4 method: y' = cos(t), y(0)=0\n");
    ode_rk4(f_sin, 0, 0, 0.1, n, tout, yout);
    printf("   y(10) = %f (exact: %f)\n\n", yout[n-1], sin(10.0));

    printf("3. RK45 adaptive: stiff ODE\n");
    double t_rk45[50], y_rk45[50];
    ode_rk45(f_stiff, 0, 0.0, t_rk45, y_rk45, 50, 0.001, 1e-6);
    printf("   y(%.2f) = %f (exact: %f)\n\n", t_rk45[49], y_rk45[49], sin(t_rk45[49]));

    printf("4. Verlet/leapfrog: harmonic oscillator\n");
    double t_v[200], x_v[200], v_v[200];
    verlet_leapfrog(a_hooke, 0, 1.0, 0.0, 0.01, 200, t_v, x_v, v_v);
    printf("   t=%f x=%f v=%f\n", t_v[100], x_v[100], v_v[100]);
    printf("   Energy: 0.5*(x^2+v^2) = %f (const ~0.5)\n\n", 0.5*(x_v[100]*x_v[100] + v_v[100]*v_v[100]));

    printf("5. Implicit Euler: stiff decay\n");
    double t_ie[10], y_ie[10];
    implicit_euler(f_stiff, dfdy_stiff, 0, 0.0, 0.01, 10, t_ie, y_ie, 20, 1e-8);
    printf("   y(%f) = %f\n\n", t_ie[9], y_ie[9]);

    return 0;
}
