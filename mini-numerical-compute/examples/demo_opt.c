#include <stdio.h>
#include <math.h>
#include "./opt_root.h"

static double f_quad(double x) { return x*x - 4; }
static double df_quad(double x) { return 2*x; }

static double f_rosenbrock(const double* x) {
    double a = 1.0, b = 100.0;
    return (a - x[0])*(a - x[0]) + b*(x[1] - x[0]*x[0])*(x[1] - x[0]*x[0]);
}
static void grad_rosenbrock(const double* x, double* g) {
    double b = 100.0;
    g[0] = -2*(1-x[0]) - 4*b*x[0]*(x[1] - x[0]*x[0]);
    g[1] = 2*b*(x[1] - x[0]*x[0]);
}

static double f_sphere(const double* x) {
    return x[0]*x[0] + x[1]*x[1];
}
static void grad_sphere(const double* x, double* g) {
    g[0] = 2*x[0];
    g[1] = 2*x[1];
}

static void ineq_circle(const double* x, double* g) {
    g[0] = x[0]*x[0] + x[1]*x[1] - 1.0;
}

int main(void) {
    printf("=== Optimization & Root Finding Demo ===\n\n");

    printf("--- Root Finding ---\n\n");

    printf("1. Bisection: f(x)=x^2-4 root in [0, 3]\n");
    double root = bisection(f_quad, 0, 3, 1e-10, 100);
    printf("   root = %f (exact: 2.0)\n\n", root);

    printf("2. Newton-Raphson: f(x)=x^2-4, x0=3\n");
    root = newton_raphson(f_quad, df_quad, 3.0, 1e-10, 100);
    printf("   root = %f (exact: 2.0)\n\n", root);

    printf("3. Secant: f(x)=x^2-4, x0=0, x1=3\n");
    root = secant(f_quad, 0.0, 3.0, 1e-10, 100);
    printf("   root = %f (exact: 2.0)\n\n", root);

    printf("--- Optimization ---\n\n");

    printf("4. Gradient Descent: sphere f(x,y)=x^2+y^2\n");
    double x[] = {5.0, 5.0};
    gradient_descent(f_sphere, grad_sphere, 2, x, 0.1, 1000, 1e-8);
    printf("   minimum at (%f, %f), f=%e\n\n", x[0], x[1], f_sphere(x));

    printf("5. Conjugate Gradient: sphere 2D\n");
    x[0] = 5.0; x[1] = 5.0;
    conjugate_gradient(f_sphere, grad_sphere, 2, x, 100, 1e-8);
    printf("   minimum at (%f, %f), f=%e\n\n", x[0], x[1], f_sphere(x));

    printf("6. BFGS: Rosenbrock function\n");
    x[0] = -1.0; x[1] = 2.0;
    bfgs(f_rosenbrock, grad_rosenbrock, 2, x, 200, 1e-8);
    printf("   minimum at (%f, %f), f=%e\n\n", x[0], x[1], f_rosenbrock(x));

    printf("7. Nelder-Mead: Rosenbrock (derivative-free)\n");
    x[0] = -1.0; x[1] = 2.0;
    nelder_mead(f_rosenbrock, 2, x, 0.5, 1e-8, 200);
    printf("   minimum at (%f, %f), f=%e\n\n", x[0], x[1], f_rosenbrock(x));

    printf("--- Linear Programming ---\n\n");

    printf("8. Simplex: max x1+x2 s.t. x1<=2, x2<=3\n");
    LPProblem lp;
    lp.m = 2; lp.n = 2;
    double A[] = {1, 0, 0, 1};
    double B[] = {2, 3};
    double C[] = {-1, -1};
    double X[2] = {0,0};
    lp.a = A; lp.b = B; lp.c = C; lp.x = X;
    simplex_method(&lp, 100);
    printf("   x1=%f, x2=%f\n\n", lp.x[0], lp.x[1]);

    printf("--- Constrained Optimization ---\n\n");

    printf("9. Penalty method: min x^2+y^2 s.t. x^2+y^2>=1\n");
    x[0] = 0.5; x[1] = 0.0;
    double pval = penalty_method(f_sphere, ineq_circle, 2, 1, x, 1.0, 2.0, 1e-8, 5);
    printf("   f=%f at (%f, %f)\n\n", pval, x[0], x[1]);

    printf("10. Barrier method (interior): same problem\n");
    x[0] = -2.0; x[1] = -2.0;
    pval = barrier_method(f_sphere, ineq_circle, 2, 1, x, 1.0, 1e-8, 5);
    printf("   f=%f at (%f, %f)\n", pval, x[0], x[1]);

    return 0;
}
