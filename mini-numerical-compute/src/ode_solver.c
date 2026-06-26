#include "ode_solver.h"
#include <math.h>
#include <stdlib.h>
#include <stdio.h>

double ode_euler_step(double (*f)(double t, double y), double t, double y, double h) {
    return y + h * f(t, y);
}

void ode_euler(double (*f)(double t, double y), double t0, double y0, double h,
               int n, double* tout, double* yout) {
    double t = t0, y = y0;
    for (int i = 0; i < n; i++) {
        tout[i] = t;  yout[i] = y;
        y = ode_euler_step(f, t, y, h);
        t += h;
    }
}

double ode_rk4_step(double (*f)(double t, double y), double t, double y, double h) {
    double k1 = f(t, y);
    double k2 = f(t + h/2.0, y + h/2.0 * k1);
    double k3 = f(t + h/2.0, y + h/2.0 * k2);
    double k4 = f(t + h,     y + h * k3);
    return y + h / 6.0 * (k1 + 2*k2 + 2*k3 + k4);
}

void ode_rk4(double (*f)(double t, double y), double t0, double y0, double h,
             int n, double* tout, double* yout) {
    double t = t0, y = y0;
    for (int i = 0; i < n; i++) {
        tout[i] = t;  yout[i] = y;
        y = ode_rk4_step(f, t, y, h);
        t += h;
    }
}

static const double rk45_a[] = {0, 1./5, 3./10, 4./5, 8./9, 1, 1};
static const double rk45_b[][6] = {
    {0},
    {1./5},
    {3./40,        9./40},
    {44./45,      -56./15,       32./9},
    {19372./6561, -25360./2187,  64448./6561,  -212./729},
    {9017./3168,  -355./33,      46732./5247,   49./176,   -5103./18656},
    {35./384,      0,            500./1113,    125./192,  -2187./6784,  11./84}
};
static const double rk45_c[] = {35./384, 0, 500./1113, 125./192, -2187./6784, 11./84, 0};
static const double rk45_cstar[] = {5179./57600, 0, 7571./16695, 393./640,
                                    -92097./339200, 187./2100, 1./40};

void ode_rk45(double (*f)(double t, double y), double t0, double y0,
              double* t_out, double* y_out, int n, double h0, double tol) {
    double t = t0, y = y0, h = h0;
    for (int step = 0; step < n; step++) {
        t_out[step] = t; y_out[step] = y;
        double k[7];
        for (int i = 0; i < 7; i++) {
            double ti = t + rk45_a[i] * h;
            double yi = y;
            for (int j = 0; j < i; j++) yi += h * rk45_b[i][j] * k[j];
            k[i] = f(ti, yi);
        }
        double y4 = y, y5 = y;
        for (int i = 0; i < 7; i++) y4 += h * rk45_c[i] * k[i];
        for (int i = 0; i < 7; i++) y5 += h * rk45_cstar[i] * k[i];
        double err = fabs(y4 - y5);
        if (err > tol) {
            h *= 0.5;
            continue;
        }
        y = y4;
        t += h;
        double s = pow(tol / (err + 1e-16), 0.2);
        if (s < 0.1) s = 0.1;
        if (s > 4.0) s = 4.0;
        h *= s;
    }
}

double verlet_step_acc(double (*a)(double t, double x), double t, double x, double v, double h) {
    return x + v * h + 0.5 * a(t, x) * h * h;
}

void verlet_leapfrog(double (*a)(double t, double x), double t0, double x0, double v0,
                     double h, int n, double* tout, double* xout, double* vout) {
    double t = t0, x = x0, v = v0;
    double a_cur = a(t, x);
    for (int i = 0; i < n; i++) {
        tout[i] = t;  xout[i] = x;  vout[i] = v;
        x += v * h + 0.5 * a_cur * h * h;
        double a_new = a(t + h, x);
        v += 0.5 * (a_cur + a_new) * h;
        t += h;
        a_cur = a_new;
    }
}

double implicit_euler_step(double (*f)(double t, double y),
                           double (*dfdy)(double t, double y),
                           double t, double y, double h, int max_iter, double tol) {
    double y_new = y;
    for (int iter = 0; iter < max_iter; iter++) {
        double g = y_new - y - h * f(t + h, y_new);
        double dg = 1.0 - h * dfdy(t + h, y_new);
        if (fabs(dg) < 1e-16) dg = 1e-16;
        double dy = -g / dg;
        y_new += dy;
        if (fabs(dy) < tol) break;
    }
    return y_new;
}

void implicit_euler(double (*f)(double t, double y),
                    double (*dfdy)(double t, double y),
                    double t0, double y0, double h, int n,
                    double* tout, double* yout, int max_iter, double tol) {
    double t = t0, y = y0;
    for (int i = 0; i < n; i++) {
        tout[i] = t;  yout[i] = y;
        y = implicit_euler_step(f, dfdy, t, y, h, max_iter, tol);
        t += h;
    }
}

void bdf2_step(double (*f)(double t, double y),
               double (*dfdy)(double t, double y),
               double t, double y0, double y1, double h,
               double* tnew, double* ynew, int max_iter, double tol) {
    double tn = t + 2*h;
    double y_pred = 2*y1 - y0;
    double yn = y_pred;
    for (int iter = 0; iter < max_iter; iter++) {
        double g = yn - (4.0/3.0)*y1 + (1.0/3.0)*y0 - (2.0*h/3.0)*f(tn, yn);
        double dg = 1.0 - (2.0*h/3.0) * dfdy(tn, yn);
        if (fabs(dg) < 1e-16) dg = 1e-16;
        double dy = -g / dg;
        yn += dy;
        if (fabs(dy) < tol) break;
    }
    *tnew = tn;  *ynew = yn;
}

void symplectic_euler(double (*dp)(double q), double (*dq)(double p),
                      double t0, double q0, double p0, double h, int n,
                      double* tout, double* qout, double* pout) {
    double t = t0, q = q0, p = p0;
    for (int i = 0; i < n; i++) {
        tout[i] = t;  qout[i] = q;  pout[i] = p;
        p += h * dp(q);
        q += h * dq(p);
        t += h;
    }
}

double symplectic_rk4_step(double (*dp)(double q), double (*dq)(double p),
                           double t, double q, double p, double h,
                           double* qnew, double* pnew) {
    double c1 = 0.0, c2 = 0.5, c3 = 0.5, c4 = 1.0;
    double b1 = 1.0/6.0, b2 = 1.0/3.0, b3 = 1.0/3.0, b4 = 1.0/6.0;
    (void)t;
    double kq1 = dq(p), kp1 = dp(q);
    double kq2 = dq(p + 0.5*h*kp1), kp2 = dp(q + 0.5*h*kq1);
    double kq3 = dq(p + 0.5*h*kp2), kp3 = dp(q + 0.5*h*kq2);
    double kq4 = dq(p + h*kp3), kp4 = dp(q + h*kq3);
    *qnew = q + h * (b1*kq1 + b2*kq2 + b3*kq3 + b4*kq4);
    *pnew = p + h * (b1*kp1 + b2*kp2 + b3*kp3 + b4*kp4);
    return t + h;
}
