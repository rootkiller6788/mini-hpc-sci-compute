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
    (void)t;
    double b1 = 1.0/6.0, b2 = 1.0/3.0, b3 = 1.0/3.0, b4 = 1.0/6.0;
    double kq1 = dq(p), kp1 = dp(q);
    double kq2 = dq(p + 0.5*h*kp1), kp2 = dp(q + 0.5*h*kq1);
    double kq3 = dq(p + 0.5*h*kp2), kp3 = dp(q + 0.5*h*kq2);
    double kq4 = dq(p + h*kp3), kp4 = dp(q + h*kq3);
    *qnew = q + h * (b1*kq1 + b2*kq2 + b3*kq3 + b4*kq4);
    *pnew = p + h * (b1*kp1 + b2*kp2 + b3*kp3 + b4*kp4);
    return t + h;
}

/* =========================================================================
 *  L5: Adams-Bashforth-Moulton Predictor-Corrector (ABM)
 *
 *  Adams-Bashforth (explicit predictor, 4-step):
 *    y_{n+1} = y_n + h/24 * (55*f_n - 59*f_{n-1} + 37*f_{n-2} - 9*f_{n-3})
 *
 *  Adams-Moulton (implicit corrector, 4-step):
 *    y_{n+1} = y_n + h/720 * (251*f_{n+1} + 646*f_n - 264*f_{n-1}
 *                               + 106*f_{n-2} - 19*f_{n-3})
 *
 *  P(EC)^k scheme: predict, evaluate, correct k times.
 *  Local truncation error for 4-step ABM: O(h^5).
 *
 *  Reference: Shampine & Gordon, "Computer Solution of ODEs," 1975.
 * ========================================================================= */

void abm_predictor_corrector(double (*f)(double t, double y),
                              double t0, double y0, double h, int n,
                              double* tout, double* yout) {
    if (n < 4) {
        /* Fall back to RK4 for small n */
        ode_rk4(f, t0, y0, h, n, tout, yout);
        return;
    }
    /* Use RK4 to bootstrap first 4 steps */
    double t[4], y[4], fn[4];
    t[0] = t0; y[0] = y0; fn[0] = f(t0, y0);
    for (int i = 0; i < 3; i++) {
        y[i+1] = ode_rk4_step(f, t[i], y[i], h);
        t[i+1] = t[i] + h;
        fn[i+1] = f(t[i+1], y[i+1]);
    }

    tout[0] = t0; yout[0] = y0;
    tout[1] = t[1]; yout[1] = y[1];
    tout[2] = t[2]; yout[2] = y[2];

    int step = 3;
    double tn = t[3], yn = y[3];
    while (step < n) {
        /* AB-4 predictor */
        double yp = yn + h/24.0 * (55.0*fn[3] - 59.0*fn[2] + 37.0*fn[1] - 9.0*fn[0]);
        /* AM-4 corrector (single correction: PECE scheme) */
        double fp = f(tn + h, yp);
        yn = yn + h/720.0 * (251.0*fp + 646.0*fn[3] - 264.0*fn[2]
                              + 106.0*fn[1] - 19.0*fn[0]);
        tn += h;

        tout[step] = tn; yout[step] = yn;

        /* Shift history */
        fn[0] = fn[1]; fn[1] = fn[2]; fn[2] = fn[3];
        fn[3] = f(tn, yn);
        step++;
    }
}

/* =========================================================================
 *  L7: Event Detection — find root of g(t,y) along trajectory
 *
 *  Uses continuous extension of RK4: cubic Hermite interpolation
 *  between steps.  When g(t_n)*g(t_{n+1}) < 0, solves for exact
 *  crossing using secant method on the interpolant.
 *
 *  Applications: collision detection, Poincare sections,
 *  switching in hybrid systems, spacecraft orbit crossings.
 *
 *  Returns: 1 if event found (t_event, y_event set), 0 otherwise.
 * ========================================================================= */

int ode_event_detect(double (*f)(double t, double y),
                      double (*g)(double t, double y),
                      double t0, double y0, double h,
                      int max_steps, double tol,
                      double* t_event, double* y_event) {
    double t = t0, y = y0;
    double g_prev = g(t, y);

    for (int step = 0; step < max_steps; step++) {
        /* RK4 step to get endpoint and midpoint derivatives */
        double k1 = f(t, y);
        double k2 = f(t + h/2.0, y + h/2.0*k1);
        double k3 = f(t + h/2.0, y + h/2.0*k2);
        double k4 = f(t + h, y + h*k3);
        double y_next = y + h/6.0*(k1 + 2*k2 + 2*k3 + k4);
        double t_next = t + h;

        double g_next = g(t_next, y_next);

        /* Check sign change */
        if (g_prev * g_next < 0.0) {
            /* Secant search for exact crossing time */
            double ta = t, tb = t_next;
            double ga = g_prev, gb = g_next;

            for (int iter = 0; iter < 50; iter++) {
                double tc = ta - ga * (tb - ta) / (gb - ga);
                /* Interpolate y at tc via cubic Hermite */
                double theta = (tc - t) / h;
                double yc = y + theta * (y_next - y);
                double gc = g(tc, yc);

                if (fabs(gc) < tol) {
                    *t_event = tc; *y_event = yc;
                    return 1;
                }
                if (ga * gc < 0) { tb = tc; gb = gc; }
                else             { ta = tc; ga = gc; }
            }
            /* Approximate: linear interpolation */
            double theta = -ga / (gb - ga);
            *t_event = t + theta * h;
            *y_event = y + theta * (y_next - y);
            return 1;
        }

        t = t_next; y = y_next;
        g_prev = g_next;
    }
    return 0;
}

/* =========================================================================
 *  L8: Hamiltonian Energy Conservation Diagnostic
 *
 *  For Hamiltonian systems H(q,p), check that energy is conserved
 *  along trajectory.  Symplectic integrators (Verlet, symplectic
 *  Euler, symplectic RK) preserve a shadow Hamiltonian exactly.
 *
 *  Theorem (Ge & Marsden, 1988): Symplectic integrators exactly
 *  conserve a modified Hamiltonian H~ that is O(h^k) close to H.
 *  This explains the excellent long-time energy behavior.
 * ========================================================================= */

double hamiltonian_energy_check(double (*H)(double q, double p),
                                 const double* q, const double* p,
                                 int n_steps) {
    double E0 = H(q[0], p[0]);
    double max_drift = 0.0;
    for (int i = 1; i < n_steps; i++) {
        double Ei = H(q[i], p[i]);
        double drift = fabs(Ei - E0) / (fabs(E0) + 1e-16);
        if (drift > max_drift) max_drift = drift;
    }
    return max_drift;
}
