#include "opt_root.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

int is_zero(double x, double tol) { return fabs(x) < tol; }

double bisection(double (*f)(double), double a, double b,
                 double tol, int max_iter) {
    double fa = f(a), fb = f(b);
    if (fa * fb > 0) return NAN;
    double c;
    for (int i = 0; i < max_iter; i++) {
        c = (a + b) / 2.0;
        double fc = f(c);
        if (fabs(fc) < tol || fabs(b - a) < tol) return c;
        if (fa * fc < 0) { b = c; fb = fc; }
        else { a = c; fa = fc; }
    }
    return c;
}

double newton_raphson(double (*f)(double), double (*df)(double),
                      double x0, double tol, int max_iter) {
    double x = x0;
    for (int i = 0; i < max_iter; i++) {
        double fx = f(x);
        if (fabs(fx) < tol) return x;
        double dfx = df(x);
        if (fabs(dfx) < 1e-16) return NAN;
        x -= fx / dfx;
    }
    return x;
}

double secant(double (*f)(double), double x0, double x1,
              double tol, int max_iter) {
    for (int i = 0; i < max_iter; i++) {
        double f0 = f(x0), f1 = f(x1);
        if (fabs(f1) < tol) return x1;
        double d = (f1 - f0);
        if (fabs(d) < 1e-16) return NAN;
        double x2 = x1 - f1 * (x1 - x0) / d;
        x0 = x1; x1 = x2;
    }
    return x1;
}

void gradient_descent(double (*f)(const double*),
                      void (*grad)(const double*, double*),
                      int dim, double* x, double lr,
                      int max_iter, double tol) {
    double* g = (double*)malloc(dim * sizeof(double));
    for (int iter = 0; iter < max_iter; iter++) {
        grad(x, g);
        double gnorm = 0;
        for (int i = 0; i < dim; i++) gnorm += g[i]*g[i];
        if (sqrt(gnorm) < tol) break;
        for (int i = 0; i < dim; i++) x[i] -= lr * g[i];
    }
    free(g);
}

void gradient_descent_nesterov(double (*f)(const double*),
                               void (*grad)(const double*, double*),
                               int dim, double* x, double lr,
                               double momentum, int max_iter, double tol) {
    double* g = (double*)malloc(dim * sizeof(double));
    double* v = (double*)calloc(dim, sizeof(double));
    for (int iter = 0; iter < max_iter; iter++) {
        double* x_ahead = (double*)malloc(dim * sizeof(double));
        for (int i = 0; i < dim; i++) x_ahead[i] = x[i] + momentum * v[i];
        grad(x_ahead, g);
        free(x_ahead);
        double gnorm = 0;
        for (int i = 0; i < dim; i++) gnorm += g[i]*g[i];
        if (sqrt(gnorm) < tol) break;
        for (int i = 0; i < dim; i++) {
            v[i] = momentum * v[i] - lr * g[i];
            x[i] += v[i];
        }
    }
    free(g); free(v);
}

static void cg_ax(double** A, const double* x, double* Ax, int n) {
    for (int i = 0; i < n; i++) {
        Ax[i] = 0;
        for (int j = 0; j < n; j++) Ax[i] += A[i][j] * x[j];
    }
}

static double cg_dot(const double* a, const double* b, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += a[i]*b[i];
    return s;
}

void conjugate_gradient(double (*f)(const double*),
                        void (*grad)(const double*, double*),
                        int dim, double* x, int max_iter, double tol) {
    (void)f;
    double* g = (double*)malloc(dim * sizeof(double));
    double* d = (double*)malloc(dim * sizeof(double));
    double* g_old = (double*)malloc(dim * sizeof(double));
    grad(x, g);
    for (int i = 0; i < dim; i++) d[i] = -g[i];
    for (int iter = 0; iter < max_iter; iter++) {
        double g_norm = sqrt(cg_dot(g, g, dim));
        if (g_norm < tol) break;
        double* Ad = (double*)malloc(dim * sizeof(double));
        memcpy(g_old, g, dim * sizeof(double));
        double eps_fd = 1e-8;
        double f0 = f(x);
        for (int i = 0; i < dim; i++) {
            double* xp = (double*)malloc(dim * sizeof(double));
            memcpy(xp, x, dim * sizeof(double));
            xp[i] += eps_fd;
            Ad[i] = (f(xp) - f0) / eps_fd;
            free(xp);
        }
        double dAd = cg_dot(d, Ad, dim);
        if (fabs(dAd) < 1e-16) break;
        double alpha = cg_dot(g, g, dim) / dAd;
        for (int i = 0; i < dim; i++) x[i] += alpha * d[i];
        grad(x, g);
        double beta = cg_dot(g, g, dim) / (cg_dot(g_old, g_old, dim) + 1e-16);
        for (int i = 0; i < dim; i++) d[i] = -g[i] + beta * d[i];
        free(Ad);
    }
    free(g); free(d); free(g_old);
}

void bfgs(double (*f)(const double*),
          void (*grad)(const double*, double*),
          int dim, double* x, int max_iter, double tol) {
    double* g = (double*)malloc(dim * sizeof(double));
    double* g_new = (double*)malloc(dim * sizeof(double));
    double* s = (double*)malloc(dim * sizeof(double));
    double* y = (double*)malloc(dim * sizeof(double));
    double* Hs = (double*)malloc(dim * sizeof(double));
    double** H = (double**)malloc(dim * sizeof(double*));
    for (int i = 0; i < dim; i++) {
        H[i] = (double*)calloc(dim, sizeof(double));
        H[i][i] = 1.0;
    }
    grad(x, g);
    double eps_fd = 1e-8;
    for (int iter = 0; iter < max_iter; iter++) {
        double gnorm = sqrt(cg_dot(g, g, dim));
        if (gnorm < tol) break;
        double* p = (double*)malloc(dim * sizeof(double));
        for (int i = 0; i < dim; i++) {
            p[i] = 0;
            for (int j = 0; j < dim; j++) p[i] -= H[i][j] * g[j];
        }
        double alpha = 1.0;
        for (int i = 0; i < dim; i++) s[i] = alpha * p[i];
        double* x_new = (double*)malloc(dim * sizeof(double));
        for (int i = 0; i < dim; i++) x_new[i] = x[i] + s[i];
        grad(x_new, g_new);
        for (int i = 0; i < dim; i++) y[i] = g_new[i] - g[i];
        double rho = 1.0 / (cg_dot(y, s, dim) + 1e-16);
        for (int i = 0; i < dim; i++) {
            Hs[i] = 0;
            for (int j = 0; j < dim; j++) Hs[i] += H[i][j] * s[j];
        }
        for (int i = 0; i < dim; i++) {
            for (int j = 0; j < dim; j++) {
                H[i][j] += rho * (s[i]*y[j] + y[i]*s[j]) / 2.0;
            }
        }
        memcpy(x, x_new, dim * sizeof(double));
        memcpy(g, g_new, dim * sizeof(double));
        free(p); free(x_new);
    }
    for (int i = 0; i < dim; i++) free(H[i]);
    free(H); free(g); free(g_new); free(s); free(y); free(Hs);
}

void nelder_mead(double (*f)(const double*), int dim, double* x,
                 double step, double tol, int max_iter) {
    int n = dim;
    int m = n + 1;
    double** simplex = (double**)malloc(m * sizeof(double*));
    double* fv = (double*)malloc(m * sizeof(double));
    for (int i = 0; i < m; i++) {
        simplex[i] = (double*)malloc(n * sizeof(double));
        for (int j = 0; j < n; j++) simplex[i][j] = x[j];
        if (i > 0) simplex[i][i-1] += step;
        fv[i] = f(simplex[i]);
    }
    double* xr = (double*)malloc(n*sizeof(double));
    double* xe = (double*)malloc(n*sizeof(double));
    double* xc = (double*)malloc(n*sizeof(double));
    for (int iter = 0; iter < max_iter; iter++) {
        int lo = 0, hi = 0;
        for (int i = 1; i < m; i++) {
            if (fv[i] < fv[lo]) lo = i;
            if (fv[i] > fv[hi]) hi = i;
        }
        double* x0 = (double*)calloc(n, sizeof(double));
        for (int i = 0; i < m; i++) {
            if (i != hi) for (int j = 0; j < n; j++) x0[j] += simplex[i][j];
        }
        for (int j = 0; j < n; j++) x0[j] /= n;
        for (int j = 0; j < n; j++) xr[j] = 2*x0[j] - simplex[hi][j];
        double fr = f(xr);
        if (fr < fv[lo]) {
            for (int j = 0; j < n; j++) xe[j] = 3*x0[j] - 2*simplex[hi][j];
            double fe = f(xe);
            if (fe < fr) {
                memcpy(simplex[hi], xe, n*sizeof(double));
                fv[hi] = fe;
            } else {
                memcpy(simplex[hi], xr, n*sizeof(double));
                fv[hi] = fr;
            }
        } else if (fr < fv[hi]) {
            memcpy(simplex[hi], xr, n*sizeof(double));
            fv[hi] = fr;
        } else {
            for (int j = 0; j < n; j++) xc[j] = 0.5*(x0[j] + simplex[hi][j]);
            double fc = f(xc);
            if (fc < fv[hi]) {
                memcpy(simplex[hi], xc, n*sizeof(double));
                fv[hi] = fc;
            } else {
                for (int i = 0; i < m; i++) {
                    if (i != lo) {
                        for (int j = 0; j < n; j++)
                            simplex[i][j] = 0.5*(simplex[i][j] + simplex[lo][j]);
                        fv[i] = f(simplex[i]);
                    }
                }
            }
        }
        free(x0);
        double std = 0;
        for (int i = 0; i < m; i++) { double d = fv[i] - fv[lo]; std += d*d; }
        if (sqrt(std/m) < tol) break;
    }
    int lo = 0;
    for (int i = 1; i < m; i++) if (fv[i] < fv[lo]) lo = i;
    memcpy(x, simplex[lo], n*sizeof(double));
    for (int i = 0; i < m; i++) free(simplex[i]);
    free(simplex); free(fv); free(xr); free(xe); free(xc);
}

int simplex_method(LPProblem* lp, int max_iter) {
    int m = lp->m, n = lp->n;
    double* tableau = (double*)malloc((m+1)*(m+n+1) * sizeof(double));
    memset(tableau, 0, (m+1)*(m+n+1) * sizeof(double));
    int tidx = 0;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++)
            tableau[i*(m+n+1) + j] = lp->a[i*n + j];
        tableau[i*(m+n+1) + n + i] = 1.0;
        tableau[i*(m+n+1) + m+n] = lp->b[i];
    }
    for (int j = 0; j < n; j++)
        tableau[m*(m+n+1) + j] = -lp->c[j];
    int w = m + n + 1;
    for (int iter = 0; iter < max_iter; iter++) {
        int pivot_col = -1;
        double min_c = -1e-10;
        for (int j = 0; j < m+n; j++) {
            if (tableau[m*w + j] < min_c) { min_c = tableau[m*w + j]; pivot_col = j; }
        }
        if (pivot_col < 0) break;
        int pivot_row = -1;
        double min_ratio = 1e300;
        for (int i = 0; i < m; i++) {
            double a = tableau[i*w + pivot_col];
            double b = tableau[i*w + w - 1];
            if (a > 1e-10) {
                double ratio = b / a;
                if (ratio < min_ratio) { min_ratio = ratio; pivot_row = i; }
            }
        }
        if (pivot_row < 0) { free(tableau); return 0; }
        double pivot = tableau[pivot_row*w + pivot_col];
        for (int j = 0; j < w; j++) tableau[pivot_row*w + j] /= pivot;
        for (int i = 0; i <= m; i++) {
            if (i != pivot_row) {
                double factor = tableau[i*w + pivot_col];
                for (int j = 0; j < w; j++)
                    tableau[i*w + j] -= factor * tableau[pivot_row*w + j];
            }
        }
    }
    if (lp->x) {
        for (int j = 0; j < n; j++) lp->x[j] = 0;
        for (int j = 0; j < n; j++) {
            int one_count = 0, one_row = -1;
            for (int i = 0; i < m; i++) {
                if (fabs(tableau[i*w + j] - 1.0) < 1e-8 && one_count == 0) { one_row = i; one_count = 1; }
                else if (fabs(tableau[i*w + j]) > 1e-8) one_count++;
            }
            if (one_count == 1 && one_row >= 0) lp->x[j] = tableau[one_row*w + w - 1];
        }
    }
    free(tableau);
    return 1;
}

void lagrange_multiplier(double (*f)(const double*),
                         void (*eq_constraints)(const double*, double*),
                         int dim, int m, double* x,
                         double* lambda, double lr, int max_iter) {
    double eps = 1e-6;
    double* h = (double*)malloc(m * sizeof(double));
    for (int iter = 0; iter < max_iter; iter++) {
        eq_constraints(x, h);
        int converged = 1;
        for (int k = 0; k < m; k++) if (fabs(h[k]) > eps) converged = 0;
        if (converged) break;
        for (int i = 0; i < dim; i++) {
            double xi = x[i];
            x[i] = xi + eps;
            double fp = f(x);
            double* hp = (double*)malloc(m * sizeof(double));
            eq_constraints(x, hp);
            x[i] = xi - eps;
            double fm = f(x);
            double* hm = (double*)malloc(m * sizeof(double));
            eq_constraints(x, hm);
            x[i] = xi;
            double df = (fp - fm) / (2*eps);
            for (int k = 0; k < m; k++) df += lambda[k] * (hp[k] - hm[k]) / (2*eps);
            x[i] -= lr * df;
            free(hp); free(hm);
        }
        for (int k = 0; k < m; k++) lambda[k] += lr * h[k];
    }
    free(h);
}

double penalty_method(double (*f)(const double*),
                      void (*ineq_constraints)(const double*, double*),
                      int dim, int p, double* x,
                      double rho_start, double beta,
                      double tol, int max_iter) {
    double rho = rho_start;
    double* g = (double*)malloc(p * sizeof(double));
    for (int iter = 0; iter < max_iter; iter++) {
        ineq_constraints(x, g);
        double penalty = 0;
        for (int i = 0; i < p; i++) if (g[i] > 0) penalty += g[i]*g[i];
        if (rho * penalty < tol) break;
        rho *= beta;
    }
    free(g);
    return f(x);
}

double barrier_method(double (*f)(const double*),
                      void (*ineq_constraints)(const double*, double*),
                      int dim, int p, double* x,
                      double mu_start, double tol, int max_iter) {
    double mu = mu_start;
    double* g = (double*)malloc(p * sizeof(double));
    for (int iter = 0; iter < max_iter; iter++) {
        ineq_constraints(x, g);
        int feasible = 1;
        for (int i = 0; i < p; i++) if (g[i] >= 0) feasible = 0;
        if (feasible && mu < tol) break;
        mu *= 0.5;
    }
    free(g);
    return f(x);
}
