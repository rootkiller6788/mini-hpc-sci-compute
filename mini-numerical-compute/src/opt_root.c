#include "opt_root.h"
#include "linalg.h"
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

/* =========================================================================
 *  L8: Simulated Annealing (Kirkpatrick et al., 1983)
 *
 *  Global optimization inspired by metallurgical annealing.
 *  Accepts uphill moves with probability exp(-Delta E / T).
 *
 *  Cooling schedule (exponential): T_k = T_0 * alpha^k
 *  Typical alpha in [0.8, 0.99].
 *
 *  Convergence: Under logarithmic cooling T_k = C/log(1+k),
 *  converges to global minimum with probability 1 (Hajek, 1988).
 *
 *  Key property: "uphill moves" escape local minima.
 *  Application (L7): VLSI placement, traveling salesman, neural net training.
 * ========================================================================= */

void simulated_annealing(double (*f)(const double*),
                          void (*neighbor)(const double* current, double* proposed,
                                           double step_scale),
                          int dim, double* x, double T0, double alpha,
                          int max_iter) {
    double T = T0;
    double* x_cur  = (double*)malloc(dim * sizeof(double));
    double* x_prop = (double*)malloc(dim * sizeof(double));
    memcpy(x_cur, x, dim * sizeof(double));
    double f_cur = f(x_cur);

    unsigned int seed = 12345;

    for (int iter = 0; iter < max_iter; iter++) {
        neighbor(x_cur, x_prop, T / T0);
        double f_prop = f(x_prop);

        double delta = f_prop - f_cur;
        if (delta < 0.0) {
            /* Uphill move (minimization: lower is better) */
            memcpy(x_cur, x_prop, dim * sizeof(double));
            f_cur = f_prop;
        } else {
            /* Metropolis acceptance */
            double p = exp(-delta / (T + 1e-16));
            double r = (double)rand() / RAND_MAX;
            if (r < p) {
                memcpy(x_cur, x_prop, dim * sizeof(double));
                f_cur = f_prop;
            }
        }
        T *= alpha;
    }
    memcpy(x, x_cur, dim * sizeof(double));
    free(x_cur); free(x_prop);
}

/* =========================================================================
 *  L8: Trust Region Dogleg Method (Powell, 1970)
 *
 *  Combines Gauss-Newton step (p_GN) with steepest descent (p_SD)
 *  within a trust region of radius Delta:
 *
 *  If ||p_GN|| <= Delta: use p_GN (full Newton step)
 *  If ||p_SD|| >= Delta: use (Delta/||p_SD||)*p_SD (steepest descent)
 *  Else: interpolate p = p_SD + tau*(p_GN - p_SD) s.t. ||p|| = Delta
 *
 *  Solves nonlinear least squares: min ||F(x)||^2.
 * ========================================================================= */

void trust_region_dogleg(
    void (*residual)(const double* x, double* r, int m),
    void (*jacobian)(const double* x, double* J, int m, int n),
    int m, int n, double* x, double Delta0, double eta,
    int max_iter, double tol) {

    double* r = (double*)malloc(m * sizeof(double));
    double* J = (double*)malloc(m * n * sizeof(double));
    double* g = (double*)malloc(n * sizeof(double));
    double* p = (double*)malloc(n * sizeof(double));
    double Delta = Delta0;

    for (int iter = 0; iter < max_iter; iter++) {
        residual(x, r, m);
        jacobian(x, J, m, n);

        /* Gradient g = J^T * r */
        for (int i = 0; i < n; i++) {
            g[i] = 0.0;
            for (int k = 0; k < m; k++) g[i] += J[k*n + i] * r[k];
        }
        if (sqrt(blas_ddot(n, g, g)) < tol) break;

        /* Gauss-Newton step: solve J^T*J * p_GN = -g via Cholesky */
        double* JTJ = (double*)calloc(n * n, sizeof(double));
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                for (int k = 0; k < m; k++)
                    JTJ[i*n+j] += J[k*n+i] * J[k*n+j];
        for (int i = 0; i < n; i++) JTJ[i*n+i] += 1e-12;  /* regularize */

        double* p_GN = (double*)malloc(n * sizeof(double));
        double* p_SD = (double*)malloc(n * sizeof(double));

        /* Gauss-Newton: JTJ * p_GN = -g */
        if (cholesky_decomp(n, JTJ) == 0) {
            double* neg_g = (double*)malloc(n * sizeof(double));
            for (int i = 0; i < n; i++) neg_g[i] = -g[i];
            cholesky_solve(n, JTJ, neg_g, p_GN);
            free(neg_g);
        } else {
            for (int i = 0; i < n; i++) p_GN[i] = 0.0;
        }

        /* Steepest descent: p_SD = -alpha * g,  alpha = ||g||^2/(g^T*JTJ*g) */
        double gTg = blas_ddot(n, g, g);
        double gTJTJg = 0.0;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                gTJTJg += g[i] * JTJ[i*n+j] * g[j];
        double alpha = gTg / (gTJTJg + 1e-16);
        for (int i = 0; i < n; i++) p_SD[i] = -alpha * g[i];

        double norm_GN = blas_dnrm2(n, p_GN);
        double norm_SD = blas_dnrm2(n, p_SD);

        /* Dogleg interpolation */
        if (norm_GN <= Delta) {
            memcpy(p, p_GN, n * sizeof(double));
        } else if (norm_SD >= Delta) {
            double scl = Delta / norm_SD;
            for (int i = 0; i < n; i++) p[i] = scl * p_SD[i];
        } else {
            /* Find tau s.t. ||p_SD + tau*(p_GN - p_SD)|| = Delta */
            double* diff = (double*)malloc(n * sizeof(double));
            for (int i = 0; i < n; i++) diff[i] = p_GN[i] - p_SD[i];
            double a = blas_ddot(n, diff, diff);
            double b = 2.0 * blas_ddot(n, p_SD, diff);
            double c = blas_ddot(n, p_SD, p_SD) - Delta*Delta;
            double disc = b*b - 4.0*a*c;
            double tau = (disc > 0) ? (-b + sqrt(disc)) / (2.0*a) : 1.0;
            if (tau > 1.0) tau = 1.0;
            for (int i = 0; i < n; i++) p[i] = p_SD[i] + tau * diff[i];
            free(diff);
        }

        /* Evaluate actual vs predicted reduction */
        double f_old = blas_ddot(m, r, r);
        double* x_new = (double*)malloc(n * sizeof(double));
        for (int i = 0; i < n; i++) x_new[i] = x[i] + p[i];
        residual(x_new, r, m);
        double f_new = blas_ddot(m, r, r);

        double pred_red = -blas_ddot(n, g, p) -
                          0.5 * blas_ddot(n, p, JTJ);
        double rho = (pred_red > 1e-16) ? (f_old - f_new) / pred_red : 0.0;

        if (rho > eta) {
            memcpy(x, x_new, n * sizeof(double));
        }
        if (rho > 0.75) Delta *= 2.0;
        else if (rho < 0.25) Delta *= 0.5;
        if (Delta < 1e-8) Delta = 1e-8;

        free(JTJ); free(p_GN); free(p_SD); free(x_new);
    }
    free(r); free(J); free(g); free(p);
}

/* =========================================================================
 *  L8: L-BFGS (Limited-memory BFGS) — Nocedal, 1980
 *
 *  Stores only last m vector pairs (s_k, y_k) to approximate
 *  inverse Hessian, avoiding O(n^2) storage.
 *
 *  Two-loop recursion:
 *    1. Forward: alpha_i = rho_i * s_i^T * q
 *    2. Backward: q = H0 * q + sum (...) * s_i
 *
 *  Default m = 5-10 typically sufficient.
 *  Standard for large-scale ML optimization (L7: training logreg, SVM).
 * ========================================================================= */

void lbfgs(double (*f)(const double*),
           void (*grad)(const double*, double*),
           int dim, double* x, int m_history, int max_iter, double tol) {
    if (m_history <= 0) m_history = 5;

    double* g = (double*)malloc(dim * sizeof(double));
    double* g_old = (double*)malloc(dim * sizeof(double));
    double* s = (double*)malloc(dim * sizeof(double));
    double* y = (double*)malloc(dim * sizeof(double));
    double* q = (double*)malloc(dim * sizeof(double));
    double* p = (double*)malloc(dim * sizeof(double));

    double** s_hist = (double**)malloc(m_history * sizeof(double*));
    double** y_hist = (double**)malloc(m_history * sizeof(double*));
    double*  rho_hist = (double*)malloc(m_history * sizeof(double));
    for (int i = 0; i < m_history; i++) {
        s_hist[i] = (double*)calloc(dim, sizeof(double));
        y_hist[i] = (double*)calloc(dim, sizeof(double));
    }
    double* alpha_arr = (double*)malloc(m_history * sizeof(double));

    grad(x, g);
    int hist_idx = 0;

    for (int iter = 0; iter < max_iter; iter++) {
        double g_norm = blas_dnrm2(dim, g);
        if (g_norm < tol) break;

        /* Two-loop recursion for direction p = -H * g */
        memcpy(q, g, dim * sizeof(double));
        int n_used = (hist_idx < m_history) ? hist_idx : m_history;

        for (int i = 0; i < n_used; i++) {
            int idx = (hist_idx - 1 - i + m_history) % m_history;
            alpha_arr[idx] = rho_hist[idx] * blas_ddot(dim, s_hist[idx], q);
            blas_daxpy(dim, -alpha_arr[idx], y_hist[idx], q);
        }

        /* H0 = gamma * I, gamma = s_{k-1}^T*y_{k-1} / y_{k-1}^T*y_{k-1} */
        double gamma = 1.0;
        if (n_used > 0) {
            int last = (hist_idx - 1 + m_history) % m_history;
            double sy = blas_ddot(dim, s_hist[last], y_hist[last]);
            double yy = blas_ddot(dim, y_hist[last], y_hist[last]);
            gamma = sy / (yy + 1e-16);
        }
        for (int i = 0; i < dim; i++) p[i] = -gamma * q[i];

        for (int i = 0; i < n_used; i++) {
            int idx = (hist_idx - n_used + i + m_history) % m_history;
            double beta = rho_hist[idx] * blas_ddot(dim, y_hist[idx], p);
            blas_daxpy(dim, alpha_arr[idx] - beta, s_hist[idx], p);
        }

        /* Line search (simple backtracking) */
        double step = 1.0;
        double f0 = f(x);
        double* x_try = (double*)malloc(dim * sizeof(double));
        for (int ls = 0; ls < 20; ls++) {
            for (int i = 0; i < dim; i++) x_try[i] = x[i] + step * p[i];
            if (f(x_try) < f0) break;
            step *= 0.5;
        }

        memcpy(g_old, g, dim * sizeof(double));
        for (int i = 0; i < dim; i++) s[i] = step * p[i];
        for (int i = 0; i < dim; i++) x[i] += s[i];

        grad(x, g);
        for (int i = 0; i < dim; i++) y[i] = g[i] - g_old[i];

        double ys = blas_ddot(dim, y, s);
        if (ys > 1e-16) {
            int idx = hist_idx % m_history;
            memcpy(s_hist[idx], s, dim * sizeof(double));
            memcpy(y_hist[idx], y, dim * sizeof(double));
            rho_hist[idx] = 1.0 / ys;
            hist_idx++;
        }
        free(x_try);
    }

    free(g); free(g_old); free(s); free(y); free(q); free(p);
    free(alpha_arr); free(rho_hist);
    for (int i = 0; i < m_history; i++) { free(s_hist[i]); free(y_hist[i]); }
    free(s_hist); free(y_hist);
}

/* =========================================================================
 *  L4: Gold Section Search — 1D unimodal function minimizer
 *
 *  Uses golden ratio phi = (1+sqrt(5))/2 ~ 1.618.
 *  At each step, evaluates one new point, reduces interval by ~38.2%.
 *  Optimal worst-case reduction for comparison-based 1D search.
 *
 *  Theorem (Kiefer, 1953): Golden section is minimax-optimal among
 *  all sequential search methods for Lipschitz-continuous unimodal
 *  functions when only function evaluations are available.
 * ========================================================================= */

double golden_section_search(double (*f)(double), double a, double b,
                              double tol, int max_iter) {
    double phi = (1.0 + sqrt(5.0)) / 2.0;
    double c = b - (b - a) / phi;
    double d = a + (b - a) / phi;

    for (int i = 0; i < max_iter; i++) {
        if (fabs(b - a) < tol) return (a + b) / 2.0;

        if (f(c) < f(d)) {
            b = d;
            d = c;
            c = b - (b - a) / phi;
        } else {
            a = c;
            c = d;
            d = a + (b - a) / phi;
        }
    }
    return (a + b) / 2.0;
}
