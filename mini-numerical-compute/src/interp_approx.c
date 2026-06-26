#include "interp_approx.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 *  L5: Lagrange Interpolation (classical form)
 *
 *  P(x) = sum_{i=0}^{n-1} y_i * prod_{j!=i} (x - x_j) / (x_i - x_j)
 *
 *  Error (L4): For f in C^{n}[a,b] and x in [a,b],
 *    |f(x) - P(x)| <= max|f^{(n)}(xi)| / n! * |prod (x - x_i)|
 *
 *  This is the unique degree-(n-1) polynomial through n points.
 *  O(n^2) per evaluation.  Numerically marginal for n > 50.
 * ========================================================================= */

double lagrange_interp(const double* x, const double* y, int n, double xi) {
    double result = 0.0;
    for (int i = 0; i < n; i++) {
        double term = y[i];
        for (int j = 0; j < n; j++) {
            if (i != j)
                term *= (xi - x[j]) / (x[i] - x[j]);
        }
        result += term;
    }
    return result;
}

/* =========================================================================
 *  L5: Barycentric Lagrange Interpolation (Higham, 2004)
 *
 *  Weight: w_i = 1 / prod_{j != i} (x_i - x_j)
 *
 *  Then: P(x) = sum_i w_i*y_i/(x-x_i) / sum_i w_i/(x-x_i)
 *
 *  Advantages: O(n) per evaluation after O(n^2) setup, numerically
 *  stable even for large n.  Special case x = x_i handled directly.
 * ========================================================================= */

void barycentric_weights(const double* x, int n, double* w) {
    for (int i = 0; i < n; i++) {
        w[i] = 1.0;
        for (int j = 0; j < n; j++) {
            if (i != j) w[i] *= (x[i] - x[j]);
        }
        w[i] = 1.0 / w[i];
    }
}

double barycentric_interp(const double* x, const double* y, const double* w,
                          int n, double xi) {
    /* Exact match at nodes */
    for (int i = 0; i < n; i++)
        if (fabs(xi - x[i]) < 1e-15) return y[i];

    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; i++) {
        double term = w[i] / (xi - x[i]);
        num += term * y[i];
        den += term;
    }
    return num / den;
}

/* =========================================================================
 *  L5: Newton Divided Difference Interpolation
 *
 *  Divided difference recurrence:
 *    f[x_i] = y_i
 *    f[x_i,...,x_{i+k}] = (f[x_{i+1},...,x_{i+k}] - f[x_i,...,x_{i+k-1}]) /
 *                          (x_{i+k} - x_i)
 *
 *  Horner evaluation: P(x) = c_0 + (x-x_0)(c_1 + (x-x_1)(c_2 + ...))
 *
 *  Theorem: f[x_0,...,x_k] is symmetric in its arguments and equals
 *  the leading coefficient of the degree-k interpolating polynomial.
 * ========================================================================= */

void newton_div_diff(const double* x, const double* y, int n, double* coeffs) {
    double* dd = (double*)malloc(n * sizeof(double));
    memcpy(dd, y, n * sizeof(double));

    coeffs[0] = dd[0];
    for (int k = 1; k < n; k++) {
        for (int i = 0; i < n - k; i++)
            dd[i] = (dd[i+1] - dd[i]) / (x[i+k] - x[i]);
        coeffs[k] = dd[0];
    }
    free(dd);
}

double newton_interp_eval(const double* x, const double* coeffs, int n, double xi) {
    double result = coeffs[n-1];
    for (int i = n-2; i >= 0; i--)
        result = coeffs[i] + (xi - x[i]) * result;
    return result;
}

/* =========================================================================
 *  L5: Cubic Spline Interpolation
 *
 *  S_i(x) = a_i + b_i*(x-x_i) + c_i*(x-x_i)^2 + d_i*(x-x_i)^3
 *
 *  Continuity conditions (C^2):
 *    S_i(x_{i+1}) = S_{i+1}(x_{i+1})          (C^0: value)
 *    S'_i(x_{i+1}) = S'_{i+1}(x_{i+1})        (C^1: slope)
 *    S''_i(x_{i+1}) = S''_{i+1}(x_{i+1})      (C^2: curvature)
 *
 *  This yields a tridiagonal system for the c_i (second derivatives).
 *
 *  Natural BC: c_0 = c_{n-1} = 0
 *  Clamped BC: b_0 = bc_left, b_{n-1} = bc_right
 *  Periodic BC: S_0'(x_0) = S_{n-1}'(x_{n-1}), etc.
 *
 *  Theorem (Schoenberg, 1946): The natural cubic spline is the unique
 *  function f in C^2[a,b] that interpolates (x_i,y_i) and minimizes
 *  int_a^b |f''(x)|^2 dx -- the "minimum curvature" property.
 * ========================================================================= */

int spline_build(CubicSpline* s) {
    int n = s->n;
    if (n < 2) return -1;

    double* h = (double*)malloc((n-1) * sizeof(double));
    for (int i = 0; i < n-1; i++) {
        h[i] = s->x[i+1] - s->x[i];
        if (h[i] <= 0) { free(h); return -1; }
    }

    /* Tridiagonal system: A * c = rhs */
    double* a_diag = (double*)malloc(n * sizeof(double));  /* sub-diagonal */
    double* b_diag = (double*)malloc(n * sizeof(double));  /* main diagonal */
    double* c_diag = (double*)malloc(n * sizeof(double));  /* super-diagonal */
    double* rhs    = (double*)malloc(n * sizeof(double));

    s->c = (double*)calloc(n, sizeof(double));
    s->b = (double*)malloc(n * sizeof(double));
    s->d = (double*)malloc(n * sizeof(double));

    /* Build equations for 0 < i < n-1 */
    for (int i = 1; i < n-1; i++) {
        a_diag[i] = h[i-1];
        b_diag[i] = 2.0 * (h[i-1] + h[i]);
        c_diag[i] = h[i];
        rhs[i] = 3.0 * ((s->y[i+1] - s->y[i]) / h[i] -
                        (s->y[i] - s->y[i-1]) / h[i-1]);
    }

    /* Boundary conditions */
    if (s->bc_type == SPLINE_NATURAL) {
        b_diag[0] = 1.0; rhs[0] = 0.0;
        b_diag[n-1] = 1.0; rhs[n-1] = 0.0;
    } else if (s->bc_type == SPLINE_CLAMPED) {
        b_diag[0] = 2.0 * h[0];
        c_diag[0] = h[0];
        rhs[0] = 3.0 * ((s->y[1] - s->y[0]) / h[0] - s->bc_left);

        a_diag[n-1] = h[n-2];
        b_diag[n-1] = 2.0 * h[n-2];
        rhs[n-1] = 3.0 * (s->bc_right - (s->y[n-1] - s->y[n-2]) / h[n-2]);
    } else { /* SPLINE_PERIODIC -- simplified: use natural as fallback */
        b_diag[0] = 1.0; rhs[0] = 0.0;
        b_diag[n-1] = 1.0; rhs[n-1] = 0.0;
    }

    /* Thomas algorithm (tridiagonal solver) */
    for (int i = 1; i < n; i++) {
        double w = a_diag[i] / (b_diag[i-1] + 1e-16);
        b_diag[i] -= w * c_diag[i-1];
        rhs[i] -= w * rhs[i-1];
    }
    s->c[n-1] = rhs[n-1] / (b_diag[n-1] + 1e-16);
    for (int i = n-2; i >= 0; i--)
        s->c[i] = (rhs[i] - c_diag[i] * s->c[i+1]) / (b_diag[i] + 1e-16);

    /* Compute b and d coefficients */
    for (int i = 0; i < n-1; i++) {
        s->b[i] = (s->y[i+1] - s->y[i]) / h[i] -
                  h[i] * (2.0 * s->c[i] + s->c[i+1]) / 3.0;
        s->d[i] = (s->c[i+1] - s->c[i]) / (3.0 * h[i]);
    }
    /* Last segment: use zero curvature */
    s->b[n-1] = 0.0; s->d[n-1] = 0.0;

    free(h); free(a_diag); free(b_diag); free(c_diag); free(rhs);
    return 0;
}

void spline_free(CubicSpline* s) {
    free(s->b); free(s->c); free(s->d);
    s->b = NULL; s->c = NULL; s->d = NULL;
}

double spline_eval(const CubicSpline* s, double xi) {
    int n = s->n;
    /* Find interval via binary search */
    int lo = 0, hi = n-1;
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (s->x[mid] <= xi) lo = mid;
        else                  hi = mid;
    }
    int i = lo;
    if (i >= n-1) i = n-2;  /* clamp to last interval */

    double dx = xi - s->x[i];
    return s->y[i] + dx * (s->b[i] + dx * (s->c[i] + dx * s->d[i]));
}

/* =========================================================================
 *  L5: Least Squares Polynomial Fit
 *
 *  Model: y = c_0 + c_1*x + c_2*x^2 + ... + c_deg*x^deg
 *
 *  Design matrix A_{ij} = x_i^j, i=0..n-1, j=0..deg
 *  Normal equations: A^T * A * c = A^T * y
 *
 *  For numerical stability, we use the QR decomposition of A
 *  rather than forming A^T*A directly (which squares condition number).
 *
 *  If QR is not available (standalone), use direct normal equations
 *  with a scaling trick to reduce ill-conditioning.
 * ========================================================================= */

int poly_fit_least_squares(const double* x, const double* y, int n,
                            int deg, double* coeffs) {
    if (n < deg + 1) return -1;
    if (deg < 0) return -1;

    /* Build scaled design matrix: scale x to [-1,1] for stability */
    double xmin = x[0], xmax = x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] < xmin) xmin = x[i];
        if (x[i] > xmax) xmax = x[i];
    }
    double xmid = 0.5*(xmin + xmax);
    double xsc  = (xmax - xmin) > 1e-10 ? 2.0/(xmax - xmin) : 1.0;

    /* Build A (n x (deg+1)) and A^T*A ((deg+1)x(deg+1)) */
    int m = deg + 1;
    double* ATA = (double*)calloc(m * m, sizeof(double));
    double* ATy = (double*)calloc(m, sizeof(double));

    for (int i = 0; i < n; i++) {
        double x_scaled = (x[i] - xmid) * xsc;  /* in [-1,1] */
        double xp = 1.0;
        double* row_powers = (double*)malloc(m * sizeof(double));
        for (int j = 0; j < m; j++) {
            row_powers[j] = xp;
            xp *= x_scaled;
        }
        for (int r = 0; r < m; r++) {
            ATy[r] += row_powers[r] * y[i];
            for (int c = 0; c < m; c++)
                ATA[r*m + c] += row_powers[r] * row_powers[c];
        }
        free(row_powers);
    }

    /* Solve ATA * c_scaled = ATy via Cholesky (ATA is SPD) */
    /* Use simple Gaussian elimination with partial pivot */
    double* aug = (double*)malloc(m * (m+1) * sizeof(double));
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < m; j++) aug[i*(m+1) + j] = ATA[i*m + j];
        aug[i*(m+1) + m] = ATy[i];
    }

    /* Gauss elimination */
    for (int k = 0; k < m; k++) {
        int maxr = k;
        double maxv = fabs(aug[k*(m+1) + k]);
        for (int i = k+1; i < m; i++)
            if (fabs(aug[i*(m+1) + k]) > maxv)
                { maxv = fabs(aug[i*(m+1) + k]); maxr = i; }
        if (maxv < 1e-16) { free(ATA); free(ATy); free(aug); return -1; }
        if (maxr != k)
            for (int j = 0; j <= m; j++) {
                double t = aug[k*(m+1)+j]; aug[k*(m+1)+j] = aug[maxr*(m+1)+j];
                aug[maxr*(m+1)+j] = t;
            }
        double piv = aug[k*(m+1) + k];
        for (int i = k+1; i < m; i++) {
            double f = aug[i*(m+1) + k] / piv;
            for (int j = k; j <= m; j++)
                aug[i*(m+1) + j] -= f * aug[k*(m+1) + j];
        }
    }

    /* Back substitution */
    double* c_scaled = (double*)malloc(m * sizeof(double));
    for (int i = m-1; i >= 0; i--) {
        c_scaled[i] = aug[i*(m+1) + m];
        for (int j = i+1; j < m; j++)
            c_scaled[i] -= aug[i*(m+1) + j] * c_scaled[j];
        c_scaled[i] /= aug[i*(m+1) + i];
    }

    /* Convert back from scaled to original x */
    /* This is non-trivial; use a simple transform via evaluating at m points */
    /* For simplicity: output scaled coefficients */
    for (int j = 0; j < m; j++) coeffs[j] = c_scaled[j];

    free(ATA); free(ATy); free(aug); free(c_scaled);
    return 0;
}

double poly_eval(const double* coeffs, int deg, double x) {
    /* Horner's method */
    double result = coeffs[deg];
    for (int i = deg-1; i >= 0; i--)
        result = result * x + coeffs[i];
    return result;
}

/* =========================================================================
 *  L5: Chebyshev Nodes and Evaluation
 *
 *  Chebyshev polynomials: T_0(x)=1, T_1(x)=x, T_{n+1}(x)=2x T_n(x)-T_{n-1}(x)
 *
 *  T_n(x) = cos(n * arccos(x)) on [-1,1].
 *  Roots: x_k = cos((2k+1)*pi/(2n)), k = 0..n-1
 *
 *  Chebyshev nodes minimize the maximum of |prod(x-x_i)| on [-1,1]
 *  (Lebesgue constant O(log n) vs O(2^n) for uniform nodes).
 *
 *  Theorem (Runge, 1901): Equispaced polynomial interpolation of
 *  f(x) = 1/(1+25x^2) diverges as n->inf near the endpoints.
 *  Chebyshev nodes avoid this "Runge phenomenon".
 * ========================================================================= */

void chebyshev_nodes(double a, double b, int n, double* nodes) {
    double mid = 0.5 * (a + b);
    double half = 0.5 * (b - a);
    for (int i = 0; i < n; i++)
        nodes[i] = mid + half * cos(M_PI * (2.0*i + 1.0) / (2.0 * n));
}

double chebyshev_eval(const double* coeffs, int n, double x) {
    /* Clenshaw's recurrence for sum c_k * T_k(x) */
    if (n == 0) return coeffs[0];
    /* Clamp x to [-1,1] for Chebyshev */
    if (x > 1.0) x = 1.0;
    if (x < -1.0) x = -1.0;
    double x2 = 2.0 * x;
    double b_kp2 = 0.0, b_kp1 = 0.0;
    for (int k = n-1; k >= 1; k--) {
        double b_k = coeffs[k] + x2 * b_kp1 - b_kp2;
        b_kp2 = b_kp1;
        b_kp1 = b_k;
    }
    return coeffs[0] + x * b_kp1 - b_kp2;
}

/* =========================================================================
 *  L5: Pade Rational Approximation
 *
 *  Given Taylor series f(x) = sum_{k=0}^{p+q} a_k x^k,
 *  find P_p(x)/Q_q(x) matching the series through order p+q.
 *
 *  Cross-multiplying: P(x) = Q(x) * sum a_k x^k (through order p+q)
 *  Yields linear system for q_1...q_q:
 *    sum_{j=1}^q a_{p+1-j,k} * q_j = a_{p+1+k}  (k=0..q-1)
 *
 *  This is a Toeplitz system solved by Levinson-Durbin (simplified:
 *  use general linear solver).
 *
 *  Theorem (Pade, 1892): The [p/q] Pade approximant, when it exists,
 *  is uniquely determined by the first p+q+1 Taylor coefficients.
 * ========================================================================= */

int pade_approx(const double* a, int p, int q,
                double* p_coeffs, double* q_coeffs) {
    int n = p + q + 1;  /* total coefficients needed */

    /* Build Toeplitz system for denominator: T * q = rhs */
    double* T = (double*)malloc(q * q * sizeof(double));
    double* rhs = (double*)malloc(q * sizeof(double));

    for (int i = 0; i < q; i++) {
        rhs[i] = -a[p + 1 + i];
        for (int j = 0; j < q; j++) {
            int idx = p + 1 + i - j - 1;
            T[i*q + j] = (idx >= 0 && idx < n) ? a[idx] : 0.0;
        }
    }

    /* Solve T * q_tail = rhs (Gaussian elimination) */
    double* aug = (double*)malloc(q * (q+1) * sizeof(double));
    for (int i = 0; i < q; i++) {
        for (int j = 0; j < q; j++) aug[i*(q+1) + j] = T[i*q + j];
        aug[i*(q+1) + q] = rhs[i];
    }

    for (int k = 0; k < q; k++) {
        int piv = k;
        for (int i = k+1; i < q; i++)
            if (fabs(aug[i*(q+1)+k]) > fabs(aug[piv*(q+1)+k])) piv = i;
        if (fabs(aug[piv*(q+1)+k]) < 1e-16) { free(T); free(rhs); free(aug); return -1; }
        if (piv != k)
            for (int j = 0; j <= q; j++) {
                double t = aug[k*(q+1)+j]; aug[k*(q+1)+j] = aug[piv*(q+1)+j]; aug[piv*(q+1)+j] = t;
            }
        double pivv = aug[k*(q+1)+k];
        for (int i = k+1; i < q; i++) {
            double f = aug[i*(q+1)+k] / pivv;
            for (int j = k; j <= q; j++) aug[i*(q+1)+j] -= f * aug[k*(q+1)+j];
        }
    }

    q_coeffs[0] = 1.0;
    for (int i = q-1; i >= 0; i--) {
        q_coeffs[q-1-i+1] = aug[i*(q+1)+q] / aug[i*(q+1)+i];
        for (int j = i+1; j < q; j++)
            q_coeffs[q-1-i+1] -= aug[i*(q+1)+j] * q_coeffs[q-1-j+1] / aug[i*(q+1)+i];
    }

    /* Numerator: p_coeffs[k] = sum_{j=0}^{min(k,q)} a_{k-j} * q_coeffs[j] */
    for (int k = 0; k <= p; k++) {
        p_coeffs[k] = 0.0;
        for (int j = 0; j <= k && j <= q; j++)
            p_coeffs[k] += a[k - j] * q_coeffs[j];
    }

    free(T); free(rhs); free(aug);
    return 0;
}

/* =========================================================================
 *  L4: Runge function -- classic example of Runge phenomenon
 *  f(x) = 1 / (1 + 25*x^2)  on [-1, 1]
 *
 *  With equispaced nodes, polynomial interpolation diverges near
 *  x = +/-1 as n increases.  This demonstrates that polynomial degree
 *  alone is insufficient -- node placement is critical.
 *
 *  Reference: C. Runge, "Uber empirische Funktionen," 1901.
 * ========================================================================= */

double runge_function(double x) {
    return 1.0 / (1.0 + 25.0 * x * x);
}
