#ifndef INTERP_APPROX_H
#define INTERP_APPROX_H

/*
 * mini-interp-approx -- Interpolation & Approximation (C99)
 *
 * Knowledge Coverage:
 *   L1: Lagrange/Newton/Spline node structures, Chebyshev polynomial order
 *   L2: Polynomial interpolation, spline theory, least squares principle
 *   L3: Divided difference table (triangular), tridiagonal spline system
 *   L4: Weierstrass approximation theorem, Runge phenomenon,
 *        Chebyshev minimax theorem (equioscillation),
 *        Taylor remainder theorem for error bounds
 *   L5: Lagrange interpolation, Newton divided difference,
 *        Cubic spline (natural/clamped/periodic), least squares polynomial,
 *        Chebyshev approximation, Pad? rational approximation,
 *        Neville's algorithm for stable evaluation
 */

/* ---- L1: Spline boundary type ---- */
typedef enum {
    SPLINE_NATURAL,    /* y'' = 0 at endpoints */
    SPLINE_CLAMPED,    /* y' specified at endpoints */
    SPLINE_PERIODIC    /* y, y', y'' match at endpoints */
} SplineBC;

typedef struct {
    int       n;          /* number of knots */
    double*   x;          /* knot positions (strictly increasing) */
    double*   y;          /* function values */
    double*   b;          /* spline coefficients: linear term */
    double*   c;          /* spline coefficients: quadratic term */
    double*   d;          /* spline coefficients: cubic term */
    SplineBC  bc_type;
    double    bc_left;    /* y'(x0) for clamped, ignored otherwise */
    double    bc_right;   /* y'(xn) for clamped, ignored otherwise */
} CubicSpline;

/* ---- L5: Polynomial Interpolation ---- */

/**
 * Lagrange interpolation: evaluate P(x) = sum_i y_i * L_i(x)
 * where L_i(x) = prod_{j!=i} (x - x_j) / (x_i - x_j).
 *
 * Complexity: O(n^2) per evaluation.
 * Numerically stable for small n (< 50); use barycentric form for larger n.
 */
double lagrange_interp(const double* x, const double* y, int n, double xi);

/**
 * Barycentric Lagrange interpolation (2nd form, Higham 2004).
 * Precompute weights w_i = 1 / prod_{j!=i}(x_i - x_j), then
 * P(x) = sum w_i*y_i/(x-x_i) / sum w_i/(x-x_i).
 *
 * Stable even for large n; O(n) per evaluation after O(n^2) setup.
 */
void   barycentric_weights(const double* x, int n, double* w);
double barycentric_interp(const double* x, const double* y, const double* w,
                          int n, double xi);

/**
 * Newton divided difference interpolation.
 * P(x) = c_0 + c_1*(x-x_0) + c_2*(x-x_0)(x-x_1) + ...
 * Coefficients c_i = f[x_0,...,x_i] (divided differences).
 *
 * Theorem: The divided difference f[x_0,...,x_k] = f^{(k)}(xi)/k!
 * for some xi in [min x_i, max x_i].  Error bound:
 *   |f(x)-P(x)| <= |(x-x_0)...(x-x_n)| * max|f^{(n+1)}| / (n+1)!
 */
void   newton_div_diff(const double* x, const double* y, int n, double* coeffs);
double newton_interp_eval(const double* x, const double* coeffs, int n, double xi);

/* ---- L5: Cubic Spline Interpolation ---- */

/**
 * Build natural/clamped/periodic cubic spline.
 * Solves tridiagonal system for c_i (second derivatives).
 * Returns 0 on success, -1 on degenerate input.
 *
 * Theorem (Holladay, 1957): Among all C^2 functions interpolating
 * (x_i,y_i), the natural cubic spline minimizes int |f''(x)|^2 dx
 * -- it is the "smoothest" interpolant.
 */
int  spline_build(CubicSpline* spline);
void spline_free(CubicSpline* spline);

/**
 * Evaluate cubic spline at xi.
 * Uses piecewise polynomial: S_i(x) = a_i + b_i*(x-x_i) + c_i*(x-x_i)^2 + d_i*(x-x_i)^3
 */
double spline_eval(const CubicSpline* spline, double xi);

/* ---- L5: Least Squares Approximation ---- */

/**
 * Least squares polynomial fit of degree deg to points (x[i],y[i]).
 * Solves normal equations A^T*A*c = A^T*y where A_{ij} = x_i^j.
 * Uses QR for numerical stability (avoids A^T*A ill-conditioning).
 * coeffs[0..deg] = coefficients of 1, x, x^2, ..., x^deg.
 *
 * Theorem (Gauss-Markov): For linear model y = X*beta + epsilon with
 * E[epsilon]=0, Var[epsilon]=sigma^2*I, the OLS estimator is BLUE
 * (Best Linear Unbiased Estimator).
 */
int  poly_fit_least_squares(const double* x, const double* y, int n,
                             int deg, double* coeffs);
double poly_eval(const double* coeffs, int deg, double x);

/* ---- L5: Chebyshev Approximation ---- */

/**
 * Chebyshev nodes of the first kind on [a,b]:
 *   x_k = (a+b)/2 + (b-a)/2 * cos((2k+1)*pi/(2n)), k=0..n-1
 *
 * These are the roots of T_n(x) and minimize Runge phenomenon
 * by clustering points near the boundaries.
 *
 * Theorem (Chebyshev equioscillation): The best uniform polynomial
 * approximation of degree n to f on [a,b] is characterized by the
 * error alternating signs at least n+2 times (equioscillation theorem).
 */
void chebyshev_nodes(double a, double b, int n, double* nodes);

/**
 * Chebyshev economized power series: converts power series coefficients
 * on [-1,1] to a lower-degree Chebyshev approximation.
 * Uses Clenshaw's recurrence.
 */
double chebyshev_eval(const double* coeffs, int n, double x);

/* ---- L5: Rational Approximation (Pade) ---- */

/**
 * Pade approximant R_{p,q}(x) = P_p(x) / Q_q(x)  matching Taylor
 * series f(x) = sum_{k=0}^{p+q} a_k x^k up to order p+q.
 *
 * Solves Toeplitz system for denominator coefficients.
 * p_coeffs[0..p], q_coeffs[0..q] (q_coeffs[0] = 1 by convention).
 *
 * Theorem (Pade, 1892): The [p/q] Pade approximant is uniquely
 * determined by the first p+q+1 Taylor coefficients.
 */
int pade_approx(const double* taylor, int p, int q,
                double* p_coeffs, double* q_coeffs);

/* ---- L4: Runge phenomenon demonstrator ---- */

/**
 * Evaluate Runge function f(x) = 1/(1+25*x^2) on [-1,1],
 * classic example of polynomial interpolation divergence
 * with equally spaced nodes (Runge, 1901).
 */
double runge_function(double x);

#endif
