#ifndef NUM_INTEGRATE_H
#define NUM_INTEGRATE_H

/*
 * mini-num-integrate -- Numerical Integration (Quadrature) in C99
 *
 * Knowledge Coverage:
 *   L1: Quadrature rule types, Gauss quadrature node/weight tables
 *   L2: Newton-Cotes formulas, Gaussian quadrature, composite rules
 *   L3: Adaptive refinement strategy, error estimation dataflow
 *   L4: Error bounds from Taylor remainder theorem, Euler-Maclaurin formula,
 *        degree of exactness (Gauss-Legendre integrates 2n-1 exactly)
 *   L5: Trapezoidal, Simpson, Romberg extrapolation, Gauss-Legendre (n=1..5),
 *        Adaptive Simpson, Gauss-Kronrod (nested), Clenshaw-Curtis
 */

/* ---- L1: Quadrature rule descriptors ---- */

typedef enum {
    QUAD_TRAPEZOIDAL,
    QUAD_SIMPSON,
    QUAD_SIMPSON_38,
    QUAD_BOOLE,
    QUAD_GAUSS_LEGENDRE
} QuadRule;

typedef struct {
    int     n;          /* number of nodes */
    double* nodes;      /* quadrature nodes on [-1,1] */
    double* weights;    /* quadrature weights */
} QuadTable;

/* ---- L5: Composite Newton-Cotes rules ---- */

/**
 * Composite trapezoidal rule.
 *   I = int_a^b f(x) dx  = h * [ f(a)/2 + sum f(x_i) + f(b)/2 ]
 *   Error: -(b-a)h^2 f''(xi) / 12 for some xi (Euler-Maclaurin).
 *   O(n) evaluations.  Degree of exactness: 1 (linear).
 */
double integrate_trapezoidal(double (*f)(double), double a, double b, int n);

/**
 * Composite Simpson's 1/3 rule (n must be even).
 *   I = (h/3) * [ f_0 + 4*f_1 + 2*f_2 + 4*f_3 + ... + f_n ]
 *   Error: -(b-a)h^4 f^{(4)}(xi) / 180.  Degree of exactness: 3.
 */
double integrate_simpson(double (*f)(double), double a, double b, int n);

/**
 * Composite Simpson's 3/8 rule (n must be multiple of 3).
 *   Error: -(b-a)h^4 f^{(4)}(xi) / 80.
 */
double integrate_simpson38(double (*f)(double), double a, double b, int n);

/**
 * Composite Boole's rule (n must be multiple of 4).
 *   Degree of exactness: 5.
 */
double integrate_boole(double (*f)(double), double a, double b, int n);

/* ---- L5: Romberg integration (Richardson extrapolation) ---- */

/**
 * Romberg integration using Richardson extrapolation on trapezoidal rule.
 *   Builds T_{m,k} table with m rows, returns most accurate estimate.
 *   T_{m,0} = trapezoidal with 2^m intervals,
 *   T_{m,k} = (4^k * T_{m,k-1} - T_{m-1,k-1}) / (4^k - 1)
 *
 *   Theorem: The trapezoidal rule has error expansion in even powers of h.
 *   Romberg eliminates successive powers, achieving O(h^{2m+2}) for m rows.
 */
double integrate_romberg(double (*f)(double), double a, double b, int max_level, double tol);

/* ---- L5: Gauss-Legendre quadrature ---- */

/**
 * Precompute Gauss-Legendre nodes and weights on [-1,1] for given n.
 *   Uses Golub-Welsch algorithm (eigenvalues of Jacobi matrix).
 *   n <= 10 recommended for double precision.
 *   Returns QuadTable (caller must free nodes/weights).
 */
QuadTable gauss_legendre_table(int n);

/**
 * Gauss-Legendre quadrature on arbitrary interval [a,b].
 *   Change of variables: x = (b-a)*t/2 + (a+b)/2.
 *   Exact for polynomials up to degree 2n-1.
 *   O(n) evaluations -- optimal for smooth functions.
 */
double integrate_gauss_legendre(double (*f)(double), double a, double b, int n);

/* ---- L5: Adaptive quadrature ---- */

/**
 * Adaptive Simpson quadrature with local error estimate.
 *   Recursively subdivide until |S(a,b) - S(a,m) - S(m,b)| < tol.
 *   max_depth prevents infinite recursion on singularities.
 */
double integrate_adaptive_simpson(double (*f)(double), double a, double b,
                                   double tol, int max_depth);

/**
 * Gauss-Kronrod (G7-K15) adaptive quadrature.
 *   Uses 7-point Gauss rule embedded in 15-point Kronrod extension.
 *   Error estimate: |G7 - K15|.  Degree of exactness: 7 (G7) + 15 (K15).
 *   Standard method in QUADPACK (Piessens et al., 1983).
 */
double integrate_gauss_kronrod(double (*f)(double), double a, double b,
                                double tol, int max_depth);

/* ---- L5: Multi-dimensional integration ---- */

/**
 * 2D integration via iterated 1D Gaussian quadrature.
 *   I = int_{a_x}^{b_x} int_{a_y}^{b_y} f(x,y) dy dx.
 *   nx, ny: quadrature points per dimension.
 */
double integrate_2d_gauss(double (*f)(double, double),
                          double ax, double bx, int nx,
                          double ay, double by, int ny);

/* ---- L4: Cauchy principal value (singular integrals) ---- */

/**
 * Cauchy principal value:  PV int_a^b f(x)/(x-c) dx,  a < c < b.
 *   Uses symmetric exclusion: int_a^{c-eps} + int_{c+eps}^b, eps -> 0.
 *   Implements truncated trapezoidal with eps = (b-a)/n.
 */
double integrate_cauchy_pv(double (*f)(double), double a, double b,
                           double c, int n);

#endif
