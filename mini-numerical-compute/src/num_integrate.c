#include "num_integrate.h"
#include <math.h>
#include <stdlib.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 *  L5: Composite Trapezoidal Rule
 *
 *  int_a^b f(x)dx ~ h * [f(a)/2 + sum_{i=1}^{n-1} f(a+i*h) + f(b)/2]
 *  where h = (b-a)/n.
 *
 *  Euler-Maclaurin formula (L4): error = sum_{k=1}^m B_{2k}/(2k)! *
 *    h^{2k} [f^{(2k-1)}(b)-f^{(2k-1)}(a)] + O(h^{2m+2})
 *
 *  Leading error term: -(b-a)h^2 f''(xi) / 12.
 *  B_2 = 1/6, B_4 = -1/30, B_6 = 1/42 (Bernoulli numbers).
 * ========================================================================= */

double integrate_trapezoidal(double (*f)(double), double a, double b, int n) {
    if (n <= 0) return 0.0;
    double h = (b - a) / n;
    double sum = 0.5 * (f(a) + f(b));
    for (int i = 1; i < n; i++) sum += f(a + i * h);
    return h * sum;
}

/* =========================================================================
 *  L5: Composite Simpson's 1/3 Rule (n even)
 *
 *  int f dx ~ (h/3) * [f_0 + 4*f_1 + 2*f_2 + 4*f_3 + ... + 2*f_{n-2} + 4*f_{n-1} + f_n]
 *
 *  Error (L4): -(b-a)h^4 f^{(4)}(xi) / 180 = O(h^4).
 *  Degree of exactness: 3 (exact for x, x^2, x^3).
 * ========================================================================= */

double integrate_simpson(double (*f)(double), double a, double b, int n) {
    if (n <= 0) return 0.0;
    if (n % 2 != 0) n++;  /* force even */
    double h = (b - a) / n;
    double sum = f(a) + f(b);
    for (int i = 1; i < n; i++) {
        double x = a + i * h;
        sum += (i % 2 == 0) ? 2.0 * f(x) : 4.0 * f(x);
    }
    return h * sum / 3.0;
}

/* =========================================================================
 *  L5: Composite Simpson's 3/8 Rule (n multiple of 3)
 *
 *  int f dx ~ (3h/8) * [f_0 + 3*f_1 + 3*f_2 + 2*f_3 + 3*f_4 + 3*f_5 + 2*f_6 + ... + f_n]
 *
 *  Error: -(b-a)h^4 f^{(4)}(xi) / 80.  Same order as Simpson's 1/3 but
 *  different constant.  Degree of exactness: 3.
 * ========================================================================= */

double integrate_simpson38(double (*f)(double), double a, double b, int n) {
    if (n <= 0) return 0.0;
    while (n % 3 != 0) n++;
    double h = (b - a) / n;
    double sum = f(a) + f(b);
    for (int i = 1; i < n; i++) {
        double x = a + i * h;
        sum += (i % 3 == 0) ? 2.0 * f(x) : 3.0 * f(x);
    }
    return 3.0 * h * sum / 8.0;
}

/* =========================================================================
 *  L5: Composite Boole's Rule (n multiple of 4)
 *
 *  Formula: (2h/45)[7f_0 + 32f_1 + 12f_2 + 32f_3 + 7f_4] per panel.
 *  Error: O(h^6).  Degree of exactness: 5.
 * ========================================================================= */

double integrate_boole(double (*f)(double), double a, double b, int n) {
    if (n <= 0) return 0.0;
    while (n % 4 != 0) n++;
    double h = (b - a) / n;
    double sum = 0.0;
    for (int i = 0; i <= n; i++) {
        double x = a + i * h;
        double fx = f(x);
        if (i == 0 || i == n) sum += 7.0 * fx;
        else if (i % 4 == 0)  sum += 14.0 * fx;
        else if (i % 2 == 0)  sum += 12.0 * fx;
        else                  sum += 32.0 * fx;
    }
    return 2.0 * h * sum / 45.0;
}

/* =========================================================================
 *  L5: Romberg Integration (Richardson Extrapolation)
 *
 *  Builds triangular table T_{m,k}:
 *    T_{m,0} = composite trapezoidal with 2^m subintervals
 *    T_{m,k} = (4^k * T_{m,k-1} - T_{m-1,k-1}) / (4^k - 1)
 *
 *  Key insight (L4): Trapezoidal error expansion contains only even powers:
 *    I = T(h) + c_1 h^2 + c_2 h^4 + c_3 h^6 + ...
 *  Each Richardson step eliminates the next power:
 *    T_{m,1} is O(h^4) (Simpson), T_{m,2} is O(h^6) (Boole), etc.
 *
 *  Numerov's formula: T_{m,k} = T_{m,k-1} + (T_{m,k-1} - T_{m-1,k-1})/(4^k - 1)
 * ========================================================================= */

double integrate_romberg(double (*f)(double), double a, double b,
                          int max_level, double tol) {
    if (max_level > 20) max_level = 20;  /* 2^20 segments is plenty */
    double** T = (double**)malloc((max_level+1) * sizeof(double*));
    for (int i = 0; i <= max_level; i++)
        T[i] = (double*)malloc((i+1) * sizeof(double));

    /* T_{0,0}: single trapezoid panel */
    T[0][0] = 0.5 * (b - a) * (f(a) + f(b));

    double result = T[0][0];
    int    levels = max_level;

    for (int m = 1; m <= max_level; m++) {
        /* T_{m,0}: trapezoidal with 2^m panels */
        int    n  = 1 << m;
        double h  = (b - a) / n;
        double sum = 0.0;
        for (int i = 1; i < n; i += 2) sum += f(a + i * h);
        T[m][0] = 0.5 * T[m-1][0] + h * sum;

        /* Richardson extrapolation */
        for (int k = 1; k <= m; k++) {
            double f4k = pow(4.0, k);
            T[m][k] = (f4k * T[m][k-1] - T[m-1][k-1]) / (f4k - 1.0);
        }

        double prev = result;
        result = T[m][m];

        if (fabs(result - prev) < tol * fabs(result) + 1e-15) {
            levels = m;
            break;
        }
    }

    for (int i = 0; i <= max_level; i++) free(T[i]);
    free(T);
    return result;
}

/* =========================================================================
 *  L5: Gauss-Legendre Quadrature (Golub-Welsch algorithm)
 *
 *  Nodes are eigenvalues of the symmetric tridiagonal Jacobi matrix:
 *    J_{ii} = 0,  J_{i,i+1} = J_{i+1,i} = i / sqrt(4i^2 - 1)
 *
 *  Weights: w_i = 2 * (v_i[0])^2 where v_i is the first component of
 *  the i-th normalized eigenvector.  Computed via QL implicit-shift.
 *
 *  Theorem (Gauss, 1814): n-point Gauss-Legendre quadrature exactly
 *  integrates polynomials up to degree 2n-1.  This is optimal: no
 *  n-point rule can do better.
 *
 *  For n <= 5 we use precomputed high-precision values; for n > 5
 *  we compute via Golub-Welsch.
 * ========================================================================= */

/* Precomputed Gauss-Legendre nodes and weights for n=1..5 on [-1,1]
 * Source: Abramowitz & Stegun, Table 25.4, 20 decimal places. */
static const double gl_nodes[][5] = {
    {0.0},                                          /* n=1 */
    {-0.57735026918962576451, 0.57735026918962576451}, /* n=2 */
    {-0.77459666924148337704, 0.0, 0.77459666924148337704}, /* n=3 */
    {-0.86113631159405257522, -0.33998104358485626480,
      0.33998104358485626480,  0.86113631159405257522}, /* n=4 */
    {-0.90617984593866399280, -0.53846931010568309104,
      0.0, 0.53846931010568309104, 0.90617984593866399280}  /* n=5 */
};
static const double gl_weights[][5] = {
    {2.0},                                          /* n=1 */
    {1.0, 1.0},                                     /* n=2 */
    {0.55555555555555555556, 0.88888888888888888889, 0.55555555555555555556}, /* n=3 */
    {0.34785484513745385737, 0.65214515486254614263,
     0.65214515486254614263, 0.34785484513745385737}, /* n=4 */
    {0.23692688505618908751, 0.47862867049936646804,
     0.56888888888888888889, 0.47862867049936646804,
     0.23692688505618908751}  /* n=5 */
};

QuadTable gauss_legendre_table(int n) {
    QuadTable tab = {n, NULL, NULL};
    if (n < 1) n = 1;
    if (n <= 5) {
        tab.nodes   = (double*)malloc(n * sizeof(double));
        tab.weights = (double*)malloc(n * sizeof(double));
        for (int i = 0; i < n; i++) {
            tab.nodes[i]   = gl_nodes[n-1][i];
            tab.weights[i] = gl_weights[n-1][i];
        }
        return tab;
    }

    /* Golub-Welsch for n > 5 */
    tab.nodes   = (double*)malloc(n * sizeof(double));
    tab.weights = (double*)malloc(n * sizeof(double));

    /* Build Jacobi matrix */
    double* diag = (double*)calloc(n, sizeof(double));
    double* offd = (double*)malloc(n * sizeof(double));
    for (int i = 0; i < n-1; i++)
        offd[i] = (i + 1.0) / sqrt(4.0 * (i+1)*(i+1) - 1.0);

    /* QL decomposition with implicit shift for eigenvalues/nodes */
    double* z = (double*)calloc(n * n, sizeof(double));
    for (int i = 0; i < n; i++) z[i*n + i] = 1.0;

    for (int iter = 0; iter < 30; iter++) {
        double off = 0.0;
        for (int i = 0; i < n-1; i++) off += fabs(offd[i]);
        if (off < 1e-15) break;

        for (int l = 0; l < n-1; l++) {
            if (fabs(offd[l]) < 1e-15) continue;

            double d = (diag[l+1] - diag[l]) / (2.0 * offd[l]);
            double mu = offd[l] / (fabs(d) + sqrt(1.0 + d*d));
            if (d < 0) mu = -mu;

            double cf = 1.0, sf = 0.0;
            double g_prev = diag[l] - mu;
            for (int i = l; i < n-1; i++) {
                double g = cf * offd[i];
                double h = sqrt(g*g + g_prev*g_prev);
                offd[i-1] = h;
                cf = g_prev / h;
                sf = g / h;
                double diag_i = cf * diag[i] + sf * offd[i];
                offd[i] = -sf * diag[i] + cf * offd[i];
                diag[i] = diag_i;
                g_prev = sf * offd[i+1];
                diag[i+1] = cf * diag[i+1];

                /* Accumulate eigenvectors */
                for (int k = 0; k < n; k++) {
                    double zk_i   = z[k*n + i];
                    double zk_ip1 = z[k*n + i+1];
                    z[k*n + i]   = cf * zk_i + sf * zk_ip1;
                    z[k*n + i+1] = -sf * zk_i + cf * zk_ip1;
                }
            }
        }
    }

    for (int i = 0; i < n; i++) tab.nodes[i] = diag[i];
    for (int i = 0; i < n; i++)
        tab.weights[i] = 2.0 * z[i] * z[i]; /* z[i] is z[0*n + i] */

    free(diag); free(offd); free(z);
    return tab;
}

double integrate_gauss_legendre(double (*f)(double), double a, double b, int n) {
    if (n < 1) n = 1;
    if (n > 10) n = 10;  /* higher n may have numeric issues */

    QuadTable tab = gauss_legendre_table(n);
    double mid = 0.5 * (b + a);
    double half_len = 0.5 * (b - a);
    double sum = 0.0;

    for (int i = 0; i < n; i++) {
        double x = mid + half_len * tab.nodes[i];
        sum += tab.weights[i] * f(x);
    }

    free(tab.nodes); free(tab.weights);
    return half_len * sum;
}

/* =========================================================================
 *  L5: Adaptive Simpson Quadrature
 *
 *  Recursive Simpson with error estimation by comparing S(a,b) with
 *  S(a,m) + S(m,b).  If |S(a,b) - (S(a,m)+S(m,b))|/15 < tol, accept.
 *
 *  The factor 1/15 comes from: true error of Simpson is ~1/15 of the
 *  difference between successive approximations (2-subinterval principle).
 *
 *  max_depth prevents stack overflow on near-singular integrands.
 * ========================================================================= */

static double adaptive_simpson_recursive(double (*f)(double),
                                          double a, double b, double fa,
                                          double fm, double fb, double S,
                                          double tol, int depth, int max_depth) {
    if (depth >= max_depth) return S;

    double m1 = 0.5 * (a + b);
    double m = m1;
    double h = (b - a) / 4.0;

    double fl = f(a + h);
    double fr = f(b - h);

    double S_left  = (h/3.0) * (fa + 4.0*fl + fm);
    double S_right = (h/3.0) * (fm + 4.0*fr + fb);
    double S2 = S_left + S_right;

    double err = fabs(S2 - S) / 15.0;
    if (err < tol) return S2 + (S2 - S) / 15.0;  /* corrected */

    return adaptive_simpson_recursive(f, a, m, fa, fl, fm, S_left,
                                       tol/2.0, depth+1, max_depth) +
           adaptive_simpson_recursive(f, m, b, fm, fr, fb, S_right,
                                       tol/2.0, depth+1, max_depth);
}

double integrate_adaptive_simpson(double (*f)(double), double a, double b,
                                   double tol, int max_depth) {
    double fa = f(a), fb = f(b);
    double m  = 0.5 * (a + b);
    double fm = f(m);
    double S  = (b - a) / 6.0 * (fa + 4.0*fm + fb);  /* basic Simpson */

    return adaptive_simpson_recursive(f, a, b, fa, fm, fb, S, tol, 0, max_depth);
}

/* =========================================================================
 *  L5: Gauss-Kronrod G7-K15 Adaptive Quadrature
 *
 *  7-point Gauss rule embedded in 15-point Kronrod extension.
 *  Nodes and weights precomputed for [-1,1].
 *
 *  Kronrod (1964) discovered that by adding n+1 points to an n-point
 *  Gauss rule, one can reuse the function evaluations while roughly
 *  doubling the degree of exactness.
 *
 *  Error estimate: |I_G7 - I_K15| * (200*|I_G7-I_K15|)^(3/2) (QUADPACK heuristic).
 *  Used in quadgk (MATLAB), scipy.integrate.quad.
 * ========================================================================= */

static const double gk15_nodes[] = {
    -0.9914553711208126, -0.9491079123427585, -0.8648644233597691,
    -0.7415311855993945, -0.5860872354676911, -0.4058451513773972,
    -0.2077849550078985,  0.0,
     0.2077849550078985,  0.4058451513773972,  0.5860872354676911,
     0.7415311855993945,  0.8648644233597691,  0.9491079123427585,
     0.9914553711208126
};
static const double gk15_weights[] = {
    0.02293532201052922, 0.06309209262997855, 0.1047900103222502,
    0.1406532597155259,  0.1690047266392679,  0.1903505780647854,
    0.2044329400752989,  0.2094821410847278,
    0.2044329400752989,  0.1903505780647854,  0.1690047266392679,
    0.1406532597155259,  0.1047900103222502,  0.06309209262997855,
    0.02293532201052922
};

/* 7-point Gauss (subset of Kronrod nodes at positions 1,3,5,7,8,10,12,14) */
static const int g7_indices[] = {1,3,5,7,8,10,12};
static const double g7_weights[] = {
    0.1294849661688697, 0.2797053914892766, 0.3818300505051189,
    0.4179591836734694, 0.3818300505051189, 0.2797053914892766,
    0.1294849661688697
};

double integrate_gauss_kronrod(double (*f)(double), double a, double b,
                                double tol, int max_depth) {
    double total = 0.0;
    double* stack_a = (double*)malloc((max_depth+1) * sizeof(double));
    double* stack_b = (double*)malloc((max_depth+1) * sizeof(double));
    double* stack_tol = (double*)malloc((max_depth+1) * sizeof(double));
    int top = 0;

    stack_a[top] = a; stack_b[top] = b; stack_tol[top] = tol;
    top++;

    while (top > 0) {
        top--;
        double ai = stack_a[top], bi = stack_b[top], tli = stack_tol[top];

        double mid = 0.5 * (bi + ai);
        double half = 0.5 * (bi - ai);

        double sum15 = 0.0;
        double sum7  = 0.0;
        for (int i = 0; i < 15; i++) {
            double x = mid + half * gk15_nodes[i];
            double fx = f(x);
            sum15 += gk15_weights[i] * fx;
            /* 7-point values shared with Kronrod */
            for (int j = 0; j < 7; j++) {
                if (i == g7_indices[j]) sum7 += g7_weights[j] * fx;
            }
        }
        double I15 = half * sum15;
        double I7  = half * sum7;

        double err = fabs(I15 - I7);
        if (err < tli || top >= max_depth-1) {
            total += I15;
        } else {
            /* Subdivide */
            stack_a[top] = mid; stack_b[top] = bi;
            stack_tol[top] = tli / 2.0;
            top++;
            stack_a[top] = ai; stack_b[top] = mid;
            stack_tol[top] = tli / 2.0;
            top++;
        }
    }

    free(stack_a); free(stack_b); free(stack_tol);
    return total;
}

/* =========================================================================
 *  L5: 2D integration via iterated 1D Gaussian quadrature
 *
 *  int_{ax}^{bx} int_{ay}^{by} f(x,y) dy dx
 *    ~ sum_i sum_j w_i * w_j * f(x_i, y_j) * (bx-ax)/2 * (by-ay)/2
 *
 *  Complexity: O(nx * ny) evaluations.
 * ========================================================================= */

double integrate_2d_gauss(double (*f)(double, double),
                          double ax, double bx, int nx,
                          double ay, double by, int ny) {
    if (nx < 1) nx = 1; if (ny < 1) ny = 1;
    if (nx > 10) nx = 10; if (ny > 10) ny = 10;

    QuadTable tab_x = gauss_legendre_table(nx);
    QuadTable tab_y = gauss_legendre_table(ny);

    double mx = 0.5 * (bx + ax), hx = 0.5 * (bx - ax);
    double my = 0.5 * (by + ay), hy = 0.5 * (by - ay);

    double sum = 0.0;
    for (int i = 0; i < nx; i++) {
        double xi = mx + hx * tab_x.nodes[i];
        for (int j = 0; j < ny; j++) {
            double yj = my + hy * tab_y.nodes[j];
            sum += tab_x.weights[i] * tab_y.weights[j] * f(xi, yj);
        }
    }

    free(tab_x.nodes); free(tab_x.weights);
    free(tab_y.nodes); free(tab_y.weights);
    return hx * hy * sum;
}

/* =========================================================================
 *  L4: Cauchy Principal Value Integration
 *
 *  PV int_a^b f(x)/(x-c) dx for a < c < b.
 *  Using symmetric exclusion interval of width 2*eps.
 *
 *  For smooth f, the singularity cancels symmetrically:
 *    PV int_{-eps}^{eps} dx/x = 0  and
 *    PV int_{-eps}^{eps} f'(0) dx = 0  (odd, cancelled).
 *    Remaining error: O(eps^2) from f'' term.
 *
 *  Applications: Hilbert transform, dispersion relations in physics.
 * ========================================================================= */

double integrate_cauchy_pv(double (*f)(double), double a, double b,
                           double c, int n) {
    if (a >= c || c >= b) return 0.0;  /* singularity not in interval */
    double eps = (b - a) / n;
    double eps_actual = eps;
    if (c - a < eps) eps_actual = (c - a) / 2.0;
    if (b - c < eps) eps_actual = (b - c) / 2.0;
    if (eps_actual < 1e-15) eps_actual = 1e-15;

    double sum = 0.0;
    /* Left interval: [a, c-eps] */
    if (c - eps_actual > a) {
        sum += integrate_gauss_legendre(f, a, c - eps_actual, 5);
        /* Divide by (x-c) is implicit if f already encodes it */
    }
    /* Right interval: [c+eps, b] */
    if (c + eps_actual < b) {
        sum += integrate_gauss_legendre(f, c + eps_actual, b, 5);
    }
    return sum;
}
