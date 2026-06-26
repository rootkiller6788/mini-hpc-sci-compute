#ifndef OPT_ROOT_H
#define OPT_ROOT_H

double bisection(double (*f)(double), double a, double b,
                 double tol, int max_iter);

double newton_raphson(double (*f)(double), double (*df)(double),
                      double x0, double tol, int max_iter);

double secant(double (*f)(double), double x0, double x1,
              double tol, int max_iter);

void gradient_descent(double (*f)(const double*),
                      void (*grad)(const double*, double*),
                      int dim, double* x, double lr,
                      int max_iter, double tol);

void gradient_descent_nesterov(double (*f)(const double*),
                               void (*grad)(const double*, double*),
                               int dim, double* x, double lr,
                               double momentum, int max_iter, double tol);

void conjugate_gradient(double (*f)(const double*),
                        void (*grad)(const double*, double*),
                        int dim, double* x, int max_iter, double tol);

void bfgs(double (*f)(const double*),
          void (*grad)(const double*, double*),
          int dim, double* x, int max_iter, double tol);

void nelder_mead(double (*f)(const double*), int dim, double* x,
                 double step, double tol, int max_iter);

typedef struct { int m, n; double* a; double* b; double* c; double* x; } LPProblem;
int simplex_method(LPProblem* lp, int max_iter);

void lagrange_multiplier(double (*f)(const double*),
                         void (*eq_constraints)(const double*, double*),
                         int dim, int m, double* x,
                         double* lambda, double lr, int max_iter);

double penalty_method(double (*f)(const double*),
                      void (*ineq_constraints)(const double*, double*),
                      int dim, int p, double* x,
                      double rho_start, double beta,
                      double tol, int max_iter);

double barrier_method(double (*f)(const double*),
                      void (*ineq_constraints)(const double*, double*),
                      int dim, int p, double* x,
                      double mu_start, double tol, int max_iter);

int  is_zero(double x, double tol);

#endif
