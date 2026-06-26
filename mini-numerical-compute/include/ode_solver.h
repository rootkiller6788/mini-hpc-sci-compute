#ifndef ODE_SOLVER_H
#define ODE_SOLVER_H

typedef struct { double t, y; } ODEState;

double ode_euler_step(double (*f)(double t, double y), double t, double y, double h);
void   ode_euler      (double (*f)(double t, double y), double t0, double y0, double h,
                       int n, double* tout, double* yout);

double ode_rk4_step(double (*f)(double t, double y), double t, double y, double h);
void   ode_rk4      (double (*f)(double t, double y), double t0, double y0, double h,
                     int n, double* tout, double* yout);

void ode_rk45(double (*f)(double t, double y), double t0, double y0,
              double* t_out, double* y_out, int n, double h0, double tol);

double verlet_step_acc(double (*a)(double t, double x), double t, double x, double v, double h);
void   verlet_leapfrog(double (*a)(double t, double x), double t0, double x0, double v0,
                       double h, int n, double* tout, double* xout, double* vout);

double implicit_euler_step(double (*f)(double t, double y),
                           double (*dfdy)(double t, double y),
                           double t, double y, double h, int max_iter, double tol);
void   implicit_euler(double (*f)(double t, double y),
                      double (*dfdy)(double t, double y),
                      double t0, double y0, double h, int n,
                      double* tout, double* yout, int max_iter, double tol);

void bdf2_step(double (*f)(double t, double y),
               double (*dfdy)(double t, double y),
               double t, double y0, double y1, double h,
               double* tnew, double* ynew, int max_iter, double tol);

void symplectic_euler(double (*dp)(double q), double (*dq)(double p),
                      double t0, double q0, double p0, double h, int n,
                      double* tout, double* qout, double* pout);

double symplectic_rk4_step(double (*dp)(double q), double (*dq)(double p),
                           double t, double q, double p, double h,
                           double* qnew, double* pnew);

/* L5: Adams-Bashforth-Moulton predictor-corrector (4-step, PECE) */
void abm_predictor_corrector(double (*f)(double t, double y),
                              double t0, double y0, double h, int n,
                              double* tout, double* yout);

/* L7: Event detection — find root of g(t,y) along trajectory */
int  ode_event_detect(double (*f)(double t, double y),
                      double (*g)(double t, double y),
                      double t0, double y0, double h,
                      int max_steps, double tol,
                      double* t_event, double* y_event);

/* L8: Hamiltonian energy conservation diagnostic */
double hamiltonian_energy_check(double (*H)(double q, double p),
                                 const double* q, const double* p,
                                 int n_steps);

#endif
