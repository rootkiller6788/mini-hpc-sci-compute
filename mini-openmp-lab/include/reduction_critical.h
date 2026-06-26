#ifndef REDUCTION_CRITICAL_H
#define REDUCTION_CRITICAL_H

void rc_demo_reduction_ops(int n);
void rc_demo_reduction_logical(int n);
void rc_demo_custom_reduction(void);
void rc_demo_critical(int n, int nthreads);
void rc_demo_atomic_inc(int n, int nthreads);
void rc_demo_atomic_cas(int n, int nthreads);
void rc_demo_master_single(void);
void rc_demo_barrier(int nthreads);
void rc_demo_nowait(int n, int nthreads);

#endif /* REDUCTION_CRITICAL_H */
