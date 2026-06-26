#ifndef PARALLEL_FOR_H
#define PARALLEL_FOR_H

#include <stddef.h>

void pf_demo_parallel_region(int nthreads);
void pf_demo_for_static(int n, int chunk);
void pf_demo_for_dynamic(int n, int chunk);
void pf_demo_for_guided(int n, int chunk);
void pf_demo_for_auto(int n);
void pf_demo_nested(int outer, int inner);
void pf_demo_conditional(int n);
void pf_demo_data_scope(int n);
void pf_demo_reduction_loop(int n);
void pf_demo_collapse(int n);
void pf_demo_section(void);

#endif /* PARALLEL_FOR_H */
