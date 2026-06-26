#ifndef OMP_TASK_H
#define OMP_TASK_H

#include <stddef.h>

void tk_demo_task_basic(int n);
void tk_demo_taskwait(int n);
void tk_demo_taskgroup(int n);
void tk_demo_depend_inout(int n);
void tk_demo_taskloop(int n, int grainsize);
void tk_demo_taskyield(int n);
void tk_demo_untied(int n);

#endif /* OMP_TASK_H */
