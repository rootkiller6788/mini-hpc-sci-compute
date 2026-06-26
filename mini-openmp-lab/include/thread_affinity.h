#ifndef THREAD_AFFINITY_H
#define THREAD_AFFINITY_H

void ta_demo_places(void);
void ta_demo_proc_bind(void);
void ta_demo_thread_pinning(void);
void ta_demo_numa_first_touch(int n, int nthreads);
void ta_demo_display_env(void);
void ta_demo_sched_policy(void);
void ta_demo_nested_affinity(int outer, int inner);

#endif /* THREAD_AFFINITY_H */
