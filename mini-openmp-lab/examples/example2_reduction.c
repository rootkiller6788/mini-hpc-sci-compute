#include <stdio.h>
#include <omp.h>
#include "reduction_critical.h"

int main(void)
{
    puts("=== Example 2: reduction + critical 模块 ===");

    rc_demo_reduction_ops(20);
    puts("");

    rc_demo_reduction_logical(10);
    puts("");

    rc_demo_custom_reduction();
    puts("");

    rc_demo_critical(16, 4);
    puts("");

    rc_demo_atomic_inc(100, 4);
    puts("");

    rc_demo_atomic_cas(32, 4);
    puts("");

    rc_demo_master_single();
    puts("");

    rc_demo_barrier(3);
    puts("");

    rc_demo_nowait(12, 4);

    puts("\n=== Example 2 complete ===");
    return 0;
}
