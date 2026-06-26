#include <stdio.h>
#include <omp.h>
#include "parallel_for.h"

int main(void)
{
    puts("=== Example 1: parallel_for 模块 ===");

    pf_demo_parallel_region(4);
    puts("");

    pf_demo_for_static(16, 4);
    puts("");

    pf_demo_for_dynamic(12, 2);
    puts("");

    pf_demo_for_guided(12, 1);
    puts("");

    pf_demo_for_auto(8);
    puts("");

    pf_demo_nested(2, 3);
    puts("");

    pf_demo_conditional(4);
    puts("");

    pf_demo_data_scope(6);
    puts("");

    pf_demo_reduction_loop(10);

    puts("\n=== Example 1 complete ===");
    return 0;
}
