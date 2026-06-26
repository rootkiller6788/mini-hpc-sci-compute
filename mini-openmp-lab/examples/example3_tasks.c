#include <stdio.h>
#include <omp.h>
#include "omp_task.h"

int main(void)
{
    puts("=== Example 3: omp_task 模块 ===");

    tk_demo_task_basic(8);
    puts("");

    tk_demo_taskwait(6);
    puts("");

    tk_demo_taskgroup(6);
    puts("");

    tk_demo_depend_inout(1);
    puts("");

    tk_demo_taskloop(12, 3);
    puts("");

    tk_demo_taskyield(4);
    puts("");

    tk_demo_untied(4);

    puts("\n=== Example 3 complete ===");
    return 0;
}
