#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "data_task_parallel.h"

/* ── Example: Map ────────────────────────────────────────────────────── */
static void increment(void *elem, void *context)
{
    int *val = (int *)elem;
    int inc  = context ? *(int *)context : 1;
    *val += inc;
}

/* ── Example: Reduce (sum) ───────────────────────────────────────────── */
static void sum_reduce(const void *a, const void *b, void *result, void *context)
{
    (void)context;
    *(int *)result = *(const int *)a + *(const int *)b;
}

/* ── Example: Scan (prefix sum, addition) ────────────────────────────── */
static void add_scan(const void *left, const void *right,
                     void *result, void *context)
{
    (void)context;
    *(int *)result = *(const int *)left + *(const int *)right;
}

/* ── Example: Task graph ─────────────────────────────────────────────── */
static void task_a(task_node_t *node, void *ctx) {
    (void)ctx;
    printf("  Task A: %s\n", node->name);
}
static void task_b(task_node_t *node, void *ctx) {
    (void)ctx;
    printf("  Task B: %s\n", node->name);
}
static void task_c(task_node_t *node, void *ctx) {
    (void)ctx;
    printf("  Task C: %s\n", node->name);
}
static void task_d(task_node_t *node, void *ctx) {
    (void)ctx;
    printf("  Task D: %s\n", node->name);
}

int main(void)
{
    int i;

    printf("=== mini-parallel-compute: Data & Task Parallelism ===\n\n");

    /* ── 1. Data Parallel Map ──────────────────────────────────────── */
    printf("1. Data-parallel Map:\n");
    {
        int data[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        int inc_val = 10;
        dp_map_sequential(data, 8, sizeof(int), increment, &inc_val);
        printf("   After increment(+10): ");
        for (i = 0; i < 8; i++) printf("%d ", data[i]);
        printf("\n");
    }

    /* ── 2. Data Parallel Reduce ───────────────────────────────────── */
    printf("\n2. Data-parallel Reduce (sum):\n");
    {
        int data[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        int result = 0;
        dp_reduce_sequential(data, 8, sizeof(int), &result, sum_reduce, NULL);
        printf("   Sum of [1..8] = %d\n", result);
    }

    /* ── 3. Exclusive Scan ─────────────────────────────────────────── */
    printf("\n3. Exclusive Scan (prefix sum):\n");
    {
        int input[8]  = {3, 1, 7, 0, 4, 1, 6, 3};
        int output[8] = {0};
        dp_scan_exclusive(input, output, 8, sizeof(int), add_scan, NULL);
        printf("   Input:  ");
        for (i = 0; i < 8; i++) printf("%d ", input[i]);
        printf("\n   Output: ");
        for (i = 0; i < 8; i++) printf("%d ", output[i]);
        printf("\n");
    }

    /* ── 4. Inclusive Scan ─────────────────────────────────────────── */
    printf("\n4. Inclusive Scan (prefix sum):\n");
    {
        int input[8]  = {3, 1, 7, 0, 4, 1, 6, 3};
        int output[8] = {0};
        dp_scan_inclusive(input, output, 8, sizeof(int), add_scan, NULL);
        printf("   Input:  ");
        for (i = 0; i < 8; i++) printf("%d ", input[i]);
        printf("\n   Output: ");
        for (i = 0; i < 8; i++) printf("%d ", output[i]);
        printf("\n");
    }

    /* ── 5. Data Chunking ──────────────────────────────────────────── */
    printf("\n5. Data Chunking (split 10 elements into 3 chunks):\n");
    {
        int data[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        data_chunk_t chunks[3];
        int n = dp_split_chunks(data, 10, sizeof(int), 3, chunks);
        for (i = 0; i < n; i++) {
            int *chunk_data = (int *)chunks[i].data;
            size_t j;
            printf("   Chunk %d (count=%zu): ", i, chunks[i].count);
            for (j = 0; j < chunks[i].count; j++) {
                printf("%d ", chunk_data[j]);
            }
            printf("\n");
        }
    }

    /* ── 6. Amdahl's Law ───────────────────────────────────────────── */
    printf("\n6. Amdahl & Gustafson Laws:\n");
    {
        double p = 0.95; /* 95% parallel */
        printf("   Parallel fraction = %.0f%%\n", p * 100.0);
        printf("   P=1:  Amdahl=%.2f  Gustafson=%.2f\n",
               amdahl_speedup(p, 1), gustafson_speedup(p, 1));
        printf("   P=4:  Amdahl=%.2f  Gustafson=%.2f\n",
               amdahl_speedup(p, 4), gustafson_speedup(p, 4));
        printf("   P=16: Amdahl=%.2f  Gustafson=%.2f\n",
               amdahl_speedup(p, 16), gustafson_speedup(p, 16));
        printf("   P=64: Amdahl=%.2f  Gustafson=%.2f\n",
               amdahl_speedup(p, 64), gustafson_speedup(p, 64));
        printf("   Amdahl limit (P→inf) = %.2f\n", 1.0 / (1.0 - p));
    }

    /* ── 7. Task Graph (DAG) ───────────────────────────────────────── */
    printf("\n7. Task Graph (DAG) execution:\n");
    {
        task_node_t a = {0}, b = {0}, c = {0}, d = {0};
        a.id = 0; a.name = "A"; a.work = task_a;
        b.id = 1; b.name = "B"; b.work = task_b;
        c.id = 2; c.name = "C"; c.work = task_c;
        d.id = 3; d.name = "D"; d.work = task_d;

        /* A → B, A → C, B → D, C → D */
        task_graph_add_edge(&a, &b);
        task_graph_add_edge(&a, &c);
        task_graph_add_edge(&b, &d);
        task_graph_add_edge(&c, &d);

        {
            task_node_t *nodes[] = {&a, &b, &c, &d};
            task_graph_execute(nodes, 4, NULL);
        }
        printf("   (Tasks executed in topological order)\n");
    }

    /* ── 8. Pipeline ───────────────────────────────────────────────── */
    printf("\n8. Pipeline pattern:\n");
    {
        pipeline_stage_t stage1, stage2;
        int value;

        pipeline_stage_init(&stage1, "Stage1", sizeof(int), 8);
        pipeline_stage_init(&stage2, "Stage2", sizeof(int), 8);
        pipeline_stage_chain(&stage1, &stage2);

        /* feed data through stage 1 */
        for (i = 0; i < 5; i++) {
            int val = i * 10;
            pipeline_stage_push(&stage1, &val, sizeof(int));
        }

        /* stage 1 → stage 2 (manual transfer demo) */
        while (pipeline_stage_pop(&stage1, &value, sizeof(int)) == 0) {
            printf("   Stage1 → Stage2: %d\n", value);
            pipeline_stage_push(&stage2, &value, sizeof(int));
        }

        printf("   Pipeline chained successfully.\n");

        free(stage1.queue);
        free(stage2.queue);
    }

    printf("\nDone.\n");
    return 0;
}
