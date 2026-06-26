#ifndef DOC_DAG_WORKFLOW_H
#define DOC_DAG_WORKFLOW_H

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
   mini-scientific-workflow — Documentation: DAG Workflow Module
   ========================================================================

   Overview
   --------
   The DAG Workflow module provides a lightweight task graph execution engine
   inspired by Dask and Makeflow. Users define tasks, specify dependencies,
   configure resource requirements, and the engine handles scheduling,
   parallel execution, retries, and checkpointing.

   Core Concepts
   -------------

   1. Task Graph (DAG)
      - Tasks are vertices; dependencies are directed edges.
      - The DAG must be acyclic (validated at build time).
      - Lazy evaluation: first `wf_dag_build()`, then `wf_dag_execute()`.

   2. Resource Specification
      Each task declares its resource needs:
        nodes       — number of compute nodes
        cores       — CPU cores per task
        memory_mb   — memory in MB
        walltime_sec — maximum expected walltime

      Convenience macros:
        WF_NODES(n), WF_CORES(n), WF_MEM_GB(n), WF_MEM_MB(n), WF_WALLTIME(s)

   3. Scheduler
      - Topological sort of the DAG determines execution order.
      - Independent tasks (no inter-dependencies) execute in parallel.
      - `wf_dag_execute(dag, max_parallel)` runs with N worker threads.

   4. Retry on Failure
      - Set `max_retries` per task via `wf_task_set_retries()`.
      - On failure, the task returns non-zero from its function.
      - The engine retries up to max_retries before marking FAILED.

   5. Task-Level Checkpointing
      - Completed task results can be cached to disk.
      - On restart, cached tasks skip re-execution (state WF_TASK_CACHED).
      - Enable via `wf_task_enable_checkpoint()`.

   Usage Pattern
   -------------

   ```
   wf_dag_t dag;
   wf_dag_init(&dag);

   uint32_t t1 = wf_task_add(&dag, "load_data", load_func, NULL);
   uint32_t t2 = wf_task_add(&dag, "process", process_func, data);
   wf_task_add_dep(&dag, t2, t1);
   wf_task_set_resources(&dag, t2, 2, 16, WF_MEM_GB(32),
                         WF_WALLTIME(3600));

   wf_dag_build(&dag);
   wf_dag_execute(&dag, 4);

   wf_dag_print_stats(&dag);
   wf_dag_destroy(&dag);
   ```

   Task Function Signature
   -----------------------
   typedef int (*wf_task_func_t)(wf_task_t *task, void *user_data);

   Return 0 on success, non-zero on failure (triggers retry if configured).

   Thread Safety
   -------------
   - `wf_dag_execute()` uses multiple threads internally.
   - Task functions must be thread-safe.
   - The DAG mutex protects internal state; task functions run unlocked.

   See Also
   --------
   - container_singularity.h — Execute tasks in Singularity containers
   - checkpoint_strategy.h — System-level and MTBF-aware checkpointing
   - provenance_repro.h    — Record workflow inputs, outputs, parameters
*/

#ifdef __cplusplus
}
#endif

#endif /* DOC_DAG_WORKFLOW_H */
