#ifndef DAG_WORKFLOW_H
#define DAG_WORKFLOW_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <pthread.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
   Scientific Workflow DAG — Task graph specification (Dask-like)
   ======================================================================== */

#define WF_MAX_TASKS      1024
#define WF_MAX_DEPS       64
#define WF_MAX_NAME_LEN   256
#define WF_MAX_ARGS       16
#define WF_MAX_RETRIES    10
#define WF_MAX_CHECKPOINTS 128

/* ------------------------------------------------------------------------
   Resource specification per task
   ------------------------------------------------------------------------ */
typedef struct {
    uint32_t nodes;
    uint32_t cores;
    uint64_t memory_mb;
    double   walltime_sec;
} wf_resource_t;

/* ------------------------------------------------------------------------
   Task state
   ------------------------------------------------------------------------ */
typedef enum {
    WF_TASK_PENDING,
    WF_TASK_READY,
    WF_TASK_RUNNING,
    WF_TASK_COMPLETED,
    WF_TASK_FAILED,
    WF_TASK_CACHED
} wf_task_state_t;

/* ------------------------------------------------------------------------
   Task descriptor
   ------------------------------------------------------------------------ */
typedef struct wf_task wf_task_t;

typedef int (*wf_task_func_t)(wf_task_t *task, void *user_data);

struct wf_task {
    uint32_t         id;
    char             name[WF_MAX_NAME_LEN];
    wf_task_func_t   func;
    void            *user_data;
    wf_resource_t    resources;

    wf_task_state_t  state;
    uint32_t         retry_count;
    uint32_t         max_retries;

    uint32_t         dep_count;
    uint32_t         dep_ids[WF_MAX_DEPS];
    bool             deps_done[WF_MAX_DEPS];

    /* result checkpoint */
    bool             has_checkpoint;
    void            *cached_result;
    size_t           cached_size;
    bool             checkpoint_to_disk;

    /* timing */
    double           start_time;
    double           end_time;
};

/* ------------------------------------------------------------------------
   Task graph (DAG)
   ------------------------------------------------------------------------ */
typedef struct {
    uint32_t       task_count;
    wf_task_t      tasks[WF_MAX_TASKS];

    /* scheduler state */
    uint32_t       topological_order[WF_MAX_TASKS];
    uint32_t       topo_count;
    bool           built;

    /* execution state */
    bool           executing;
    uint32_t       completed_count;
    uint32_t       failed_count;
    pthread_mutex_t mutex;
    pthread_cond_t  cond;

    /* checkpoint directory */
    char           chkpt_dir[WF_MAX_NAME_LEN];
    bool           enable_checkpointing;

    /* stats */
    double         total_walltime;
    uint32_t       total_retries;
} wf_dag_t;

/* ------------------------------------------------------------------------
   DAG lifecycle
   ------------------------------------------------------------------------ */
int  wf_dag_init(wf_dag_t *dag);
void wf_dag_destroy(wf_dag_t *dag);

uint32_t wf_task_add(wf_dag_t *dag, const char *name,
                     wf_task_func_t func, void *user_data);

int wf_task_set_resources(wf_dag_t *dag, uint32_t task_id,
                          uint32_t nodes, uint32_t cores,
                          uint64_t memory_mb, double walltime_sec);

int wf_task_add_dep(wf_dag_t *dag, uint32_t task_id, uint32_t dep_id);
int wf_task_set_retries(wf_dag_t *dag, uint32_t task_id, uint32_t max_retries);
int wf_task_enable_checkpoint(wf_dag_t *dag, uint32_t task_id);

/* ------------------------------------------------------------------------
   Lazy evaluation: build graph first, execute later
   ------------------------------------------------------------------------ */
int wf_dag_build(wf_dag_t *dag);

bool wf_dag_is_ready(wf_dag_t *dag);

/* ------------------------------------------------------------------------
   Scheduler: topological order, parallel execution of independent tasks
   ------------------------------------------------------------------------ */
int wf_dag_execute(wf_dag_t *dag, uint32_t max_parallel);

int wf_dag_execute_single_thread(wf_dag_t *dag);

/* ------------------------------------------------------------------------
   Task-level checkpoint: cache completed task results
   ------------------------------------------------------------------------ */
int wf_dag_save_checkpoint(wf_dag_t *dag, uint32_t task_id);
int wf_dag_load_checkpoint(wf_dag_t *dag, uint32_t task_id);
int wf_dag_set_chkpt_dir(wf_dag_t *dag, const char *dir);

/* ------------------------------------------------------------------------
   Inspection / output
   ------------------------------------------------------------------------ */
void wf_dag_print(wf_dag_t *dag);
void wf_dag_print_stats(wf_dag_t *dag);
const char *wf_task_state_name(wf_task_state_t state);

/* ------------------------------------------------------------------------
   Convenience macros for resource specification
   ------------------------------------------------------------------------ */
#define WF_NODES(n)     ((uint32_t)(n))
#define WF_CORES(n)     ((uint32_t)(n))
#define WF_MEM_GB(n)    ((uint64_t)((n) * 1024ULL))
#define WF_MEM_MB(n)    ((uint64_t)(n))
#define WF_WALLTIME(s)  ((double)(s))

#ifdef __cplusplus
}
#endif

#endif /* DAG_WORKFLOW_H */
