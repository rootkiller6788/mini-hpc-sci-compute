#include "dag_workflow.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#define wf_sleep_ms(ms) Sleep((DWORD)(ms))
typedef HANDLE wf_thread_t;
typedef DWORD (WINAPI *wf_thread_proc_t)(LPVOID);
#define wf_thread_create(t, f, a) \
    (*(t) = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE)(f), (a), 0, NULL), *(t) != NULL)
#define wf_thread_join(t) WaitForSingleObject((t), INFINITE)
#else
#include <unistd.h>
#define wf_sleep_ms(ms) usleep((ms) * 1000)
typedef pthread_t wf_thread_t;
typedef void *(*wf_thread_proc_t)(void *);
#define wf_thread_create(t, f, a) (pthread_create((t), NULL, (f), (a)) == 0)
#define wf_thread_join(t) pthread_join((t), NULL)
#endif

typedef struct {
    wf_dag_t   *dag;
    uint32_t    task_id;
    uint32_t    thread_index;
} wf_worker_arg_t;

int wf_dag_init(wf_dag_t *dag)
{
    memset(dag, 0, sizeof(*dag));
    pthread_mutex_init(&dag->mutex, NULL);
    pthread_cond_init(&dag->cond, NULL);
    dag->enable_checkpointing = false;
    snprintf(dag->chkpt_dir, sizeof(dag->chkpt_dir), ".wf_checkpoints");
    return 0;
}

void wf_dag_destroy(wf_dag_t *dag)
{
    uint32_t i;
    for (i = 0; i < dag->task_count; i++) {
        free(dag->tasks[i].cached_result);
    }
    pthread_mutex_destroy(&dag->mutex);
    pthread_cond_destroy(&dag->cond);
    memset(dag, 0, sizeof(*dag));
}

uint32_t wf_task_add(wf_dag_t *dag, const char *name,
                     wf_task_func_t func, void *user_data)
{
    wf_task_t *task;
    if (dag->task_count >= WF_MAX_TASKS)
        return (uint32_t)-1;
    task = &dag->tasks[dag->task_count];
    memset(task, 0, sizeof(*task));
    task->id = dag->task_count;
    snprintf(task->name, sizeof(task->name), "%s", name ? name : "unnamed");
    task->func = func;
    task->user_data = user_data;
    task->state = WF_TASK_PENDING;
    task->max_retries = 0;
    task->retry_count = 0;
    task->dep_count = 0;
    task->has_checkpoint = false;
    task->cached_result = NULL;
    task->cached_size = 0;
    task->checkpoint_to_disk = false;
    task->start_time = 0.0;
    task->end_time = 0.0;

    task->resources.nodes = 1;
    task->resources.cores = 1;
    task->resources.memory_mb = 1024;
    task->resources.walltime_sec = 3600.0;

    return dag->task_count++;
}

int wf_task_set_resources(wf_dag_t *dag, uint32_t task_id,
                          uint32_t nodes, uint32_t cores,
                          uint64_t memory_mb, double walltime_sec)
{
    if (task_id >= dag->task_count) return -1;
    dag->tasks[task_id].resources.nodes = nodes;
    dag->tasks[task_id].resources.cores = cores;
    dag->tasks[task_id].resources.memory_mb = memory_mb;
    dag->tasks[task_id].resources.walltime_sec = walltime_sec;
    return 0;
}

int wf_task_add_dep(wf_dag_t *dag, uint32_t task_id, uint32_t dep_id)
{
    wf_task_t *task;
    if (task_id >= dag->task_count || dep_id >= dag->task_count) return -1;
    if (task_id == dep_id) return -1;
    task = &dag->tasks[task_id];
    if (task->dep_count >= WF_MAX_DEPS) return -1;
    task->dep_ids[task->dep_count] = dep_id;
    task->deps_done[task->dep_count] = false;
    task->dep_count++;
    return 0;
}

int wf_task_set_retries(wf_dag_t *dag, uint32_t task_id, uint32_t max_retries)
{
    if (task_id >= dag->task_count) return -1;
    if (max_retries > WF_MAX_RETRIES) max_retries = WF_MAX_RETRIES;
    dag->tasks[task_id].max_retries = max_retries;
    return 0;
}

int wf_task_enable_checkpoint(wf_dag_t *dag, uint32_t task_id)
{
    if (task_id >= dag->task_count) return -1;
    dag->tasks[task_id].checkpoint_to_disk = true;
    dag->enable_checkpointing = true;
    return 0;
}

static bool wf_has_cycle_util(wf_dag_t *dag, uint32_t id,
                              bool *visited, bool *rec_stack)
{
    uint32_t i;
    if (!visited[id]) {
        visited[id] = true;
        rec_stack[id] = true;
        for (i = 0; i < dag->tasks[id].dep_count; i++) {
            uint32_t dep = dag->tasks[id].dep_ids[i];
            if (!visited[dep] && wf_has_cycle_util(dag, dep, visited, rec_stack))
                return true;
            if (rec_stack[dep])
                return true;
        }
    }
    rec_stack[id] = false;
    return false;
}

static bool wf_has_cycle(wf_dag_t *dag)
{
    bool visited[WF_MAX_TASKS] = {0};
    bool rec_stack[WF_MAX_TASKS] = {0};
    uint32_t i;
    for (i = 0; i < dag->task_count; i++) {
        if (wf_has_cycle_util(dag, i, visited, rec_stack))
            return true;
    }
    return false;
}

static void wf_topo_sort_util(wf_dag_t *dag, uint32_t id,
                              bool *visited)
{
    uint32_t i;
    visited[id] = true;
    for (i = 0; i < dag->tasks[id].dep_count; i++) {
        uint32_t dep = dag->tasks[id].dep_ids[i];
        if (!visited[dep])
            wf_topo_sort_util(dag, dep, visited);
    }
    dag->topological_order[dag->topo_count++] = id;
}

int wf_dag_build(wf_dag_t *dag)
{
    bool visited[WF_MAX_TASKS] = {0};
    uint32_t i;

    if (wf_has_cycle(dag)) {
        fprintf(stderr, "wf_dag_build: cycle detected\n");
        return -1;
    }

    dag->topo_count = 0;
    for (i = 0; i < dag->task_count; i++) {
        if (!visited[i])
            wf_topo_sort_util(dag, i, visited);
    }

    for (i = 0; i < dag->task_count; i++) {
        dag->tasks[i].state = WF_TASK_PENDING;
    }
    dag->built = true;
    return 0;
}

bool wf_dag_is_ready(wf_dag_t *dag)
{
    return dag->built;
}

static bool wf_task_deps_satisfied(wf_dag_t *dag, uint32_t task_id)
{
    wf_task_t *task = &dag->tasks[task_id];
    uint32_t i;
    for (i = 0; i < task->dep_count; i++) {
        uint32_t dep_id = task->dep_ids[i];
        if (dag->tasks[dep_id].state != WF_TASK_COMPLETED &&
            dag->tasks[dep_id].state != WF_TASK_CACHED) {
            return false;
        }
    }
    return true;
}

static void wf_mark_ready_tasks(wf_dag_t *dag)
{
    uint32_t i;
    for (i = 0; i < dag->task_count; i++) {
        wf_task_t *t = &dag->tasks[i];
        if (t->state == WF_TASK_PENDING && wf_task_deps_satisfied(dag, i)) {
            t->state = WF_TASK_READY;
        }
    }
}

static double wf_get_time(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int wf_dag_execute_single_thread(wf_dag_t *dag)
{
    uint32_t i;
    if (!dag->built) {
        if (wf_dag_build(dag) != 0) return -1;
    }

    dag->executing = true;
    dag->completed_count = 0;
    dag->failed_count = 0;
    dag->total_retries = 0;

    for (i = 0; i < dag->task_count; i++) {
        uint32_t tid = dag->topological_order[i];
        wf_task_t *task = &dag->tasks[tid];
        int result;

        if (!wf_task_deps_satisfied(dag, tid)) {
            continue;
        }

        task->state = WF_TASK_RUNNING;
        task->start_time = wf_get_time();

        do {
            result = task->func(task, task->user_data);
            if (result != 0) {
                task->retry_count++;
                dag->total_retries++;
                fprintf(stderr, "Task %s (id=%u) failed (retry %u/%u)\n",
                        task->name, tid, task->retry_count, task->max_retries);
                wf_sleep_ms(100);
            }
        } while (result != 0 && task->retry_count <= task->max_retries);

        task->end_time = wf_get_time();

        if (result == 0) {
            task->state = WF_TASK_COMPLETED;
            dag->completed_count++;
            if (task->checkpoint_to_disk) {
                wf_dag_save_checkpoint(dag, tid);
            }
        } else {
            task->state = WF_TASK_FAILED;
            dag->failed_count++;
        }

        dag->total_walltime += (task->end_time - task->start_time);
    }

    dag->executing = false;
    return (dag->failed_count > 0) ? -1 : 0;
}

static void *wf_worker_thread(void *arg)
{
    wf_worker_arg_t *wa = (wf_worker_arg_t *)arg;
    wf_dag_t *dag = wa->dag;

    while (1) {
        uint32_t i;
        int found = -1;

        pthread_mutex_lock(&dag->mutex);

        if (!dag->executing) {
            pthread_mutex_unlock(&dag->mutex);
            break;
        }

        for (i = 0; i < dag->task_count; i++) {
            if (dag->tasks[i].state == WF_TASK_READY) {
                found = (int)i;
                dag->tasks[i].state = WF_TASK_RUNNING;
                break;
            }
        }

        pthread_mutex_unlock(&dag->mutex);

        if (found >= 0) {
            wf_task_t *task = &dag->tasks[found];
            int result;

            task->start_time = wf_get_time();

            do {
                result = task->func(task, task->user_data);
                if (result != 0) {
                    task->retry_count++;
                }
            } while (result != 0 && task->retry_count <= task->max_retries);

            task->end_time = wf_get_time();

            pthread_mutex_lock(&dag->mutex);

            if (result == 0) {
                task->state = WF_TASK_COMPLETED;
                dag->completed_count++;
                if (task->checkpoint_to_disk) {
                    wf_dag_save_checkpoint(dag, (uint32_t)found);
                }
            } else {
                task->state = WF_TASK_FAILED;
                dag->failed_count++;
            }
            dag->total_walltime += (task->end_time - task->start_time);

            wf_mark_ready_tasks(dag);
            pthread_cond_broadcast(&dag->cond);
            pthread_mutex_unlock(&dag->mutex);
        } else {
            pthread_mutex_lock(&dag->mutex);
            if (dag->completed_count + dag->failed_count >= dag->task_count) {
                pthread_mutex_unlock(&dag->mutex);
                break;
            }
            pthread_cond_wait(&dag->cond, &dag->mutex);
            pthread_mutex_unlock(&dag->mutex);
        }
    }
    return NULL;
}

int wf_dag_execute(wf_dag_t *dag, uint32_t max_parallel)
{
    wf_worker_arg_t *worker_args;
    wf_thread_t *threads;
    uint32_t i;

    if (!dag->built) {
        if (wf_dag_build(dag) != 0) return -1;
    }

    if (dag->task_count == 0) return 0;

    if (max_parallel == 0) max_parallel = 1;
    if (max_parallel > dag->task_count) max_parallel = dag->task_count;
    if (max_parallel > 64) max_parallel = 64;

    dag->executing = true;
    dag->completed_count = 0;
    dag->failed_count = 0;
    dag->total_retries = 0;

    wf_mark_ready_tasks(dag);

    worker_args = (wf_worker_arg_t *)calloc(max_parallel, sizeof(wf_worker_arg_t));
    threads = (wf_thread_t *)calloc(max_parallel, sizeof(wf_thread_t));

    for (i = 0; i < max_parallel; i++) {
        worker_args[i].dag = dag;
        worker_args[i].task_id = (uint32_t)-1;
        worker_args[i].thread_index = i;
        wf_thread_create(&threads[i], wf_worker_thread, &worker_args[i]);
    }

    for (i = 0; i < max_parallel; i++) {
        wf_thread_join(threads[i]);
    }

    free(worker_args);
    free(threads);

    dag->executing = false;
    return (dag->failed_count > 0) ? -1 : 0;
}

int wf_dag_save_checkpoint(wf_dag_t *dag, uint32_t task_id)
{
    wf_task_t *task;
    char path[WF_MAX_NAME_LEN + 256];
    FILE *fp;

    if (task_id >= dag->task_count) return -1;
    task = &dag->tasks[task_id];

    snprintf(path, sizeof(path), "%s/task_%u.chkpt",
             dag->chkpt_dir, task_id);

    fp = fopen(path, "wb");
    if (!fp) return -1;

    fwrite(&task->id, sizeof(task->id), 1, fp);
    fwrite(&task->end_time, sizeof(task->end_time), 1, fp);

    if (task->cached_result && task->cached_size > 0) {
        fwrite(task->cached_result, task->cached_size, 1, fp);
    }

    fclose(fp);
    task->has_checkpoint = true;
    return 0;
}

int wf_dag_load_checkpoint(wf_dag_t *dag, uint32_t task_id)
{
    wf_task_t *task;
    char path[WF_MAX_NAME_LEN + 256];
    FILE *fp;
    size_t fsize;

    if (task_id >= dag->task_count) return -1;
    task = &dag->tasks[task_id];

    snprintf(path, sizeof(path), "%s/task_%u.chkpt",
             dag->chkpt_dir, task_id);

    fp = fopen(path, "rb");
    if (!fp) return -1;

    fseek(fp, 0, SEEK_END);
    fsize = (size_t)ftell(fp);
    rewind(fp);

    {
        uint32_t dummy_id;
        double dummy_time;
        fread(&dummy_id, sizeof(dummy_id), 1, fp);
        fread(&dummy_time, sizeof(dummy_time), 1, fp);
    }

    free(task->cached_result);
    if (fsize > sizeof(uint32_t) + sizeof(double)) {
        size_t data_size = fsize - sizeof(uint32_t) - sizeof(double);
        task->cached_result = malloc(data_size);
        fread(task->cached_result, data_size, 1, fp);
        task->cached_size = data_size;
    } else {
        task->cached_result = NULL;
        task->cached_size = 0;
    }

    fclose(fp);
    task->has_checkpoint = true;
    task->state = WF_TASK_CACHED;
    return 0;
}

int wf_dag_set_chkpt_dir(wf_dag_t *dag, const char *dir)
{
    snprintf(dag->chkpt_dir, sizeof(dag->chkpt_dir), "%s", dir);
    return 0;
}

void wf_dag_print(wf_dag_t *dag)
{
    uint32_t i, j;
    printf("=== DAG Workflow: %u tasks ===\n", dag->task_count);
    for (i = 0; i < dag->task_count; i++) {
        wf_task_t *t = &dag->tasks[i];
        printf("  [%u] %s  state=%s  retries=%u/%u",
               t->id, t->name, wf_task_state_name(t->state),
               t->retry_count, t->max_retries);
        if (t->end_time > 0.0)
            printf("  time=%.3fs", t->end_time - t->start_time);
        if (t->dep_count > 0) {
            printf("  deps=[");
            for (j = 0; j < t->dep_count; j++) {
                printf("%s%u", j ? "," : "", t->dep_ids[j]);
            }
            printf("]");
        }
        if (t->has_checkpoint) printf("  [chkpt]");
        printf("\n");
    }
}

void wf_dag_print_stats(wf_dag_t *dag)
{
    printf("Workflow stats: tasks=%u completed=%u failed=%u retries=%u walltime=%.3fs\n",
           dag->task_count, dag->completed_count, dag->failed_count,
           dag->total_retries, dag->total_walltime);
}

const char *wf_task_state_name(wf_task_state_t state)
{
    switch (state) {
    case WF_TASK_PENDING:   return "PENDING";
    case WF_TASK_READY:     return "READY";
    case WF_TASK_RUNNING:   return "RUNNING";
    case WF_TASK_COMPLETED: return "COMPLETED";
    case WF_TASK_FAILED:    return "FAILED";
    case WF_TASK_CACHED:    return "CACHED";
    default:                return "UNKNOWN";
    }
}
