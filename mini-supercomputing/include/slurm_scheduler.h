#ifndef SLURM_SCHEDULER_H
#define SLURM_SCHEDULER_H

#include <stdint.h>
#include <stdbool.h>
#include <time.h>

#define SLURM_MAX_JOBNAME     64
#define SLURM_MAX_PARTITION   32
#define SLURM_MAX_ACCOUNT     32
#define SLURM_MAX_QOS         32
#define SLURM_MAX_NODELIST   256
#define SLURM_MAX_OUTPUT     256
#define SLURM_MAX_ERROR      256
#define SLURM_MAX_ARRAY_SIZE 10000
#define SLURM_MAX_DEPS        16
#define SLURM_MAX_GRES        16

typedef enum {
    JOB_PENDING,
    JOB_RUNNING,
    JOB_COMPLETING,
    JOB_COMPLETED,
    JOB_FAILED,
    JOB_CANCELLED,
    JOB_TIMEOUT,
    JOB_PREEMPTED,
    JOB_SUSPENDED,
    JOB_NODE_FAIL
} slurm_job_state_t;

typedef enum {
    HETERO_NONE,
    HETERO_CUDA,
    HETERO_ROCM,
    HETERO_FPGA,
    HETERO_NVSWITCH
} hetero_component_t;

typedef enum {
    SCHED_FIFO,
    SCHED_BACKFILL,
    SCHED_FAIRSHARE,
    SCHED_GANG,
    SCHED_PREEMPTION,
    SCHED_CUSTOM
} scheduling_policy_t;

typedef struct {
    char            gres_name[16];
    uint64_t        count;
    hetero_component_t type;
} gres_request_t;

typedef struct {
    char                partition[SLURM_MAX_PARTITION];
    bool                is_default;
    uint64_t            total_nodes;
    uint64_t            total_cores;
    uint64_t            total_memory_gb;
    uint64_t            max_time_minutes;
    uint64_t            default_time_minutes;
    scheduling_policy_t policy;
    bool                allow_groups;
    char                allow_accounts[SLURM_MAX_ACCOUNT];
    uint64_t            max_jobs;
    uint64_t            priority_weight;
    bool                oversubscribe;
    bool                exclusive_user;
    char                qos[SLURM_MAX_QOS];
} slurm_partition_t;

typedef struct {
    uint32_t            job_id;
    char                job_name[SLURM_MAX_JOBNAME];
    char                partition[SLURM_MAX_PARTITION];
    char                account[SLURM_MAX_ACCOUNT];
    char                qos[SLURM_MAX_QOS];
    uint64_t            requested_nodes;
    uint64_t            requested_tasks;
    uint64_t            requested_cpus_per_task;
    uint64_t            requested_memory_mb;
    uint64_t            requested_gpus;
    uint64_t            time_limit_minutes;
    uint64_t            elapsed_minutes;
    slurm_job_state_t   state;
    char                state_reason[64];
    uint64_t            priority;
    time_t              submit_time;
    time_t              start_time;
    time_t              eligible_time;
    time_t              end_time;
    char                nodelist[SLURM_MAX_NODELIST];
    uint64_t            exit_code;
    char                output_file[SLURM_MAX_OUTPUT];
    char                error_file[SLURM_MAX_ERROR];
    gres_request_t      gres[SLURM_MAX_GRES];
    uint32_t            gres_count;
    bool                is_array;
    uint32_t            array_task_id;
    uint32_t            array_task_count;
    uint32_t            array_job_id;
    uint32_t            dependency_ids[SLURM_MAX_DEPS];
    uint32_t            dep_count;
    char                work_dir[256];
    char                user_name[32];
    bool                requeue;
    bool                exclusive;
    bool                oversubscribe;
    scheduling_policy_t req_policy;
} slurm_job_t;

typedef struct {
    slurm_partition_t   partitions[SLURM_MAX_PARTITION];
    uint32_t            partition_count;
    slurm_job_t         pending_queue[10000];
    uint32_t            pending_count;
    slurm_job_t         running_queue[10000];
    uint32_t            running_count;
    slurm_job_t         completedjobs[50000];
    uint32_t            completed_count;
    uint64_t            next_job_id;
    time_t              scheduler_tick;
    uint32_t            backfill_depth;
    double              fairshare_decay;
    uint64_t            max_jobs_running;
    bool                preemption_enabled;
} slurm_controller_t;

typedef struct {
    uint32_t            array_job_id;
    uint32_t            first_task_id;
    uint32_t            last_task_id;
    uint32_t            step;
    uint32_t            max_simultaneous;
    uint64_t            requested_nodes;
    uint64_t            requested_tasks;
    uint64_t            time_limit_minutes;
    char                output_format[SLURM_MAX_OUTPUT];
    char                error_format[SLURM_MAX_ERROR];
} slurm_job_array_t;

void    slurm_init(slurm_controller_t *ctrl);
void    slurm_add_partition(slurm_controller_t *ctrl, const char *name,
                            uint64_t nodes, uint64_t cores, uint64_t memory_gb,
                            uint64_t max_time_m, scheduling_policy_t policy);
slurm_job_t* slurm_job_create(slurm_controller_t *ctrl, const char *name,
                               const char *partition, uint64_t nodes,
                               uint64_t tasks, uint64_t cpus_per_task,
                               uint64_t memory_mb, uint64_t time_limit_m);
uint32_t slurm_job_submit(slurm_controller_t *ctrl, slurm_job_t *job);
bool     slurm_job_cancel(slurm_controller_t *ctrl, uint32_t job_id);
bool     slurm_job_hold(slurm_controller_t *ctrl, uint32_t job_id);
bool     slurm_job_release(slurm_controller_t *ctrl, uint32_t job_id);
void     slurm_schedule(slurm_controller_t *ctrl);
uint64_t slurm_schedule_backfill(slurm_controller_t *ctrl, uint64_t available_nodes);
void     slurm_schedule_fairshare(slurm_controller_t *ctrl);
void     slurm_preempt_jobs(slurm_controller_t *ctrl, uint64_t nodes_needed);
void     slurm_generate_job_array(slurm_controller_t *ctrl,
                                  slurm_job_array_t *array_def);
void     slurm_set_job_dependency(slurm_job_t *job, uint32_t dep_job_id);
void     slurm_add_gres(slurm_job_t *job, const char *name, uint64_t count,
                        hetero_component_t type);
void     slurm_print_queue(const slurm_controller_t *ctrl);
void     slurm_print_job(const slurm_job_t *job);
const char* slurm_job_state_string(slurm_job_state_t state);
void     slurm_simulate(slurm_controller_t *ctrl, uint64_t cycles);
void     slurm_sacct(const slurm_controller_t *ctrl, uint32_t job_id);
double   slurm_fairshare_score(const slurm_controller_t *ctrl, const char *account);

#endif
