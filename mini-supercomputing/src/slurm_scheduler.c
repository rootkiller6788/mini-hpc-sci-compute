#include "slurm_scheduler.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

static const char *state_names[] = {
    "PENDING","RUNNING","COMPLETING","COMPLETED","FAILED",
    "CANCELLED","TIMEOUT","PREEMPTED","SUSPENDED","NODE_FAIL"
};

const char* slurm_job_state_string(slurm_job_state_t state)
{
    if (state >= JOB_PENDING && state <= JOB_NODE_FAIL)
        return state_names[state];
    return "UNKNOWN";
}

void slurm_init(slurm_controller_t *ctrl)
{
    if (!ctrl) return;
    memset(ctrl, 0, sizeof(slurm_controller_t));
    ctrl->next_job_id = 1001;
    ctrl->backfill_depth = 256;
    ctrl->fairshare_decay = 0.5;
    ctrl->max_jobs_running = 1000;
    ctrl->preemption_enabled = true;
    ctrl->scheduler_tick = time(NULL);
}

void slurm_add_partition(slurm_controller_t *ctrl, const char *name,
                          uint64_t nodes, uint64_t cores, uint64_t memory_gb,
                          uint64_t max_time_m, scheduling_policy_t policy)
{
    if (!ctrl || !name || ctrl->partition_count >= SLURM_MAX_PARTITION) return;
    slurm_partition_t *p = &ctrl->partitions[ctrl->partition_count++];
    memset(p, 0, sizeof(slurm_partition_t));
    strncpy(p->partition, name, SLURM_MAX_PARTITION - 1);
    p->total_nodes = nodes;
    p->total_cores = cores;
    p->total_memory_gb = memory_gb;
    p->max_time_minutes = max_time_m;
    p->default_time_minutes = max_time_m > 60 ? 60 : max_time_m;
    p->policy = policy;
    p->allow_groups = true;
    p->max_jobs = 5000;
    p->priority_weight = 10;
    p->oversubscribe = false;
    p->exclusive_user = false;
    p->is_default = (ctrl->partition_count == 1);
}

slurm_job_t* slurm_job_create(slurm_controller_t *ctrl, const char *name,
                               const char *partition, uint64_t nodes,
                               uint64_t tasks, uint64_t cpus_per_task,
                               uint64_t memory_mb, uint64_t time_limit_m)
{
    if (!ctrl || !name) return NULL;
    if (ctrl->pending_count >= 10000) return NULL;
    slurm_job_t *job = &ctrl->pending_queue[ctrl->pending_count];
    memset(job, 0, sizeof(slurm_job_t));
    job->job_id = (uint32_t)ctrl->next_job_id++;
    strncpy(job->job_name, name, SLURM_MAX_JOBNAME - 1);
    if (partition) strncpy(job->partition, partition, SLURM_MAX_PARTITION - 1);
    strcpy(job->account, "default");
    job->requested_nodes = nodes;
    job->requested_tasks = tasks;
    job->requested_cpus_per_task = cpus_per_task;
    job->requested_memory_mb = memory_mb;
    job->time_limit_minutes = time_limit_m;
    job->state = JOB_PENDING;
    job->submit_time = time(NULL);
    job->priority = 100;
    job->exclusive = true;
    job->requeue = false;
    strcpy(job->user_name, "user");
    return job;
}

uint32_t slurm_job_submit(slurm_controller_t *ctrl, slurm_job_t *job)
{
    if (!ctrl || !job) return 0;
    ctrl->pending_queue[ctrl->pending_count] = *job;
    ctrl->pending_count++;
    printf("[slurm] Submitted batch job %u (%s)\n", job->job_id, job->job_name);
    return job->job_id;
}

bool slurm_job_cancel(slurm_controller_t *ctrl, uint32_t job_id)
{
    if (!ctrl) return false;
    for (uint32_t i = 0; i < ctrl->pending_count; i++) {
        if (ctrl->pending_queue[i].job_id == job_id) {
            ctrl->pending_queue[i].state = JOB_CANCELLED;
            printf("[slurm] Job %u cancelled (was PENDING)\n", job_id);
            return true;
        }
    }
    for (uint32_t i = 0; i < ctrl->running_count; i++) {
        if (ctrl->running_queue[i].job_id == job_id) {
            ctrl->running_queue[i].state = JOB_CANCELLED;
            printf("[slurm] Job %u cancelled (was RUNNING)\n", job_id);
            return true;
        }
    }
    return false;
}

bool slurm_job_hold(slurm_controller_t *ctrl, uint32_t job_id)
{
    (void)ctrl;
    printf("[slurm] Job %u held\n", job_id);
    return true;
}

bool slurm_job_release(slurm_controller_t *ctrl, uint32_t job_id)
{
    (void)ctrl;
    printf("[slurm] Job %u released\n", job_id);
    return true;
}

void slurm_schedule(slurm_controller_t *ctrl)
{
    if (!ctrl) return;
    slurm_schedule_backfill(ctrl, 100);
    slurm_schedule_fairshare(ctrl);
}

uint64_t slurm_schedule_backfill(slurm_controller_t *ctrl, uint64_t available_nodes)
{
    if (!ctrl || ctrl->pending_count == 0) return 0;
    uint64_t launched = 0;
    for (uint32_t i = 0; i < ctrl->pending_count && available_nodes > 0; i++) {
        slurm_job_t *job = &ctrl->pending_queue[i];
        if (job->state != JOB_PENDING) continue;
        if (job->requested_nodes <= available_nodes) {
            available_nodes -= job->requested_nodes;
            job->state = JOB_RUNNING;
            job->start_time = time(NULL);
            ctrl->running_queue[ctrl->running_count++] = *job;
            launched++;
        } else {
            for (uint32_t k = 0; k < ctrl->pending_count && k < ctrl->backfill_depth; k++) {
                slurm_job_t *small = &ctrl->pending_queue[k];
                if (small->state != JOB_PENDING) continue;
                if (small->requested_nodes <= 1 && available_nodes >= 1) {
                    available_nodes -= 1;
                    small->state = JOB_RUNNING;
                    small->start_time = time(NULL);
                    ctrl->running_queue[ctrl->running_count++] = *small;
                    launched++;
                    if (available_nodes == 0) break;
                }
            }
            break;
        }
    }
    uint32_t w = 0;
    for (uint32_t i = 0; i < ctrl->pending_count; i++) {
        if (ctrl->pending_queue[i].state == JOB_PENDING)
            ctrl->pending_queue[w++] = ctrl->pending_queue[i];
    }
    ctrl->pending_count = w;
    return launched;
}

void slurm_schedule_fairshare(slurm_controller_t *ctrl)
{
    if (!ctrl) return;
    for (uint32_t i = 0; i < ctrl->pending_count; i++) {
        slurm_job_t *job = &ctrl->pending_queue[i];
        if (job->state != JOB_PENDING) continue;
        time_t waiting = time(NULL) - job->submit_time;
        double boost = (double)waiting / 3600.0;
        if (boost > 10.0) boost = 10.0;
        job->priority = (uint64_t)(100.0 + boost * 50.0);
    }
}

void slurm_preempt_jobs(slurm_controller_t *ctrl, uint64_t nodes_needed)
{
    if (!ctrl || !ctrl->preemption_enabled) return;
    uint64_t freed = 0;
    for (uint32_t i = 0; i < ctrl->running_count && freed < nodes_needed; i++) {
        if (ctrl->running_queue[i].state != JOB_RUNNING) continue;
        if (ctrl->running_queue[i].priority < 200) {
            freed += ctrl->running_queue[i].requested_nodes;
            ctrl->running_queue[i].state = JOB_PREEMPTED;
        }
    }
}

void slurm_generate_job_array(slurm_controller_t *ctrl, slurm_job_array_t *array_def)
{
    if (!ctrl || !array_def) return;
    for (uint32_t tid = array_def->first_task_id;
         tid <= array_def->last_task_id; tid += array_def->step) {
        char jname[64];
        snprintf(jname, sizeof(jname), "array_%u_%u", array_def->array_job_id, tid);
        slurm_job_t *j = slurm_job_create(ctrl, jname, NULL,
                                           array_def->requested_nodes,
                                           array_def->requested_tasks, 1, 4096,
                                           array_def->time_limit_minutes);
        if (j) {
            j->is_array = true;
            j->array_job_id = array_def->array_job_id;
            j->array_task_id = tid;
            j->array_task_count = array_def->last_task_id - array_def->first_task_id + 1;
            slurm_job_submit(ctrl, j);
        }
    }
}

void slurm_set_job_dependency(slurm_job_t *job, uint32_t dep_job_id)
{
    if (!job || job->dep_count >= SLURM_MAX_DEPS) return;
    job->dependency_ids[job->dep_count++] = dep_job_id;
}

void slurm_add_gres(slurm_job_t *job, const char *name, uint64_t count,
                    hetero_component_t type)
{
    if (!job || !name || job->gres_count >= SLURM_MAX_GRES) return;
    gres_request_t *g = &job->gres[job->gres_count++];
    strncpy(g->gres_name, name, sizeof(g->gres_name) - 1);
    g->count = count;
    g->type = type;
}

void slurm_print_queue(const slurm_controller_t *ctrl)
{
    if (!ctrl) return;
    printf("  JOBID   PARTITION  NAME          STATE      NODES  TIME\n");
    printf("  ------  ---------  ------------  ---------  -----  ----\n");
    for (uint32_t i = 0; i < ctrl->running_count; i++) {
        const slurm_job_t *j = &ctrl->running_queue[i];
        if (j->state != JOB_RUNNING) continue;
        printf("  %-6u  %-9s  %-12s  %-9s  %-5lu  %lum\n",
               j->job_id, j->partition, j->job_name,
               slurm_job_state_string(j->state),
               (unsigned long)j->requested_nodes,
               (unsigned long)j->time_limit_minutes);
    }
    for (uint32_t i = 0; i < ctrl->pending_count; i++) {
        const slurm_job_t *j = &ctrl->pending_queue[i];
        if (j->state != JOB_PENDING) continue;
        printf("  %-6u  %-9s  %-12s  %-9s  %-5lu  %lum\n",
               j->job_id, j->partition, j->job_name,
               slurm_job_state_string(j->state),
               (unsigned long)j->requested_nodes,
               (unsigned long)j->time_limit_minutes);
    }
}

void slurm_print_job(const slurm_job_t *job)
{
    if (!job) return;
    printf("Job ID:      %u\n", job->job_id);
    printf("  Name:      %s\n", job->job_name);
    printf("  Partition: %s\n", job->partition);
    printf("  State:     %s\n", slurm_job_state_string(job->state));
    printf("  Nodes:     %lu\n", (unsigned long)job->requested_nodes);
    printf("  Tasks:     %lu\n", (unsigned long)job->requested_tasks);
    printf("  CPUs/Task: %lu\n", (unsigned long)job->requested_cpus_per_task);
    printf("  Memory:    %lu MB\n", (unsigned long)job->requested_memory_mb);
    printf("  Time Lim:  %lu min\n", (unsigned long)job->time_limit_minutes);
    printf("  Priority:  %lu\n", (unsigned long)job->priority);
    if (job->dep_count > 0) {
        printf("  Deps:      ");
        for (uint32_t d = 0; d < job->dep_count; d++)
            printf("%u ", job->dependency_ids[d]);
        printf("\n");
    }
}

void slurm_simulate(slurm_controller_t *ctrl, uint64_t cycles)
{
    if (!ctrl) return;
    printf("[slurm] Simulating %lu scheduling cycles...\n", (unsigned long)cycles);
    for (uint64_t c = 0; c < cycles; c++) {
        for (uint32_t i = 0; i < ctrl->running_count; i++) {
            slurm_job_t *j = &ctrl->running_queue[i];
            if (j->state != JOB_RUNNING) continue;
            j->elapsed_minutes++;
            if (j->elapsed_minutes >= j->time_limit_minutes) {
                j->state = JOB_COMPLETING;
                printf("[slurm] Job %u completing after %lu min\n", j->job_id,
                       (unsigned long)j->elapsed_minutes);
            }
        }
        uint32_t r = 0;
        for (uint32_t i = 0; i < ctrl->running_count; i++) {
            if (ctrl->running_queue[i].state == JOB_RUNNING)
                ctrl->running_queue[r++] = ctrl->running_queue[i];
            else {
                slurm_job_t *j = &ctrl->running_queue[i];
                j->state = JOB_COMPLETED;
                j->end_time = time(NULL);
                if (ctrl->completed_count < 50000)
                    ctrl->completedjobs[ctrl->completed_count++] = *j;
            }
        }
        ctrl->running_count = r;
        slurm_schedule_backfill(ctrl, ctrl->running_count < 50 ? 10 : 0);
        slurm_schedule_fairshare(ctrl);
    }
}

void slurm_sacct(const slurm_controller_t *ctrl, uint32_t job_id)
{
    if (!ctrl) return;
    for (uint32_t i = 0; i < ctrl->completed_count; i++) {
        if (ctrl->completedjobs[i].job_id == job_id) {
            const slurm_job_t *j = &ctrl->completedjobs[i];
            printf("sacct for job %u:\n", job_id);
            printf("  State: %s  ExitCode: %lu  Elapsed: %lu min\n",
                   slurm_job_state_string(j->state),
                   (unsigned long)j->exit_code,
                   (unsigned long)j->elapsed_minutes);
            return;
        }
    }
    for (uint32_t i = 0; i < ctrl->running_count; i++) {
        if (ctrl->running_queue[i].job_id == job_id) {
            printf("sacct: job %u still RUNNING (elapsed %lu min)\n", job_id,
                   (unsigned long)ctrl->running_queue[i].elapsed_minutes);
            return;
        }
    }
    printf("sacct: job %u not found\n", job_id);
}

double slurm_fairshare_score(const slurm_controller_t *ctrl, const char *account)
{
    if (!ctrl || !account) return 0.5;
    double score = 0.5;
    uint64_t running = 0;
    for (uint32_t i = 0; i < ctrl->running_count; i++) {
        if (strcmp(ctrl->running_queue[i].account, account) == 0)
            running++;
    }
    double usage_factor = (double)running / (double)(ctrl->running_count + 1);
    score = score * (1.0 - usage_factor * ctrl->fairshare_decay);
    if (score < 0.01) score = 0.01;
    return score;
}
