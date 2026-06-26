#include "checkpoint_strategy.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <errno.h>

#ifdef _WIN32
#include <windows.h>
#define chkpt_mkdir(p) _mkdir(p)
#define chkpt_access _access
#define chkpt_sleep(ms) Sleep((DWORD)(ms))
#else
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>
#define chkpt_mkdir(p) mkdir(p, 0755)
#define chkpt_access access
#define chkpt_sleep(ms) usleep((ms) * 1000)
#endif

static const char *g_method_names[] = {
    "app", "dmtcp", "blcr", "scr"
};

static const char *g_level_names[] = {
    "ssd", "pfs", "burst_buffer", "remote"
};

int chkpt_init(chkpt_manager_t *mgr, chkpt_method_t method)
{
    if (!mgr) return -1;
    memset(mgr, 0, sizeof(*mgr));
    mgr->method = method;
    mgr->enabled = true;
    mgr->sequence = 0;
    mgr->save_callback = NULL;
    mgr->restore_callback = NULL;
    mgr->callback_ctx = NULL;

    snprintf(mgr->restart_dir, sizeof(mgr->restart_dir), "./restart");
    snprintf(mgr->backup_dir, sizeof(mgr->backup_dir), "./backup");

    chkpt_mtbf_init(&mgr->mtbf, 86400.0, 60.0);

    chkpt_mkdir(mgr->restart_dir);
    chkpt_mkdir(mgr->backup_dir);

    return 0;
}

void chkpt_destroy(chkpt_manager_t *mgr)
{
    if (!mgr) return;
    memset(mgr, 0, sizeof(*mgr));
}

int chkpt_save(chkpt_manager_t *mgr)
{
    char path[CHKPT_MAX_PATH];
    char bup_path[CHKPT_MAX_PATH];
    FILE *fp;
    time_t now;
    uint32_t i;

    if (!mgr || !mgr->enabled) return -1;

    mgr->sequence++;
    now = time(NULL);

    if (mgr->save_callback) {
        void *data = mgr->save_callback(mgr->callback_ctx, mgr->sequence);
        if (!data) return -1;
    }

    snprintf(path, sizeof(path), "%s/restart_%06u.chkpt",
             mgr->restart_dir, mgr->sequence);
    fp = fopen(path, "wb");
    if (!fp) return -1;

    fwrite(&mgr->sequence, sizeof(mgr->sequence), 1, fp);
    fwrite(&now, sizeof(now), 1, fp);
    fwrite(&mgr->method, sizeof(mgr->method), 1, fp);

    fclose(fp);

    mgr->latest.path[0] = '\0';
    snprintf(mgr->latest.path, sizeof(mgr->latest.path), "%s", path);
    mgr->latest.size_bytes = sizeof(mgr->sequence) + sizeof(now) + sizeof(mgr->method);
    mgr->latest.timestamp = now;
    mgr->latest.sequence_number = mgr->sequence;
    mgr->latest.is_valid = true;
    mgr->latest.level = CHKPT_LEVEL_SSD;

    snprintf(bup_path, sizeof(bup_path), "%s/backup_%06u.chkpt",
             mgr->backup_dir, mgr->sequence);
    {
        FILE *bup_fp = fopen(bup_path, "wb");
        if (bup_fp) {
            fwrite(&mgr->sequence, sizeof(mgr->sequence), 1, bup_fp);
            fwrite(&now, sizeof(now), 1, bup_fp);
            fclose(bup_fp);

            snprintf(mgr->backup.path, sizeof(mgr->backup.path),
                     "%s", bup_path);
            mgr->backup.size_bytes = sizeof(mgr->sequence) + sizeof(now);
            mgr->backup.timestamp = now;
            mgr->backup.sequence_number = mgr->sequence;
            mgr->backup.is_valid = true;
            mgr->backup.level = CHKPT_LEVEL_PFS;
        }
    }

    for (i = 0; i < mgr->level_count; i++) {
        if (mgr->levels[i].enabled && mgr->levels[i].level != CHKPT_LEVEL_SSD &&
            mgr->levels[i].level != CHKPT_LEVEL_PFS) {
            char lvl_path[CHKPT_MAX_PATH];
            snprintf(lvl_path, sizeof(lvl_path), "%s/chkpt_%06u.dat",
                     mgr->levels[i].storage_path, mgr->sequence);
            fp = fopen(lvl_path, "wb");
            if (fp) {
                fwrite(&mgr->sequence, sizeof(mgr->sequence), 1, fp);
                fclose(fp);
            }
        }
    }

    mgr->total_checkpoints++;
    mgr->total_bytes_written += mgr->latest.size_bytes;
    mgr->last_checkpoint_time = (double)now;

    return 0;
}

int chkpt_restore(chkpt_manager_t *mgr, uint32_t sequence)
{
    char path[CHKPT_MAX_PATH];
    FILE *fp;
    uint32_t seq_read = 0;

    if (!mgr) return -1;

    snprintf(path, sizeof(path), "%s/restart_%06u.chkpt",
             mgr->restart_dir, sequence);

    fp = fopen(path, "rb");
    if (!fp) return -1;

    fread(&seq_read, sizeof(seq_read), 1, fp);
    fclose(fp);

    if (mgr->restore_callback) {
        mgr->restore_callback(mgr->callback_ctx, NULL, sequence);
    }

    return 0;
}

int chkpt_restore_latest(chkpt_manager_t *mgr)
{
    if (!mgr || !mgr->latest.is_valid) return -1;
    return chkpt_restore(mgr, mgr->latest.sequence_number);
}

int chkpt_set_restart_dir(chkpt_manager_t *mgr, const char *dir)
{
    if (!mgr || !dir) return -1;
    snprintf(mgr->restart_dir, sizeof(mgr->restart_dir), "%s", dir);
    return 0;
}

int chkpt_set_backup_dir(chkpt_manager_t *mgr, const char *dir)
{
    if (!mgr || !dir) return -1;
    snprintf(mgr->backup_dir, sizeof(mgr->backup_dir), "%s", dir);
    return 0;
}

int chkpt_mtbf_init(chkpt_mtbf_strategy_t *s, double mtbf, double ckpt_time)
{
    if (!s) return -1;
    s->mtbf_seconds = mtbf;
    s->checkpoint_time_sec = ckpt_time;

    if (mtbf > 0.0 && ckpt_time > 0.0) {
        s->optimal_interval = sqrt(2.0 * ckpt_time * mtbf);
    } else {
        s->optimal_interval = 3600.0;
    }

    s->current_interval = s->optimal_interval;
    s->last_checkpoint = 0.0;

    return 0;
}

double chkpt_mtbf_optimal_interval(chkpt_mtbf_strategy_t *s)
{
    if (!s) return 3600.0;
    if (s->mtbf_seconds > 0.0 && s->checkpoint_time_sec > 0.0) {
        s->optimal_interval = sqrt(2.0 * s->checkpoint_time_sec * s->mtbf_seconds);
        s->current_interval = s->optimal_interval;
    }
    return s->optimal_interval;
}

bool chkpt_mtbf_should_checkpoint(chkpt_mtbf_strategy_t *s, double elapsed)
{
    if (!s) return false;
    if (elapsed - s->last_checkpoint >= s->current_interval) {
        s->last_checkpoint = elapsed;
        return true;
    }
    return false;
}

int chkpt_add_level(chkpt_manager_t *mgr, chkpt_level_t level,
                    const char *path, uint32_t max_files,
                    double bandwidth_mbps)
{
    if (!mgr || !path) return -1;
    if (mgr->level_count >= CHKPT_MAX_SETS) return -1;

    mgr->levels[mgr->level_count].level = level;
    snprintf(mgr->levels[mgr->level_count].storage_path,
             sizeof(mgr->levels[mgr->level_count].storage_path), "%s", path);
    mgr->levels[mgr->level_count].max_files = max_files;
    mgr->levels[mgr->level_count].write_bandwidth_mbps = bandwidth_mbps;
    mgr->levels[mgr->level_count].enabled = true;
    mgr->level_count++;

    return 0;
}

int chkpt_scr_add_partner(chkpt_manager_t *mgr, uint32_t partner_rank,
                          const char *host)
{
    if (!mgr || !host) return -1;
    if (mgr->partner_count >= CHKPT_MAX_PARTNERS) return -1;

    mgr->partners[mgr->partner_count].partner_rank = partner_rank;
    mgr->partners[mgr->partner_count].is_active = true;
    snprintf(mgr->partners[mgr->partner_count].partner_host, 256, "%s", host);
    mgr->partner_count++;

    return 0;
}

int chkpt_scr_enable_xor(chkpt_manager_t *mgr, uint32_t group_size)
{
    if (!mgr) return -1;
    mgr->use_xor_encoding = true;
    mgr->xor_group_size = group_size;
    return 0;
}

int chkpt_set_dmtcp(chkpt_manager_t *mgr, const char *coordinator,
                    const char *chkpt_dir)
{
    if (!mgr || !coordinator || !chkpt_dir) return -1;
    mgr->method = CHKPT_METHOD_SYSTEM_DMTCP;
    snprintf(mgr->cr_coordinator, sizeof(mgr->cr_coordinator), "%s",
             coordinator);
    snprintf(mgr->cr_checkpoint_dir, sizeof(mgr->cr_checkpoint_dir), "%s",
             chkpt_dir);
    return 0;
}

int chkpt_set_blcr(chkpt_manager_t *mgr, const char *chkpt_dir,
                   uint32_t interval_sec)
{
    if (!mgr || !chkpt_dir) return -1;
    mgr->method = CHKPT_METHOD_SYSTEM_BLCR;
    snprintf(mgr->cr_checkpoint_dir, sizeof(mgr->cr_checkpoint_dir), "%s",
             chkpt_dir);
    mgr->cr_interval_sec = interval_sec;
    return 0;
}

int chkpt_set_app_callback(chkpt_manager_t *mgr,
                           void *(*save)(void *, uint32_t),
                           int (*restore)(void *, void *, uint32_t),
                           void *ctx)
{
    if (!mgr) return -1;
    mgr->save_callback = save;
    mgr->restore_callback = restore;
    mgr->callback_ctx = ctx;
    mgr->method = CHKPT_METHOD_APP;
    return 0;
}

void chkpt_print_stats(chkpt_manager_t *mgr)
{
    if (!mgr) return;
    printf("=== Checkpoint Stats ===\n");
    printf("Method: %s\n", chkpt_method_name(mgr->method));
    printf("Total checkpoints: %llu\n",
           (unsigned long long)mgr->total_checkpoints);
    printf("Total bytes written: %llu\n",
           (unsigned long long)mgr->total_bytes_written);
    printf("Total failures: %llu\n",
           (unsigned long long)mgr->total_failures);
    printf("Total write time: %.3f s\n", mgr->total_write_time);
    printf("MTBF optimal interval: %.0f s\n",
           mgr->mtbf.optimal_interval);
    printf("Multi-level: %u levels enabled\n", mgr->level_count);
    if (mgr->use_xor_encoding)
        printf("SCR XOR group size: %u\n", mgr->xor_group_size);
    if (mgr->latest.is_valid)
        printf("Latest: %s (seq=%u)\n",
               mgr->latest.path, mgr->latest.sequence_number);
}

const char *chkpt_method_name(chkpt_method_t m)
{
    if (m < 0 || m > CHKPT_METHOD_SCR) return "unknown";
    return g_method_names[m];
}

const char *chkpt_level_name(chkpt_level_t l)
{
    if (l < 0 || l > CHKPT_LEVEL_REMOTE) return "unknown";
    return g_level_names[l];
}
