#ifndef CHECKPOINT_STRATEGY_H
#define CHECKPOINT_STRATEGY_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
   Checkpoint Strategy — save simulation state periodically
   ======================================================================== */

#define CHKPT_MAX_FILES     64
#define CHKPT_MAX_PATH      1024
#define CHKPT_MAX_PARTNERS  16
#define CHKPT_MAX_SETS      8

/* ------------------------------------------------------------------------
   Checkpoint level: performance tier
   ------------------------------------------------------------------------ */
typedef enum {
    CHKPT_LEVEL_SSD,           /* local SSD (fast) */
    CHKPT_LEVEL_PFS,           /* parallel filesystem (safe) */
    CHKPT_LEVEL_BURST_BUFFER,  /* burst buffer */
    CHKPT_LEVEL_REMOTE         /* remote storage */
} chkpt_level_t;

/* ------------------------------------------------------------------------
   Checkpoint method: application-level vs system-level
   ------------------------------------------------------------------------ */
typedef enum {
    CHKPT_METHOD_APP,          /* application-level: save data structures */
    CHKPT_METHOD_SYSTEM_DMTCP, /* DMTCP: distributed multithreaded C/R */
    CHKPT_METHOD_SYSTEM_BLCR,  /* BLCR: Berkeley Lab Checkpoint/Restart */
    CHKPT_METHOD_SCR            /* SCR: Scalable Checkpoint Restart */
} chkpt_method_t;

/* ------------------------------------------------------------------------
   SCR partner save & XOR encoding descriptor
   ------------------------------------------------------------------------ */
typedef struct {
    uint32_t partner_rank;
    char     partner_host[256];
    bool     is_active;
    uint32_t xor_group_size;
    char     xor_cache_path[CHKPT_MAX_PATH];
} chkpt_scr_partner_t;

/* ------------------------------------------------------------------------
   Checkpoint file descriptor
   ------------------------------------------------------------------------ */
typedef struct {
    char     path[CHKPT_MAX_PATH];
    uint64_t size_bytes;
    double   write_time_sec;
    time_t   timestamp;
    uint32_t sequence_number;
    bool     is_valid;
    chkpt_level_t level;
} chkpt_file_t;

/* ------------------------------------------------------------------------
   MTBF-aware checkpoint strategy
   ------------------------------------------------------------------------ */
typedef struct {
    double mtbf_seconds;       /* Mean Time Between Failures */
    double checkpoint_time_sec; /* Time to write a checkpoint */
    double optimal_interval;    /* ∝ √(2 * C / M) */
    double current_interval;
    double last_checkpoint;
} chkpt_mtbf_strategy_t;

/* ------------------------------------------------------------------------
   Multi-level checkpoint configuration
   ------------------------------------------------------------------------ */
typedef struct {
    chkpt_level_t level;
    char          storage_path[CHKPT_MAX_PATH];
    uint32_t      max_files;
    double        write_bandwidth_mbps;
    bool          enabled;
} chkpt_level_config_t;

/* ------------------------------------------------------------------------
   Main checkpoint manager
   ------------------------------------------------------------------------ */
typedef struct {
    chkpt_method_t method;
    bool           enabled;

    /* HPC checkpoint: write restart files (latest + backup) */
    chkpt_file_t   latest;
    chkpt_file_t   backup;
    uint32_t       sequence;
    char           restart_dir[CHKPT_MAX_PATH];
    char           backup_dir[CHKPT_MAX_PATH];

    /* MTBF-aware: checkpoint interval ∝ √(2*C/M) */
    chkpt_mtbf_strategy_t mtbf;

    /* Multi-level: local SSD (fast) + parallel FS (safe) */
    chkpt_level_config_t levels[CHKPT_MAX_SETS];
    uint32_t              level_count;

    /* SCR (Scalable Checkpoint Restart): partner save, XOR encoding */
    chkpt_scr_partner_t partners[CHKPT_MAX_PARTNERS];
    uint32_t             partner_count;
    uint32_t             my_rank;
    bool                 use_xor_encoding;
    uint32_t             xor_group_size;

    /* C/R: DMTCP, BLCR (process-level) */
    char     cr_coordinator[256];
    char     cr_checkpoint_dir[CHKPT_MAX_PATH];
    bool     cr_compress;
    uint32_t cr_interval_sec;

    /* Stats */
    uint64_t total_checkpoints;
    uint64_t total_bytes_written;
    uint64_t total_failures;
    double   total_write_time;
    double   last_checkpoint_time;

    /* Application callback */
    void *(*save_callback)(void *ctx, uint32_t seq);
    int    (*restore_callback)(void *ctx, void *data, uint32_t seq);
    void   *callback_ctx;
} chkpt_manager_t;

/* ------------------------------------------------------------------------
   Checkpoint API
   ------------------------------------------------------------------------ */
int  chkpt_init(chkpt_manager_t *mgr, chkpt_method_t method);
void chkpt_destroy(chkpt_manager_t *mgr);

/* Basic checkpoint operations */
int  chkpt_save(chkpt_manager_t *mgr);
int  chkpt_restore(chkpt_manager_t *mgr, uint32_t sequence);
int  chkpt_restore_latest(chkpt_manager_t *mgr);

/* HPC checkpoint: write restart files (latest + backup) */
int  chkpt_set_restart_dir(chkpt_manager_t *mgr, const char *dir);
int  chkpt_set_backup_dir(chkpt_manager_t *mgr, const char *dir);

/* MTBF-aware: checkpoint interval ∝ √(2*C/M) */
int  chkpt_mtbf_init(chkpt_mtbf_strategy_t *s, double mtbf, double ckpt_time);
double chkpt_mtbf_optimal_interval(chkpt_mtbf_strategy_t *s);
bool chkpt_mtbf_should_checkpoint(chkpt_mtbf_strategy_t *s, double elapsed);

/* Multi-level: local SSD (fast) + parallel FS (safe) */
int  chkpt_add_level(chkpt_manager_t *mgr, chkpt_level_t level,
                     const char *path, uint32_t max_files,
                     double bandwidth_mbps);

/* SCR: partner save, XOR encoding */
int  chkpt_scr_add_partner(chkpt_manager_t *mgr, uint32_t partner_rank,
                           const char *host);
int  chkpt_scr_enable_xor(chkpt_manager_t *mgr, uint32_t group_size);

/* C/R: DMTCP, BLCR (process-level) */
int  chkpt_set_dmtcp(chkpt_manager_t *mgr, const char *coordinator,
                     const char *chkpt_dir);
int  chkpt_set_blcr(chkpt_manager_t *mgr, const char *chkpt_dir,
                    uint32_t interval_sec);

/* Application-level vs system-level checkpoint */
int  chkpt_set_app_callback(chkpt_manager_t *mgr,
                            void *(*save)(void *, uint32_t),
                            int   (*restore)(void *, void *, uint32_t),
                            void *ctx);

/* Stats */
void chkpt_print_stats(chkpt_manager_t *mgr);
const char *chkpt_method_name(chkpt_method_t m);
const char *chkpt_level_name(chkpt_level_t l);

#ifdef __cplusplus
}
#endif

#endif /* CHECKPOINT_STRATEGY_H */
