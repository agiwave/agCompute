/**
 * @file cpu_dispatch.h
 * @brief CPU backend kernel dispatch registration (internal)
 */
#ifndef ACE_CPU_DISPATCH_H
#define ACE_CPU_DISPATCH_H

#ifdef __cplusplus
extern "C" {
#endif

void cpu_dispatch_register(void);
void cpu_dispatch_unregister(void);

/* Enable block-level dispatch when a kernel uses ACE_SHARED/BARRIER. */
void cpu_dispatch_set_blocked(int blocked);

/* Lightweight generation barrier for CPU software-SIMT teams (OPT-B18).
 * libgomp's #pragma omp barrier can cost >100 us per call on Windows; a
 * seq_cst atomic generation barrier with an OS yield cuts this by >20x while
 * preserving full block-wide barrier semantics for BARRIER() and ACE_SHARED. */
typedef struct {
    int arrived;
    char pad0[60];
    int generation;
    char pad1[60];
    int team_size;
} cpu_block_barrier_t;

void cpu_block_barrier_wait(cpu_block_barrier_t* b);

/* Returns the active barrier for the calling OpenMP worker thread, or NULL
 * when the thread is outside a blocked dispatch (then fall back to omp barrier). */
cpu_block_barrier_t* cpu_dispatch_barrier_ctx(void);

#ifdef __cplusplus
}
#endif

#endif /* ACE_CPU_DISPATCH_H */
