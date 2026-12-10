#!/usr/bin/env python3
"""Opt-in epoch timing for the existing nnsd CPU/GPU training paths.

Run once from the repository root. Refuses to patch ambiguous source or patch twice.
Activate logging by setting NNSD_BENCH_EPOCHS=1 in the daemon environment.
"""
from pathlib import Path
p = Path('src/nnsd/nn_training.c')
s = p.read_text()
if 'NNSD_BENCH_EPOCHS' in s:
    raise SystemExit('Benchmark timing already present; no changes made')

def replace_once(old, new):
    global s
    matches=s.count(old)
    if matches != 1:
        raise SystemExit(f'Expected exactly one anchor, found {matches}: {old[:65]!r}. Nothing written.')
    s=s.replace(old,new,1)

replace_once('/* ── AllocGradAccum / FreeGradAccum: shared gradAccum on NetStruct ── */', '''/* Epoch timing is disabled unless explicitly requested. */
static int bench_enabled(void) {
    const char *v = getenv("NNSD_BENCH_EPOCHS");
    return v != NULL && strcmp(v, "1") == 0;
}
static double bench_milliseconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}
static void bench_epoch(const char *backend, ThreadStruct *netPtr, double start_ms) {
    if (!bench_enabled()) return;
    double elapsed = bench_milliseconds() - start_ms;
    int samples = netPtr->fileStructPtr->numInputRows;
    fprintf(stderr, "NNSD_BENCH_EPOCH,%s,%d,%d,%.6f,%.3f\\n",
            backend, netPtr->netID, samples, elapsed,
            elapsed > 0.0 ? 1000.0 * samples / elapsed : 0.0);
}

/* ── AllocGradAccum / FreeGradAccum: shared gradAccum on NetStruct ── */''')
replace_once('''        int   gpu_correct = 0;
        float gpu_sse     = 0.0f;
        if (CudaTrainEpoch(netPtr, ctx, &gpu_correct, &gpu_sse) != 0) {''','''        int   gpu_correct = 0;
        float gpu_sse     = 0.0f;
        double gpu_epoch_start = bench_milliseconds();
        if (CudaTrainEpoch(netPtr, ctx, &gpu_correct, &gpu_sse) != 0) {''')
replace_once('''          LOG_ERROR("CudaTrainEpoch reported a CUDA error — check GPU state");
        }

        pthread_mutex_lock''','''          LOG_ERROR("CudaTrainEpoch reported a CUDA error — check GPU state");
        }
        bench_epoch("gpu", netPtr, gpu_epoch_start);

        pthread_mutex_lock''')
replace_once('''      failedFacts = 0;
      correctFacts = 0;
      sumSquaredError = 0.0;

      for (i = 0;''','''      failedFacts = 0;
      correctFacts = 0;
      sumSquaredError = 0.0;
      double cpu_epoch_start = bench_milliseconds();

      for (i = 0;''')
replace_once('''      } /* end mini-batch loop */

      if (debugWeights) {''','''      } /* end mini-batch loop */
      if (i >= netPtr->fileStructPtr->numInputRows)
        bench_epoch("cpu", netPtr, cpu_epoch_start);

      if (debugWeights) {''')
p.write_text(s)
print('Added opt-in CPU/GPU epoch logging to',p)
