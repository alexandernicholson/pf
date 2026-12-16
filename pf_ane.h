#ifndef PF_ANE_H
#define PF_ANE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const int32_t *ids;
    size_t n;
} AneDoc;

/* Initialize the Apple Neural Engine fast-path PII screener from model_dir.
 * mode: "strict" (default), "ultra", or "fast".
 * custom_thresh: if > -900.0f, overrides the calibrated logit threshold.
 * Returns 1 if ANE screener assets exist and loaded cleanly, 0 otherwise. */
int  ane_init(const char *model_dir, const char *mode, float custom_thresh, int preload_b16);

/* Screen ndoc tokenized documents on ANE.
 * flags_out[d] = 1 if doc d is flagged for 1.5B MoE redaction, 0 if clean.
 * scores_out (optional, may be NULL) receives max any_pii logit per doc. */
void ane_screen_docs(const AneDoc *docs, size_t ndoc, uint8_t *flags_out, float *scores_out);

/* Print ANE screener statistics to stderr. */
void ane_print_stats(void);

#ifdef __cplusplus
}
#endif

#endif /* PF_ANE_H */
