/* Shared consensus is opt-in and scoped by an explicit target/run group. */
#ifndef AFL_COOP_H
#define AFL_COOP_H
#include "types.h"
#include <stdio.h>
typedef struct afl_state afl_state_t;
struct coop_state;
u64 coop_now_ns(void);
u64 coop_hash(const char *);
int coop_role(void);
void coop_prefix(char *, size_t);
void coop_start(afl_state_t *);
void coop_tick(afl_state_t *, u8);
void coop_finish(afl_state_t *);
void coop_destroy(afl_state_t *);
void coop_stats(afl_state_t *, FILE *);
#endif
