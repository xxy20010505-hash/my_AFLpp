/* AFL_revision actor/learner integration; backend ownership stays private. */
#ifndef _AFL_MLP_H
#define _AFL_MLP_H
#include "types.h"
#include <stdio.h>
#define MLP_FEATURE_DIM 6
typedef struct afl_state afl_state_t;
struct queue_entry;
struct mlp_backend;
typedef struct mlp_state {
  u8 enabled, model_loaded, started;
  char *model_path, *redis_host;
  int redis_port;
  struct mlp_backend *backend;
  u64 total_scored, total_selected, total_rejected, total_feedback;
  u64 forward_count, inference_errors, adopted_models;
  u64 inference_ns, feedback_ns, adopt_ns;
  double last_mean, last_std, last_score;
  u32 mc_samples;
  double mc_lambda;
  u8 cooperative, no_dropout;
  u64 actor_seed, rng_state;
  double preference[6], preference_strength, last_base_score, last_bias;
} mlp_state_t;
void mlp_init(mlp_state_t *, const char *, const char *, int);
void mlp_start(afl_state_t *);
void mlp_extract_features(afl_state_t *, struct queue_entry *, float[6]);
u8 mlp_should_fuzz(afl_state_t *, struct queue_entry *);
void mlp_feedback_seed(afl_state_t *, struct queue_entry *, u8);
void mlp_write_stats(afl_state_t *, FILE *);
void mlp_deinit(mlp_state_t *);
#endif
