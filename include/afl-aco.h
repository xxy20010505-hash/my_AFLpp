/*
   american fuzzy lop++ - ACO mutation operator scheduling extension

   State-based 2D Ant Colony Optimization API for the havoc stage.
 */

#ifndef _AFL_ACO_H
#define _AFL_ACO_H

#include "types.h"

#define ACO_OP_NUM 17
#define ACO_START_NODE ACO_OP_NUM
#define ACO_MAX_STACK 128

enum {
  ACO_FLIP_1 = 0,
  ACO_FLIP_2,
  ACO_FLIP_4,
  ACO_FLIP_8,
  ACO_FLIP_16,
  ACO_FLIP_32,
  ACO_ARITH_8,
  ACO_ARITH_16,
  ACO_ARITH_32,
  ACO_INTEREST_8,
  ACO_INTEREST_16,
  ACO_INTEREST_32,
  ACO_EXTRAS,
  ACO_BLK_DEL,
  ACO_BLK_INS,
  ACO_BLK_OVER,
  ACO_SPLICE,
};

typedef struct aco_path_state {
  u32 path[ACO_MAX_STACK];
  u32 length;
} aco_path_state_t;

typedef struct aco_state {
  double pheromone[ACO_OP_NUM + 1][ACO_OP_NUM];
  u64    heuristic_hits[ACO_OP_NUM];
  u64    heuristic_tries[ACO_OP_NUM];

  aco_path_state_t current_path;

  u64 iteration;
  u64 total_selected;
  u64 total_rewarded;
  u32 current_operator;
  u8  initialized;
  u8  enabled;

  double pheromone_initial;
  double alpha;
  double beta;
  double evaporation_rate;
  double reward_big;
  double reward_small;
  double min_pheromone;
  double max_pheromone;
  double exploration_epsilon, history_gamma;
  double recent_hits[ACO_OP_NUM], recent_tries[ACO_OP_NUM];
  u8 recent_history, no_evaporation;
  u8 cooperative, have_global;
  double global_pheromone[ACO_OP_NUM + 1][ACO_OP_NUM];
  double delta[ACO_OP_NUM + 1][ACO_OP_NUM], delta_reward;
  double local_weight, base_local_weight, max_local_weight;
  double sync_threshold;
  u64 global_version, last_discovery_ns;
} aco_state_t;

void aco_init(aco_state_t *aco);
void aco_reset_sequence(aco_state_t *aco);
u32  aco_choose_operator(aco_state_t *aco, u64 rand_val);
void aco_notify_feedback(aco_state_t *aco, u8 reward_level);
void aco_update(aco_state_t *aco, u32 op_index, u8 found_new);
void aco_get_summary(aco_state_t *aco, char *buf, u32 max_len);
u32  aco_op_to_mut(u32 aco_op, u64 rand_val, u32 out_mut[3]);

#endif
