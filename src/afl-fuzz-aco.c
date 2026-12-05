/*
   american fuzzy lop++ - ACO mutation operator scheduling extension
 */

#include "afl-fuzz.h"
#include "afl-aco.h"
#include <math.h>
#include <string.h>
enum {
  MUT_FLIPBIT = 0,
  MUT_INTERESTING8,
  MUT_INTERESTING16,
  MUT_INTERESTING16BE,
  MUT_INTERESTING32,
  MUT_INTERESTING32BE,
  MUT_ARITH8_,
  MUT_ARITH8,
  MUT_ARITH16_,
  MUT_ARITH16BE_,
  MUT_ARITH16,
  MUT_ARITH16BE,
  MUT_ARITH32_,
  MUT_ARITH32BE_,
  MUT_ARITH32,
  MUT_ARITH32BE,
  MUT_RAND8,
  MUT_CLONE_COPY,
  MUT_CLONE_FIXED,
  MUT_OVERWRITE_COPY,
  MUT_OVERWRITE_FIXED,
  MUT_BYTEADD,
  MUT_BYTESUB,
  MUT_FLIP8,
  MUT_SWITCH,
  MUT_DEL,
  MUT_SHUFFLE,
  MUT_DELONE,
  MUT_INSERTONE,
  MUT_ASCIINUM,
  MUT_INSERTASCIINUM,
  MUT_EXTRA_OVERWRITE,
  MUT_EXTRA_INSERT,
  MUT_AUTO_EXTRA_OVERWRITE,
  MUT_AUTO_EXTRA_INSERT,
  MUT_SPLICE_OVERWRITE,
  MUT_SPLICE_INSERT,
};

#define ACO_PHEROMONE_INITIAL 1.0
#define ACO_ALPHA_DEFAULT 1.0
#define ACO_BETA_DEFAULT 1.5
#define ACO_EVAPORATION_DEFAULT 0.0001
#define ACO_REWARD_BIG_DEFAULT 5.0
#define ACO_REWARD_SMALL_DEFAULT 1.0
#define ACO_PHEROMONE_MIN_DEFAULT 0.1
#define ACO_PHEROMONE_MAX_DEFAULT 100.0

static double aco_rand_unit(u64 rand_val) {

  return (double)(rand_val % 1000000) / 1000000.0;

}

static double aco_heuristic(aco_state_t *aco, u32 op_idx) {

  if (aco->recent_history)
    return (aco->recent_hits[op_idx] + 1.0) / (aco->recent_tries[op_idx] + 2.0);
  if (!aco->heuristic_tries[op_idx]) { return 0.5; }
  return (double)aco->heuristic_hits[op_idx] /
         (double)aco->heuristic_tries[op_idx];

}

static double parameter(const char *name, double fallback, u8 allow_one) {
  const char *raw = getenv(name); if (!raw) return fallback;
  char *end; double v = strtod(raw, &end);
  if (!*raw || *end || !isfinite(v) || v < 0 || (allow_one ? v > 1 : v >= 1))
    FATAL("Invalid %s", name);
  return v;
}

void aco_reset_sequence(aco_state_t *aco) {
  aco->current_path.length = 0; aco->current_operator = ACO_START_NODE;
}

void aco_init(aco_state_t *aco) {

  if (!aco) { return; }

  memset(aco, 0, sizeof(aco_state_t));

  aco->pheromone_initial = ACO_PHEROMONE_INITIAL;
  aco->alpha = ACO_ALPHA_DEFAULT;
  aco->beta = ACO_BETA_DEFAULT;
  aco->evaporation_rate = parameter("AFL_ACO_RHO", ACO_EVAPORATION_DEFAULT, 0);
  aco->exploration_epsilon = parameter("AFL_ACO_EPSILON", 0, 1);
  aco->history_gamma = parameter("AFL_ACO_GAMMA", 0.999, 0);
  aco->recent_history = getenv("AFL_ACO_RECENT") && atoi(getenv("AFL_ACO_RECENT"));
  aco->no_evaporation = getenv("AFL_NO_EVAPORATION") != NULL;
  aco->reward_big = ACO_REWARD_BIG_DEFAULT;
  aco->reward_small = ACO_REWARD_SMALL_DEFAULT;
  aco->min_pheromone = ACO_PHEROMONE_MIN_DEFAULT;
  aco->max_pheromone = ACO_PHEROMONE_MAX_DEFAULT;
  aco->cooperative = getenv("AFL_COOP_GROUP") != NULL;
  if (aco->cooperative) {
    int role = coop_role();
    aco->base_local_weight = parameter("AFL_ACO_LOCAL_WEIGHT", role == 0 ? .2 : role == 1 ? .6 : .8, 1);
    aco->local_weight = aco->base_local_weight;
    aco->max_local_weight = parameter("AFL_ACO_MAX_LOCAL_WEIGHT", .95, 1);
    if (aco->max_local_weight < aco->base_local_weight) FATAL("ACO max local weight below base");
    const char *threshold = getenv("AFL_ACO_DELTA_THRESHOLD");
    char *threshold_end=NULL;
    aco->sync_threshold = threshold ? strtod(threshold, &threshold_end) : 50;
    if ((threshold && (!*threshold || *threshold_end)) || !isfinite(aco->sync_threshold) || aco->sync_threshold <= 0)
      FATAL("Invalid ACO delta threshold");
    aco->last_discovery_ns = coop_now_ns();
    /* A private recent-history heuristic is part of local divergence. */
    if (!getenv("AFL_ACO_RECENT")) aco->recent_history = 1;
  }

  for (u32 i = 0; i <= ACO_OP_NUM; ++i) {
    for (u32 j = 0; j < ACO_OP_NUM; ++j) {
      aco->pheromone[i][j] = aco->pheromone_initial;
    }
  }

  aco->current_operator = ACO_START_NODE;
  aco->initialized = 1;
  aco->enabled = 1;

}

u32 aco_choose_operator(aco_state_t *aco, u64 rand_val) {

  if (!aco || !aco->initialized || !aco->enabled) { return 0; }

  u32 prev = ACO_START_NODE;
  if (aco->current_path.length) prev = aco->current_operator;

  double probabilities[ACO_OP_NUM];
  double sum_prob = 0.0;

  for (u32 i = 0; i < ACO_OP_NUM; ++i) {
    double tau = aco->pheromone[prev][i];
    if (aco->cooperative && aco->have_global)
      tau = (1 - aco->local_weight) * aco->global_pheromone[prev][i]
            + aco->local_weight * tau;
    double eta = aco_heuristic(aco, i);
    double p = pow(tau, aco->alpha) * pow(eta + 0.001, aco->beta);

    probabilities[i] = p;
    sum_prob += p;
  }

  u32 selected = 0;
  if (sum_prob < 1e-9) {
    selected = rand_val % ACO_OP_NUM;
  } else {
    if (aco->exploration_epsilon > 0) {
      for (u32 i = 0; i < ACO_OP_NUM; i++)
        probabilities[i] = (1 - aco->exploration_epsilon) * probabilities[i] / sum_prob
                           + aco->exploration_epsilon / ACO_OP_NUM;
      sum_prob = 1;
    }
    double dart = aco_rand_unit(rand_val) * sum_prob;
    double cumulative = 0.0;

    for (u32 i = 0; i < ACO_OP_NUM; ++i) {
      cumulative += probabilities[i];
      if (dart <= cumulative) {
        selected = i;
        break;
      }
    }
  }

  aco->heuristic_tries[selected]++;
  aco->total_selected++;
  aco->current_operator = selected;

  if (aco->current_path.length < ACO_MAX_STACK) {
    aco->current_path.path[aco->current_path.length++] = selected;
  }

  return selected;

}

void aco_notify_feedback(aco_state_t *aco, u8 reward_level) {

  if (!aco || !aco->initialized) { return; }

  u32 len = aco->current_path.length;
  aco->current_path.length = 0;
  aco->iteration++;

  if (aco->recent_history) {
    for (u32 i = 0; i < ACO_OP_NUM; i++) {
      aco->recent_hits[i] *= aco->history_gamma;
      aco->recent_tries[i] *= aco->history_gamma;
    }
    for (u32 i = 0; i < len; i++) {
      u32 op = aco->current_path.path[i]; aco->recent_tries[op]++;
      if (reward_level) aco->recent_hits[op]++;
    }
  }
  if (!aco->no_evaporation)
    for (u32 i = 0; i <= ACO_OP_NUM; i++)
      for (u32 j = 0; j < ACO_OP_NUM; j++)
        aco->pheromone[i][j] = fmax(aco->min_pheromone,
            aco->pheromone[i][j] * (1 - aco->evaporation_rate));
  if (!reward_level || !len) { return; }

  double reward = reward_level == 2 ? aco->reward_big : aco->reward_small;
  if (aco->cooperative) {
    aco->delta_reward += reward;
    if (reward_level == 2) aco->last_discovery_ns = coop_now_ns();
  }
  u32 prev = ACO_START_NODE;

  for (u32 i = 0; i < len; ++i) {
    u32 curr = aco->current_path.path[i];
    if (curr >= ACO_OP_NUM) { continue; }

    aco->heuristic_hits[curr]++;

    double new_tau = aco->pheromone[prev][curr] + reward;
    if (new_tau > aco->max_pheromone) { new_tau = aco->max_pheromone; }
    if (new_tau < aco->min_pheromone) { new_tau = aco->min_pheromone; }

    aco->pheromone[prev][curr] = new_tau;
    if (aco->cooperative) aco->delta[prev][curr] += reward;
    prev = curr;
  }

  aco->total_rewarded++;

}

void aco_update(aco_state_t *aco, u32 op_index, u8 found_new) {

  (void)op_index;
  aco_notify_feedback(aco, found_new ? 2 : 0);

}

void aco_get_summary(aco_state_t *aco, char *buf, u32 max_len) {

  if (!aco || !buf || !max_len) { return; }

  snprintf(buf, max_len,
           "ACO[iter=%llu selected=%llu rewarded=%llu last=%u]",
           (unsigned long long)aco->iteration,
           (unsigned long long)aco->total_selected,
           (unsigned long long)aco->total_rewarded,
           (unsigned int)aco->current_operator);

}

u32 aco_op_to_mut(u32 aco_op, u64 rand_val, u32 out_mut[3]) {

  if (!out_mut) { return 0; }

  switch (aco_op) {

    case ACO_FLIP_1:
    case ACO_FLIP_2:
    case ACO_FLIP_4:
    case ACO_FLIP_16:
    case ACO_FLIP_32:
      out_mut[0] = MUT_FLIPBIT;
      return 1;

    case ACO_FLIP_8:
      out_mut[0] = MUT_FLIP8;
      return 1;

    case ACO_ARITH_8:
      out_mut[0] = (rand_val & 1) ? MUT_ARITH8 : MUT_ARITH8_;
      return 1;

    case ACO_ARITH_16: {
      u8 be = rand_val & 1;
      u8 add = (rand_val >> 1) & 1;
      out_mut[0] = add ? (be ? MUT_ARITH16BE : MUT_ARITH16)
                       : (be ? MUT_ARITH16BE_ : MUT_ARITH16_);
      return 1;
    }

    case ACO_ARITH_32: {
      u8 be = rand_val & 1;
      u8 add = (rand_val >> 1) & 1;
      out_mut[0] = add ? (be ? MUT_ARITH32BE : MUT_ARITH32)
                       : (be ? MUT_ARITH32BE_ : MUT_ARITH32_);
      return 1;
    }

    case ACO_INTEREST_8:
      out_mut[0] = MUT_INTERESTING8;
      return 1;

    case ACO_INTEREST_16:
      out_mut[0] = (rand_val & 1) ? MUT_INTERESTING16BE : MUT_INTERESTING16;
      return 1;

    case ACO_INTEREST_32:
      out_mut[0] = (rand_val & 1) ? MUT_INTERESTING32BE : MUT_INTERESTING32;
      return 1;

    case ACO_EXTRAS:
      switch (rand_val % 4) {
        case 0: out_mut[0] = MUT_EXTRA_OVERWRITE; break;
        case 1: out_mut[0] = MUT_EXTRA_INSERT; break;
        case 2: out_mut[0] = MUT_AUTO_EXTRA_OVERWRITE; break;
        default: out_mut[0] = MUT_AUTO_EXTRA_INSERT; break;
      }
      return 1;

    case ACO_BLK_DEL:
      out_mut[0] = (rand_val & 1) ? MUT_DELONE : MUT_DEL;
      return 1;

    case ACO_BLK_INS:
      out_mut[0] = (rand_val & 1) ? MUT_CLONE_COPY : MUT_CLONE_FIXED;
      return 1;

    case ACO_BLK_OVER:
      out_mut[0] = (rand_val & 1) ? MUT_OVERWRITE_COPY : MUT_OVERWRITE_FIXED;
      return 1;

    case ACO_SPLICE:
      out_mut[0] = (rand_val & 1) ? MUT_SPLICE_INSERT : MUT_SPLICE_OVERWRITE;
      return 1;

    default:
      out_mut[0] = MUT_FLIPBIT;
      return 1;

  }

}



