/* Revision MLP: active sessions belong to the actor. Candidates and retired
   sessions move across atomic mailboxes; loading/freeing runs in the loader.
   The two threads never share a hiredis connection. */
#include "afl-fuzz.h"
#include <hiredis/hiredis.h>
#include <onnxruntime_c_api.h>
#include <pthread.h>
#include <stdatomic.h>
#include <spawn.h>
#include <sys/wait.h>
#include <time.h>
#include <math.h>
extern char **environ;
typedef struct mlp_model { OrtSession *session; char *version; u8 masked; } mlp_model;
struct mlp_backend {
  const OrtApi *api; OrtEnv *env; OrtSessionOptions *options;
  OrtMemoryInfo *memory; mlp_model *active;
  _Atomic(mlp_model *) pending, retired;
  atomic_int stop;
  atomic_ullong loaded, load_errors, load_ns, version_checks;
  pthread_t loader; u8 loader_started;
  redisContext *feedback; u64 reconnect_ns; pid_t learner;
  char queue_key[192], model_key[192], version_key[192];
  char *script, *log; mlp_state_t *owner;
};
static u64 now_ns(void) {
  struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
  return (u64)t.tv_sec * 1000000000ULL + t.tv_nsec;
}
static u64 env_uint(const char *name, u64 fallback) {
  const char *s = getenv(name); if (!s) return fallback;
  char *end; errno=0; unsigned long long n = strtoull(s, &end, 10);
  if (!*s || *s == '-' || *end || errno==ERANGE) FATAL("Invalid %s", name);
  return n;
}
static double env_double(const char *name, double fallback) {
  const char *s = getenv(name); if (!s) return fallback;
  char *end; double n = strtod(s, &end);
  if (!*s || *end || !isfinite(n) || n < 0) FATAL("Invalid %s", name);
  return n;
}
static int ort_ok(struct mlp_backend *b, OrtStatus *s) {
  if (!s) return 1;
  fprintf(stderr, "[MLP] ONNX: %s\n", b->api->GetErrorMessage(s));
  b->api->ReleaseStatus(s); return 0;
}
static redisContext *connect_redis(mlp_state_t *m) {
  struct timeval timeout = {0, 200000};
  redisContext *c = redisConnectWithTimeout(m->redis_host, m->redis_port, timeout);
  if (c && (c->err || redisSetTimeout(c, timeout) != REDIS_OK)) { redisFree(c); c = NULL; }
  return c;
}
static void release_model(struct mlp_backend *b, mlp_model *m) {
  if (!m) return;
  b->api->ReleaseSession(m->session); free(m->version); free(m);
}
static double private_random(u64 *state) {
  u64 x=*state; x^=x>>12; x^=x<<25; x^=x>>27; *state=x;
  return ((x*2685821657736338717ULL)>>11) * (1.0/9007199254740992.0);
}
static int forward(struct mlp_backend *b, mlp_model *m, float f[6], float *value, u64 *rng) {
  OrtValue *in[3] = {NULL,NULL,NULL}, *out = NULL;
  const char *ins[] = {"input","mask1","mask2"}, *outs[] = {"output"};
  int64_t shapes[3][2]={{1,6},{1,64},{1,32}};
  float mask1[64],mask2[32]; float *buffers[]={f,mask1,mask2};
  size_t count_in=m->masked?3:1;
  if(m->masked) {
    for(int i=0;i<64;i++)mask1[i]=b->owner->no_dropout?1:(private_random(rng)<.2?0:1.25f);
    for(int i=0;i<32;i++)mask2[i]=b->owner->no_dropout?1:(private_random(rng)<.2?0:1.25f);
  }
  int good=1;
  for(size_t i=0;i<count_in && good;i++)good=ort_ok(b,b->api->CreateTensorWithDataAsOrtValue(b->memory,
      buffers[i],shapes[i][1]*sizeof(float),shapes[i],2,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&in[i]));
  if (good) good = ort_ok(b, b->api->Run(m->session, NULL, ins,
      (const OrtValue *const *)in, count_in, outs, 1, &out));
  OrtTensorTypeAndShapeInfo *info = NULL;
  ONNXTensorElementDataType type; size_t count = 0; float *p = NULL;
  if (good) good = ort_ok(b, b->api->GetTensorTypeAndShape(out, &info));
  if (good) good = ort_ok(b, b->api->GetTensorElementType(info, &type));
  if (good) good = ort_ok(b, b->api->GetTensorShapeElementCount(info, &count));
  if (good) good = type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && count == 1;
  if (good) good = ort_ok(b, b->api->GetTensorMutableData(out, (void **)&p));
  if (good) { *value = p[0]; good = isfinite(*value) && *value >= 0 && *value <= 1; }
  if (info) b->api->ReleaseTensorTypeAndShapeInfo(info);
  for(size_t i=0;i<count_in;i++)if(in[i])b->api->ReleaseValue(in[i]);
  if (out) b->api->ReleaseValue(out);
  return good;
}
static mlp_model *load_model(struct mlp_backend *b, const char *bytes,
                              size_t len, const char *version) {
  u64 start = now_ns(); mlp_model *m = calloc(1, sizeof(*m)); if (!m) return NULL;
  OrtStatus *s = bytes ? b->api->CreateSessionFromArray(b->env, bytes, len, b->options, &m->session)
                      : b->api->CreateSession(b->env, b->owner->model_path, b->options, &m->session);
  float f[6] = {0}, value; size_t inputs=0; u64 validation_rng=1;
  int valid=ort_ok(b,s);
  if(valid)valid=ort_ok(b,b->api->SessionGetInputCount(m->session,&inputs));
  m->masked=inputs==3;
  if(valid)valid=(inputs==1 || inputs==3) && (!b->owner->cooperative || m->masked);
  if (!valid || !forward(b, m, f, &value, &validation_rng)) {
    if (m->session) b->api->ReleaseSession(m->session);
    free(m); atomic_fetch_add(&b->load_errors, 1); return NULL;
  }
  m->version = strdup(version);
  if (!m->version) { release_model(b, m); return NULL; }
  atomic_fetch_add(&b->load_ns, now_ns() - start);
  atomic_fetch_add(&b->loaded, 1); return m;
}
static void *loader_main(void *arg) {
  struct mlp_backend *b = arg; mlp_state_t *m = b->owner;
  redisContext *c = NULL; char *last = NULL; u64 next_check = 0;
  while (!atomic_load(&b->stop)) {
    release_model(b, atomic_exchange(&b->retired, NULL));
    u64 now = now_ns();
    if (now >= next_check) {
      next_check = now + env_uint("AFL_MODEL_CHECK_MS", 30000) * 1000000ULL;
      if (m->model_path) {
        /* Explicit local model is immutable for this run. */
        if (!last) {
          mlp_model *candidate = load_model(b, NULL, 0, "local");
          if (candidate) { release_model(b, atomic_exchange(&b->pending, candidate)); last = strdup("local"); }
        }
      } else {
        if (!c) c = connect_redis(m);
        if (c) {
          atomic_fetch_add(&b->version_checks, 1);
          redisReply *v = redisCommand(c, "GET %s", b->version_key);
          if (!v) { redisFree(c); c = NULL; }
          else {
            if (v->type == REDIS_REPLY_STRING && (!last || strcmp(last, v->str))) {
              redisReply *r = redisCommand(c, "MGET %s %s", b->model_key, b->version_key);
              if (!r) { redisFree(c); c = NULL; }
              else {
                if (r->type == REDIS_REPLY_ARRAY && r->elements == 2 &&
                    r->element[0]->type == REDIS_REPLY_STRING && r->element[1]->type == REDIS_REPLY_STRING) {
                  mlp_model *candidate = load_model(b, r->element[0]->str, r->element[0]->len, r->element[1]->str);
                  if (candidate) {
                    free(last); last = strdup(candidate->version);
                    release_model(b, atomic_exchange(&b->pending, candidate));
                  }
                }
                freeReplyObject(r);
              }
            }
            freeReplyObject(v);
          }
        }
      }
    }
    struct timespec pause = {0, 100000000}; nanosleep(&pause, NULL);
  }
  if (c) redisFree(c);
  free(last); return NULL;
}
void mlp_init(mlp_state_t *m, const char *path, const char *host, int port) {
  memset(m, 0, sizeof(*m)); m->enabled = 1;
  if (path && *path) m->model_path = ck_strdup((u8 *)path);
  m->redis_host = ck_strdup((u8 *)(host && *host ? host : "127.0.0.1"));
  m->redis_port = port ? port : (int)env_uint("AFL_REDIS_PORT", 6379);
  if (m->redis_port < 1 || m->redis_port > 65535) FATAL("Invalid Redis port");
  u64 samples = getenv("AFL_NO_MC_DROPOUT") ? 1 : env_uint("AFL_MC_SAMPLES", 8);
  if (samples < 1 || samples > 64) FATAL("AFL_MC_SAMPLES must be 1..64");
  m->mc_samples = samples; m->mc_lambda = env_double("AFL_MC_LAMBDA", 1);
  m->cooperative=getenv("AFL_COOP_GROUP")!=NULL;
  m->no_dropout=getenv("AFL_NO_MC_DROPOUT")!=NULL;
  const char *id=getenv("AFL_ACTOR_ID");
  m->actor_seed=env_uint("AFL_ACTOR_SEED",id?coop_hash(id):now_ns()^(u64)getpid());
  m->rng_state=m->actor_seed?m->actor_seed:0x9e3779b97f4a7c15ULL;
  if(m->cooperative) {
    int role=coop_role();
    static const double profiles[3][6]={{1,.2,0,0,0,0},{0,0,.7,1,0,0},{0,0,.2,0,.5,1}};
    memcpy(m->preference,profiles[role],sizeof(m->preference));
    m->preference_strength=env_double("AFL_MLP_PREFERENCE_STRENGTH",.75);
    if(m->preference_strength>4)FATAL("Preference strength must be in [0,4]");
    const char *raw=getenv("AFL_MLP_PREFERENCE");
    if(raw)for(int i=0;i<6;i++) {
      char *end;double v=strtod(raw,&end);
      if(end==raw || !isfinite(v) || fabs(v)>4 || (i<5?*end!=',':*end!=0))FATAL("AFL_MLP_PREFERENCE needs 6 finite values in [-4,4]");
      m->preference[i]=v;raw=end+1;
    }
  }
}
void mlp_start(afl_state_t *afl) {
  mlp_state_t *m = &afl->mlp;
  if (!m->enabled || m->started) return;
  m->started = 1;
  /* Start after target forkservers/calibration, before any backend thread. */
  if (afl->no_forkserver || afl->non_instrumented_mode) {
    WARNF("MLP requires an instrumented forkserver; disabling MLP");
    m->enabled = 0; afl->mlp_enabled = 0; return;
  }
  struct mlp_backend *b = calloc(1, sizeof(*b)); if (!b) PFATAL("MLP allocation");
  m->backend = b; b->owner = m;
  atomic_init(&b->pending, NULL); atomic_init(&b->retired, NULL);
  atomic_init(&b->stop, 0); atomic_init(&b->loaded, 0);
  atomic_init(&b->load_errors, 0); atomic_init(&b->load_ns, 0); atomic_init(&b->version_checks, 0);
  const char *configured_prefix = getenv("AFL_MLP_PREFIX"); char unique[144];
  if (configured_prefix && strlen(configured_prefix) > 140) FATAL("AFL_MLP_PREFIX too long");
  if (m->cooperative) coop_prefix(unique,sizeof(unique));
  else if (configured_prefix) snprintf(unique, sizeof(unique), "%s", configured_prefix);
  else snprintf(unique, sizeof(unique), "mlpaco:%ld:%llu:", (long)getpid(), now_ns());
  const char *prefix = unique;
  snprintf(b->queue_key, sizeof(b->queue_key), "%strain_queue", prefix);
  snprintf(b->model_key, sizeof(b->model_key), "%sglobal_model_main", prefix);
  snprintf(b->version_key, sizeof(b->version_key), "%sglobal_model_version", prefix);
  b->log = alloc_printf("%s/learner.log", afl->out_dir);
  const char *script = getenv("AFL_LEARNER_SCRIPT");
  if (!script) {
    char exe[PATH_MAX]; ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe)-1);
    if (n > 0) { exe[n] = 0; char *slash = strrchr(exe, '/'); if (slash) *slash = 0; }
    else snprintf(exe, sizeof(exe), ".");
    b->script = alloc_printf("%s/utils/afl-mlp-learner.py", exe);
  } else b->script = ck_strdup((u8 *)script);
  /* Cooperative actors use one explicitly launched central learner. */
  if (!m->cooperative && !getenv("AFL_MLP_NO_LEARNER") && !m->model_path) {
    if (access(b->script, R_OK)) FATAL("Learner not found: %s (set AFL_LEARNER_SCRIPT)", b->script);
    setenv("AFL_MLP_PREFIX", prefix, 1); setenv("AFL_MLP_REDIS_HOST", m->redis_host, 1);
    char port[16]; snprintf(port, sizeof(port), "%d", m->redis_port); setenv("AFL_MLP_REDIS_PORT", port, 1);
    posix_spawn_file_actions_t actions; posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO,
        getenv("AFL_LEARNER_LOG") ? getenv("AFL_LEARNER_LOG") : b->log, O_WRONLY | O_CREAT | O_APPEND, 0600);
    posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO);
    /* Do not let Python keep target forkserver pipes alive after the actor exits. */
#if defined(__GLIBC__) && __GLIBC_PREREQ(2, 34)
    posix_spawn_file_actions_addclosefrom_np(&actions, 3);
#endif
    const char *python = getenv("AFL_MLP_PYTHON"); if (!python) python = "python3";
    char *argv[] = {(char *)python, "-u", b->script, NULL};
    int rc = posix_spawnp(&b->learner, python, &actions, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    if (rc) FATAL("Could not start learner: %s", strerror(rc));
  }
  b->api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  if (!b->api || !ort_ok(b, b->api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "mlpaco", &b->env)) ||
      !ort_ok(b, b->api->CreateSessionOptions(&b->options)) ||
      !ort_ok(b, b->api->SetSessionGraphOptimizationLevel(b->options, ORT_DISABLE_ALL)) ||
      !ort_ok(b, b->api->DisableMemPattern(b->options)) || !ort_ok(b, b->api->DisableCpuMemArena(b->options)) ||
      !ort_ok(b, b->api->SetIntraOpNumThreads(b->options, 1)) || !ort_ok(b, b->api->SetInterOpNumThreads(b->options, 1)) ||
      !ort_ok(b, b->api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &b->memory))) FATAL("ONNX initialization failed");
  int rc = pthread_create(&b->loader, NULL, loader_main, b);
  if (rc) FATAL("Could not start model loader: %s", strerror(rc));
  b->loader_started = 1;
  OKF("Revision MLP: MC=%u, lambda=%.2f, Redis prefix=%s", m->mc_samples, m->mc_lambda, prefix);
}
void mlp_extract_features(afl_state_t *afl, struct queue_entry *q, float f[6]) {
  (void)afl;
  f[0] = log10((double)q->exec_us + 1); f[1] = log10((double)q->len + 1);
  f[2] = log10((double)q->bitmap_size + 1); f[3] = q->depth; f[4] = q->handicap;
  /* AFL++ n_fuzz_entry is a bitmap index, NOT the revision per-seed counter. */
  double uses = q->mlp_fuzz_count, ratio = uses / 50.0;
  f[5] = log10(uses + 1) / (1 + ratio * ratio);
}
static void adopt(mlp_state_t *m) {
  struct mlp_backend *b = m->backend; u64 start = now_ns();
  if (!atomic_load(&b->retired)) {
    mlp_model *next = atomic_exchange(&b->pending, NULL);
    if (next) {
      mlp_model *old = b->active; b->active = next;
      atomic_store(&b->retired, old); m->adopted_models++; m->model_loaded = 1;
    }
  }
  m->adopt_ns += now_ns() - start;
}
u8 mlp_should_fuzz(afl_state_t *afl, struct queue_entry *q) {
  mlp_state_t *m = &afl->mlp;
  if (!m->enabled || !m->backend) return 1;
  struct mlp_backend *b = m->backend; adopt(m); m->total_scored++;
  u8 selected = 1;
  if (afl->fsrv.total_execs >= env_uint("AFL_NN_WARMUP_EXECS", 50000) &&
      afl->fsrv.total_execs > 20000) afl->skip_deterministic = 1;
  if (afl->fsrv.total_execs >= env_uint("AFL_NN_WARMUP_EXECS", 50000) && b->active) {
    float f[6]; mlp_extract_features(afl, q, f);
    u64 start = now_ns(); double mean = 0, m2 = 0; int good = 1;
    for (u32 i = 0; i < m->mc_samples; ++i) {
      float value; m->forward_count++;
      if (!forward(b, b->active, f, &value, &m->rng_state)) { m->inference_errors++; good = 0; break; }
      double delta = value - mean; mean += delta / (i + 1); m2 += delta * (value - mean);
    }
    m->inference_ns += now_ns() - start;
    if (good) {
      double std = m->mc_samples > 1 ? sqrt(fmax(0, m2 / (m->mc_samples - 1))) : 0;
      double score = fmin(1, fmax(0, mean + m->mc_lambda * std));
      m->last_base_score=score; m->last_bias=0;
      if(m->cooperative) {
        /* Post-logit steering preserves the trained input distribution. */
        double g[6]={-f[0]/(1+f[0]),-f[1]/(1+f[1]),f[2]/(1+f[2]),
                      f[3]/(10+f[3]),f[4]/(10+f[4]),1/(1+q->mlp_fuzz_count/50.0)};
        for(int i=0;i<6;i++)m->last_bias+=m->preference[i]*g[i]*m->preference_strength;
        double p=fmin(1-1e-7,fmax(1e-7,score));
        score=1/(1+exp(-(log(p/(1-p))+m->last_bias)));
      }
      m->last_mean = mean; m->last_std = std; m->last_score = score;
      double random = rand_below(afl, 10000) / 10000.0;
      selected = random < 0.05 || score > random;
    }
  }
  if (selected) m->total_selected++; else m->total_rejected++;
  return selected;
}
void mlp_feedback_seed(afl_state_t *afl, struct queue_entry *q, u8 found) {
  mlp_state_t *m = &afl->mlp; struct mlp_backend *b = m->backend;
  if (!m->enabled || !b) return;
  u64 start = now_ns();
  if (!b->feedback && start >= b->reconnect_ns) {
    b->feedback = connect_redis(m); b->reconnect_ns = start + 1000000000ULL;
  }
  if (!b->feedback) return;
  float f[6]; mlp_extract_features(afl, q, f);
  char msg[256]; snprintf(msg, sizeof(msg), "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f|%u", f[0], f[1], f[2], f[3], f[4], f[5], !!found);
  redisReply *r = redisCommand(b->feedback, "RPUSH %s %s", b->queue_key, msg);
  if (r) { if (r->type == REDIS_REPLY_INTEGER) m->total_feedback++; freeReplyObject(r); }
  else { redisFree(b->feedback); b->feedback = NULL; }
  m->feedback_ns += now_ns() - start;
}
void mlp_write_stats(afl_state_t *afl, FILE *f) {
  mlp_state_t *m = &afl->mlp; struct mlp_backend *b = m->backend;
  fprintf(f,"mlp_actor_seed    : %llu\nmlp_preference_bias: %.8f\nmlp_base_score    : %.8f\nmlp_explicit_masks: %u\n",
      m->actor_seed,m->last_bias,m->last_base_score,b && b->active?b->active->masked:0);
  fprintf(f, "total_skipped     : %llu\nmlp_selected      : %llu\nmlp_decisions     : %llu\n"
      "mlp_feedback      : %llu\nmlp_forwards      : %llu\nmlp_models        : %llu\n"
      "mlp_errors        : %llu\nmlp_last_mean     : %.8f\nmlp_last_std      : %.8f\n"
      "mlp_last_score    : %.8f\nmlp_model_version : %s\n"
      "mlp_inference_ns  : %llu\nmlp_feedback_ns   : %llu\nmlp_adopt_ns      : %llu\n",
      m->total_rejected, m->total_selected, m->total_scored, m->total_feedback,
      m->forward_count, m->adopted_models, m->inference_errors, m->last_mean,
      m->last_std, m->last_score, b && b->active ? b->active->version : "none",
      m->inference_ns, m->feedback_ns, m->adopt_ns);
  fprintf(f, "mlp_load_errors   : %llu\nmlp_loaded_models : %llu\nmlp_model_load_ns : %llu\n"
      "aco_selected      : %llu\naco_rewarded      : %llu\naco_iterations    : %llu\n",
      b ? (u64)atomic_load(&b->load_errors) : 0, b ? (u64)atomic_load(&b->loaded) : 0,
      b ? (u64)atomic_load(&b->load_ns) : 0, afl->aco.total_selected, afl->aco.total_rewarded, afl->aco.iteration);
}
void mlp_deinit(mlp_state_t *m) {
  struct mlp_backend *b = m->backend;
  if (b) {
    atomic_store(&b->stop, 1); if (b->loader_started) pthread_join(b->loader, NULL);
    if (b->learner > 0 && waitpid(b->learner, NULL, WNOHANG) == 0) {
      kill(b->learner, SIGTERM);
      for (int i = 0; i < 50; i++) {
        if (waitpid(b->learner, NULL, WNOHANG) != 0) { b->learner = 0; break; }
        usleep(20000);
      }
      if (b->learner) { kill(b->learner, SIGKILL); waitpid(b->learner, NULL, 0); }
    }
    release_model(b, b->active); release_model(b, atomic_exchange(&b->pending, NULL));
    release_model(b, atomic_exchange(&b->retired, NULL));
    if (b->feedback) redisFree(b->feedback);
    if (b->memory) b->api->ReleaseMemoryInfo(b->memory);
    if (b->options) b->api->ReleaseSessionOptions(b->options);
    if (b->env) b->api->ReleaseEnv(b->env);
    ck_free(b->script); ck_free(b->log); free(b); m->backend = NULL;
  }
  ck_free(m->model_path); ck_free(m->redis_host);
  m->model_path = m->redis_host = NULL; m->enabled = 0;
}
