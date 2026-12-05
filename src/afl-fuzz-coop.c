/* Bounded atomic mailboxes: main thread owns local ACO, worker owns Redis.
   Retry batches retain actor-boot ID + sequence; Redis applies each once. */
#include "afl-fuzz.h"
#include <stdatomic.h>
#include <pthread.h>
#include <hiredis/hiredis.h>
#include <math.h>
#define CELLS ((ACO_OP_NUM + 1) * ACO_OP_NUM)
typedef struct coop_packet {
  double values[CELLS]; u64 sequence, version; char epoch[64];
} coop_packet;
struct coop_state {
  _Atomic(coop_packet *) outgoing, incoming;
  atomic_int stop;
  atomic_ullong sent, cells, payload_bytes, retries, errors, pulled;
  pthread_t thread;
  u8 finished;
  char prefix[160], actor[160], host[256]; int port;
  u64 sequence, last_tick_ns, last_flush_ns, interval_ns, max_flush_ns;
  double decay, stagnation_s;
  u64 unsent_cells;
};
/* Validate all arguments before mutating state. Full global evaporation is
   server-time based, not dependent on any actor's execution speed. */
static const char *UPDATE_SCRIPT =
"local seq=tonumber(ARGV[2]); local rho=tonumber(ARGV[3]); "
"if not seq or seq<1 or not rho or rho<0 or rho>1 or #ARGV<5 or (#ARGV-3)%2~=0 then return redis.error_reply('bad batch') end "
"for j=4,#ARGV,2 do local i=tonumber(ARGV[j]); local v=tonumber(ARGV[j+1]); "
"if not i or i%1~=0 or i<0 or i>=306 or not v or v<=0 or v~=v or v==math.huge then return redis.error_reply('bad delta') end end "
"local old=tonumber(redis.call('HGET',KEYS[2],ARGV[1]) or '0'); "
"if old>=seq then return {0,redis.call('HGET',KEYS[1],'_version') or '0'} end "
"local t=redis.call('TIME'); local now=tonumber(t[1])+tonumber(t[2])/1000000; "
"local prev=tonumber(redis.call('HGET',KEYS[1],'_time') or now); local f=math.exp(-rho*math.max(0,now-prev)); "
"if redis.call('HEXISTS',KEYS[1],'_epoch')==0 then redis.call('HSET',KEYS[1],'_epoch',t[1]..'-'..t[2]) end "
"for i=0,305 do local v=tonumber(redis.call('HGET',KEYS[1],tostring(i))) or 1; "
"redis.call('HSET',KEYS[1],tostring(i),math.max(.1,math.min(100,v*f))) end "
"for j=4,#ARGV,2 do local v=tonumber(redis.call('HGET',KEYS[1],ARGV[j])); redis.call('HSET',KEYS[1],ARGV[j],math.min(100,v+tonumber(ARGV[j+1]))) end "
"redis.call('HSET',KEYS[1],'_time',tostring(now)); local v=redis.call('HINCRBY',KEYS[1],'_version',1); "
"redis.call('HSET',KEYS[2],ARGV[1],ARGV[2]); redis.call('EXPIRE',KEYS[1],86400); redis.call('EXPIRE',KEYS[2],86400); return {1,v}";

u64 coop_now_ns(void) {
  struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
  return (u64)t.tv_sec * 1000000000ULL + t.tv_nsec;
}
u64 coop_hash(const char *s) {
  u64 h = 1469598103934665603ULL;
  for (; *s; s++) { h ^= (u8)*s; h *= 1099511628211ULL; }
  return h;
}
int coop_role(void) {
  const char *id = getenv("AFL_ACTOR_ID"), *role = getenv("AFL_MLP_ROLE");
  if (getenv("AFL_COOP_GROUP") && (!id || !*id || strlen(id)>80))
    FATAL("Cooperation requires AFL_ACTOR_ID (1..80 characters)");
  if (role) {
    if (!strcmp(role,"fast")) return 0;
    if (!strcmp(role,"deep")) return 1;
    if (!strcmp(role,"frontier")) return 2;
    FATAL("AFL_MLP_ROLE must be fast, deep or frontier");
  }
  return id ? coop_hash(id)%3 : 0;
}
void coop_prefix(char *out, size_t size) {
  const char *g = getenv("AFL_COOP_GROUP");
  if (!g || !*g || strlen(g)>80) FATAL("AFL_COOP_GROUP must have 1..80 characters");
  for (const char *p=g; *p; p++) if (!isalnum((unsigned char)*p) && *p!='_' && *p!='-')
    FATAL("AFL_COOP_GROUP accepts letters, digits, '_' and '-'");
  snprintf(out,size,"mlpaco:{%s}:",g);
  const char *configured=getenv("AFL_MLP_PREFIX");
  if (configured && strcmp(configured,out)) FATAL("AFL_MLP_PREFIX conflicts with cooperative group");
}
static double number(const char *key, double fallback, double lo, double hi) {
  const char *s=getenv(key); if (!s) return fallback;
  char *end; double v=strtod(s,&end);
  if (!*s || *end || !isfinite(v) || v<lo || v>hi) FATAL("Invalid %s",key);
  return v;
}
static redisContext *connection(struct coop_state *s) {
  struct timeval timeout={0,200000};
  redisContext *c=redisConnectWithTimeout(s->host,s->port,timeout);
  if (c && (c->err || redisSetTimeout(c,timeout)!=REDIS_OK)) {redisFree(c);c=NULL;}
  return c;
}
static redisReply *send_batch(redisContext *c, struct coop_state *s,
                                coop_packet *p, const char *sha) {
  char state[192],ack[192],seq[32],rho[32];
  snprintf(state,sizeof(state),"%saco",s->prefix);snprintf(ack,sizeof(ack),"%saco_ack",s->prefix);
  snprintf(seq,sizeof(seq),"%llu",p->sequence);snprintf(rho,sizeof(rho),"%.9g",s->decay);
  const char *args[8+2*CELLS]={"EVALSHA",sha,"2",state,ack,s->actor,seq,rho};
  char idx[CELLS][8],values[CELLS][32]; int n=8; u64 payload=0,cells=0;
  for (int i=0;i<CELLS;i++) if(p->values[i]>0) {
    snprintf(idx[i],sizeof(idx[i]),"%d",i);snprintf(values[i],sizeof(values[i]),"%.17g",p->values[i]);
    args[n++]=idx[i];args[n++]=values[i];payload+=strlen(idx[i])+strlen(values[i]);cells++;
  }
  redisReply *r=redisCommandArgv(c,n,args,NULL);
  if(r && r->type==REDIS_REPLY_ARRAY && r->elements==2) {
    atomic_fetch_add(&s->sent,1);atomic_fetch_add(&s->cells,cells);
    atomic_fetch_add(&s->payload_bytes,payload);
  }
  return r;
}
static void pull(redisContext *c, struct coop_state *s, char last[96]) {
  char key[192];snprintf(key,sizeof(key),"%saco",s->prefix);
  redisReply *v=redisCommand(c,"HMGET %s _epoch _version",key);
  if(!v)return;
  char tag[96]={0};
  if(v->type==REDIS_REPLY_ARRAY && v->elements==2 && v->element[0]->type==REDIS_REPLY_STRING && v->element[1]->type==REDIS_REPLY_STRING)
    snprintf(tag,sizeof(tag),"%.60s/%.30s",v->element[0]->str,v->element[1]->str);
  freeReplyObject(v);if(!*tag || !strcmp(last,tag))return;
  const char *argv[4+CELLS]={"HMGET",key,"_epoch","_version"};char indices[CELLS][8];
  for(int i=0;i<CELLS;i++){snprintf(indices[i],sizeof(indices[i]),"%d",i);argv[i+4]=indices[i];}
  redisReply *r=redisCommandArgv(c,CELLS+4,argv,NULL);
  if(!r)return;
  int good=r->type==REDIS_REPLY_ARRAY && r->elements==CELLS+2;
  coop_packet *p=calloc(1,sizeof(*p)); if(!p){freeReplyObject(r);return;}
  if(good)good=r->element[0]->type==REDIS_REPLY_STRING && r->element[1]->type==REDIS_REPLY_STRING;
  if(good){snprintf(p->epoch,sizeof(p->epoch),"%.63s",r->element[0]->str);p->version=strtoull(r->element[1]->str,NULL,10);}
  for(int i=0;good && i<CELLS;i++) {
    if(r->element[i+2]->type!=REDIS_REPLY_STRING){good=0;break;}
    char *end;double x=strtod(r->element[i+2]->str,&end);
    if(*end || !isfinite(x) || x<.1 || x>100)good=0;else p->values[i]=x;
  }
  if(good){
    snprintf(last,96,"%.60s/%llu",p->epoch,p->version);
    free(atomic_exchange(&s->incoming,p));atomic_fetch_add(&s->pulled,1);
  } else {free(p);atomic_fetch_add(&s->errors,1);}
  freeReplyObject(r);
}
static void *worker(void *arg) {
  struct coop_state *s=arg;redisContext *c=NULL;coop_packet *pending=NULL;
  char sha[64]={0},last[96]={0};u64 next_pull=0,stop_deadline=0;
  while(1) {
    if(!pending)pending=atomic_exchange(&s->outgoing,NULL);
    if(atomic_load(&s->stop)) {
      if(!stop_deadline)stop_deadline=coop_now_ns()+2000000000ULL;
      if(!pending || coop_now_ns()>stop_deadline)break;
    }
    if(!c){c=connection(s);*sha=0;if(!c)atomic_fetch_add(&s->errors,1);}
    if(c && pending) {
      if(!*sha) {
        redisReply *r=redisCommand(c,"SCRIPT LOAD %s",UPDATE_SCRIPT);
        if(r && r->type==REDIS_REPLY_STRING)snprintf(sha,sizeof(sha),"%.63s",r->str);
        if(r)freeReplyObject(r);
      }
      if(*sha) {
        redisReply *r=send_batch(c,s,pending,sha);
        if(r && r->type==REDIS_REPLY_ARRAY && r->elements==2 && r->element[0]->type==REDIS_REPLY_INTEGER) {
          free(pending);pending=NULL;
        } else {
          atomic_fetch_add(&s->retries,1);
          if(r && r->type==REDIS_REPLY_ERROR && strstr(r->str,"NOSCRIPT"))*sha=0;
        }
        if(r)freeReplyObject(r);
      }
    }
    u64 now=coop_now_ns();if(c && now>=next_pull){pull(c,s,last);next_pull=now+s->interval_ns;}
    if(c && c->err){atomic_fetch_add(&s->errors,1);redisFree(c);c=NULL;}
    struct timespec t={0,100000000};nanosleep(&t,NULL);
  }
  if(pending){for(int i=0;i<CELLS;i++)if(pending->values[i]>0)s->unsent_cells++;free(pending);}
  if(c)redisFree(c);
  return NULL;
}
void coop_start(afl_state_t *afl) {
  if(!getenv("AFL_COOP_GROUP"))return;
  coop_role();char prefix[160];coop_prefix(prefix,sizeof(prefix));
  if(!afl->aco_enabled)return;
  struct coop_state *s=calloc(1,sizeof(*s));if(!s)PFATAL("coop allocation");
  afl->cooperation=s;snprintf(s->prefix,sizeof(s->prefix),"%s",prefix);
  snprintf(s->actor,sizeof(s->actor),"%.80s:%ld:%llu",getenv("AFL_ACTOR_ID"),(long)getpid(),coop_now_ns());
  const char *host=getenv("AFL_MLP_REDIS_HOST");snprintf(s->host,sizeof(s->host),"%s",host?host:"127.0.0.1");
  const char *port=getenv("AFL_MLP_REDIS_PORT");if(!port)port=getenv("AFL_REDIS_PORT");s->port=port?atoi(port):6379;
  if(s->port<1 || s->port>65535)FATAL("Invalid cooperative Redis port");
  s->interval_ns=number("AFL_COOP_SYNC_MS",1000,100,60000)*1000000;
  s->max_flush_ns=number("AFL_COOP_FLUSH_MS",0,0,60000)*1000000;
  s->decay=number("AFL_COOP_GLOBAL_DECAY",.001,0,1);
  s->stagnation_s=number("AFL_COOP_STAGNATION_SECONDS",60,.1,86400);
  s->last_flush_ns=coop_now_ns();
  atomic_init(&s->outgoing,NULL);atomic_init(&s->incoming,NULL);atomic_init(&s->stop,0);
  atomic_init(&s->sent,0);atomic_init(&s->cells,0);atomic_init(&s->payload_bytes,0);
  atomic_init(&s->retries,0);atomic_init(&s->errors,0);atomic_init(&s->pulled,0);
  int rc=pthread_create(&s->thread,NULL,worker,s);if(rc)FATAL("coop worker: %s",strerror(rc));
}
void coop_tick(afl_state_t *afl,u8 force) {
  struct coop_state *s=afl->cooperation;if(!s || s->finished)return;
  aco_state_t *a=&afl->aco;
  coop_packet *p=atomic_exchange(&s->incoming,NULL);
  if(p){memcpy(a->global_pheromone,p->values,sizeof(p->values));a->have_global=1;a->global_version=p->version;free(p);}
  if(!force && a->delta_reward<a->sync_threshold && (a->iteration&127))return;
  u64 now=coop_now_ns();
  double elapsed=(now-a->last_discovery_ns)/1e9;
  a->local_weight=fmin(a->max_local_weight,a->base_local_weight+.05*floor(elapsed/s->stagnation_s));
  if(a->delta_reward<=0 || (!force && a->delta_reward<a->sync_threshold &&
      (!s->max_flush_ns || now-s->last_flush_ns<s->max_flush_ns)))return;
  if(atomic_load(&s->outgoing))return; /* Backpressure retains local residual. */
  p=calloc(1,sizeof(*p));if(!p)return;
  memcpy(p->values,a->delta,sizeof(p->values));p->sequence=++s->sequence;
  atomic_store(&s->outgoing,p);memset(a->delta,0,sizeof(a->delta));a->delta_reward=0;s->last_flush_ns=now;
}
void coop_finish(afl_state_t *afl) {
  struct coop_state *s=afl->cooperation;if(!s || s->finished)return;
  u64 deadline=coop_now_ns()+1000000000ULL;
  do {coop_tick(afl,1);if(afl->aco.delta_reward<=0)break;usleep(10000);}while(coop_now_ns()<deadline);
  atomic_store(&s->stop,1);pthread_join(s->thread,NULL);s->finished=1;
  for(int i=0;i<CELLS;i++)if(afl->aco.delta[i/ACO_OP_NUM][i%ACO_OP_NUM]>0)s->unsent_cells++;
  coop_packet *p=atomic_load(&s->outgoing);if(p)for(int i=0;i<CELLS;i++)if(p->values[i]>0)s->unsent_cells++;
}
void coop_stats(afl_state_t *afl,FILE *f) {
  struct coop_state *s=afl->cooperation;
  fprintf(f,"coop_enabled      : %u\naco_global_version: %llu\naco_local_weight  : %.6f\n",s!=NULL,afl->aco.global_version,afl->aco.local_weight);
  if(s)fprintf(f,"coop_batches      : %llu\ncoop_sparse_cells : %llu\ncoop_payload_bytes: %llu\ncoop_retries      : %llu\ncoop_errors       : %llu\ncoop_snapshots    : %llu\ncoop_unsent_cells : %llu\n",
    (u64)atomic_load(&s->sent),(u64)atomic_load(&s->cells),(u64)atomic_load(&s->payload_bytes),(u64)atomic_load(&s->retries),(u64)atomic_load(&s->errors),(u64)atomic_load(&s->pulled),s->unsent_cells);
}
void coop_destroy(afl_state_t *afl) {
  struct coop_state *s=afl->cooperation;if(!s)return;coop_finish(afl);
  free(atomic_exchange(&s->outgoing,NULL));free(atomic_exchange(&s->incoming,NULL));free(s);afl->cooperation=NULL;
}
