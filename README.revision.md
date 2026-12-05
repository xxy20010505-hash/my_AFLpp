# AFL_revision 在 AFL++ 上的移植

本目录的旧启发式 MLP 打分已由真实 ONNX 模型替换。参考源为同级
`AFL_revision/afl-fuzz.c`、`aco.c`、`learner_onnx.py`，原参考目录未修改。

## 实现

- 六维特征、50 次使用阈值的第六维动态衰减；AFL++ 的 `n_fuzz_entry`
  是索引，因此新增 `queue_entry.mlp_fuzz_count` 保存 revision 的每种子次数。
- 种子边界执行 MC Dropout，默认 8 次 forward，使用 `mean + lambda * sample_std`
  并限幅到 [0,1]；lambda 默认 1。决策沿用 revision 的同一个随机数：
  `random < 0.05 || score > random`。无模型、预热或推理失败时默认选中。
- 移除旧版在 alias table 中的人工线性分数乘数；保留 AFL++ 原生候选选择和
  energy score，之后由 revision 的模型筛选。
- 后台线程检查 Redis 版本、下载并验证 ONNX、创建 Session；主线程在种子边界
  原子接收模型，将旧模型移交后台释放。两个线程各用自己的 Redis connection。
- learner 保留 6→64→32→1 网络、Dropout=0.2、Adam=0.0001、BCE、最多64条/批，
  默认预热500次实际 batch update、每60秒导出。当前导出将两层 Dropout 掩码
  显式暴露为输入，由 Actor 私有 RNG 生成；训练仍用标准 Dropout。
  模型和版本同时发布。每个 learner 使用独立的临时文件目录。
- 默认 actor 预热50000次执行；预热后达到20000次执行时跳过确定性变异，
  与 revision 的检查顺序一致。AFL++ 本版显式跳过确定性阶段的参数是 `-z`。
- ACO 使用17类算子、2D转移矩阵、rho=0.0001、全矩阵蒸发及大小两级奖励。
  修复旧适配中将2/4/16/32位翻转全部映射为单比特翻转的问题；其余算子复用
  AFL++ 的安全缓冲区及 Frameshift 更新逻辑。每次 havoc stacking 重置序列。
- 每个完成的、未被 AFL++ 内部逻辑跳过的种子调度发送一次训练反馈，
  而不是每一次 havoc 目标执行都发送。标签为该轮是否新增队列条目/崩溃。

模型下载、加载和旧 Session 释放不在主循环中执行；推理和 RPUSH 仍在主线程，
不能把整个方案描述为零阻塞。Redis 操作连接/读写超时为200ms，失联后限频重连。
损坏候选不会替换已采用的模型。

## 构建与运行（Linux / WSL）

需要 GCC、make、zlib 开发包、hiredis 开发包和 ONNX Runtime C SDK。
当前工作区默认复用同级 `AFL_revision/onnxruntime`（1.16.3）。其他路径：

```sh
make -j2 afl-fuzz NO_NYX=1 NO_PYTHON=1 ONNXRUNTIME=/absolute/path/to/onnxruntime
```

learner 所用 Python 需要 torch、onnx、redis。本次验证使用现有的
torch 2.4.0+cpu、onnx 1.20.1、redis 7.4.0。Redis 服务需由调用者提供：

```sh
redis-server --bind 127.0.0.1 --port 16381 --save '' --appendonly no
AFL_MLP_REDIS_PORT=16381 AFL_MLP_PYTHON=/usr/bin/python3 \
  ./afl-fuzz -i /absolute/seeds -o /absolute/output -m none -- /absolute/target
```

训练脚本默认从 `afl-fuzz` 相邻的 `utils/afl-mlp-learner.py` 读取；可通过
`AFL_LEARNER_SCRIPT` 指定绝对路径。脚本启动日志在输出实例目录的 `learner.log`。
目标需自行用 AFL++ 或兼容 AFL 的编译器插桩；此次移植不要求修改目标程序。

## 配置

### 一条命令管理实验（Linux / WSL）

新增 `run_experiment.py`，统一启动中央 Learner 和指定数量的 Actor，
Actor 自动绑定不同 CPU；正常完成、Ctrl+C 或任一子进程异常时回收本次启动的进程组。
默认启动独立的本地 Redis，无需先执行 `redis-server`；使用已有 Redis 时不会停止该服务。
脚本只管理由自己启动的进程，不停止其他实验，也不会清空外部 Redis。

在 WSL 的本目录执行（Windows 路径对应 `/mnt/d/BaiduNetdiskDownload/paper/AFLplusplus`）：

```bash
# 最简命令：默认 1 Actor、6h、每次执行超时 1000ms、目标内存 1024MB。
python3 run_experiment.py -i /absolute/seeds -- /absolute/target @@

# 4 个 Actor，各运行 12h；CPU、协作组、Redis 端口和输出目录自动分配。
python3 run_experiment.py -N 4 -V 43200 -i /absolute/seeds -- /absolute/target @@

# 只按执行次数结束：每个 Actor 约执行 1000000 次，不限制 fuzzing 时间。
python3 run_experiment.py -N 2 -V 0 -E 1000000 \
  -i /absolute/seeds -o /absolute/new-campaign -- /absolute/target @@

# 同时设置时，单个 Actor 先达到时间或执行次数条件即结束。
python3 run_experiment.py -N 4 -V 21600 -E 10000000 -m 2048 -t 500 \
  -i /absolute/seeds -- /absolute/target @@

# ASan 等目标若需要解除目标内存限制，可显式使用 -m none。
python3 run_experiment.py -N 2 -m none -i /absolute/seeds -- /absolute/target @@

# 限定候选 CPU，并进一步限制最多启动 2 个 Actor。
python3 run_experiment.py -N 2 --cpus 2,3 --max-workers 2 \
  -i /absolute/seeds -- /absolute/target @@

# 使用已运行、无认证的 Redis；该 Redis 在实验结束后继续运行。
python3 run_experiment.py -N 2 --redis-host 127.0.0.1 --redis-port 16381 \
  -i /absolute/seeds -- /absolute/target @@

# 仅检查配置并打印计划：不启动进程，不创建输出目录。
python3 run_experiment.py -N 4 -V 43200 --dry-run \
  -i /absolute/seeds -- /absolute/target @@

python3 run_experiment.py --help
```

目标从标准输入读取时去掉 `@@`；目标程序及其他参数必须放在 `--` 之后。
`-i` 必填，目标和种子不做猜测；`-o` 可省略，自动生成本目录下
`runs/<target>_<UTC时间>_<随机后缀>/`。指定 `-o` 时目录必须尚不存在，避免覆盖旧实验。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `-N` / `--actors` | 1 | Actor 数，不含 Learner、Redis、forkserver 和目标子进程 |
| `-V` / `--seconds` | 21600 | 每个 Actor 的 fuzzing 时间上限，秒；0 关闭 |
| `-E` / `--execs` | 0 | 每个 Actor 的近似执行次数上限；0 关闭 |
| `-m` / `--memory` | 1024 | 单个目标进程内存限制，MB；`none` 关闭，不限制整个实验总内存 |
| `-t` / `--timeout` | 1000 | 单次目标执行超时，毫秒 |
| `--max-workers` | 当前可用 CPU 数 | 可另设更小的 Actor 数上限，不能超过所选可用 CPU 数 |
| `--cpus` | 当前进程允许使用的 CPU | 可选 CPU 编号列表，例如 `0,2,4`，不能重复或超出允许范围 |
| `--group` | 自动生成唯一名称 | 该次实验的协作组，默认不复用历史模型或训练队列 |
| `--redis-port` | 自动分配专用 Redis 端口 | 显式指定则连接已有 Redis；不会停止或清空该 Redis |
| `--startup-timeout` | 120 | 各后台服务的启动等待上限，秒 |

CPU 数来自 Linux `sched_getaffinity`，即 WSL、容器或任务配额下当前可用的
逻辑 CPU，不是宿主机物理核心数。Actor 按编号依次绑定到不同 CPU，同时设置
操作系统亲和性和 AFL++ 的 `-b`。这不代表独占 CPU，系统中的其他程序仍可使用它们。
有空余 CPU 时 Learner/Redis 仅使用剩余 CPU；Actor 占满所选 CPU 时后台服务与其共享。
超过可用 CPU 数或 `--max-workers` 会在创建实验目录和启动任何实验进程前报错。
当前 WSL 验证环境有 8 个可用逻辑 CPU，`-N 9` 会被拒绝；其他机器以实际检测结果为准。

所有 Actor 共享同组 MLP/全局 ACO，角色按 fast、deep、frontier 循环分配，
各自使用独立 MC 掩码随机种子。第一个实例使用 `-M actor001`，其他使用
`-S actor002` 等；中央 Learner 对每个实验只启动一次，即使 `-N 1` 也使用该托管协作模式。
`-N/-V/-E` 是本管理器参数，不会原样作为 `-N` 传给 `afl-fuzz`。

`-V` 不包含完整服务启动及目标校准时间，`-E` 沿用 AFL++ 的近似检查，
都按每个 Actor 分别计算，不是整个实验共享的全局预算。`-V` 和 `-E` 不能同时为 0。
默认不设系统总内存或硬墙钟上限。不要将诊断用 `AFL_HAVOC_STAGE_MAX` 混入正式实验；
脚本检测到该变量或固定模型 `AFL_MLP_MODEL` 时会报错，要求先取消设置。
其他已有算法环境变量继续继承。Learner Python 可通过 `AFL_MLP_PYTHON` 指定。
如果系统原有的 core_pattern/CPU frequency 检查阻止 AFL++ 启动，具体错误会写入
Actor 日志；管理器不会自动修改系统设置。

输出目录包括：

- `experiment.json`：启动参数、CPU 分配、角色、MC 随机种子、PID、命令、运行状态和退出码。
- `logs/actor001.log` 等：每个 Actor 的完整日志。
- `logs/learner.log`、`learner_metrics.csv`：中央训练日志与实际训练指标。
- `logs/redis.log`：使用专用 Redis 时的日志。
- `findings/actor001/` 等：AFL++ 原生结果，包括 `queue`、`crashes`、`fuzzer_stats`。

Ctrl+C 会停止本次全部 Actor，再停止中央 Learner 和本次专用 Redis；外部 Redis 保留。
Actor 先收到 SIGINT，最多等待 15 秒，随后对本次进程组使用 TERM/KILL 兜底。
任一 Actor 非零退出或后台服务退出都会使整次实验标记失败并停止其他 Actor。
无法在管理器被 SIGKILL、机器断电时保证清理，正常使用 Ctrl+C/SIGTERM。
需要 Python3、Redis 服务程序、已构建的本目录 afl-fuzz 和前述 Learner 依赖；
运行时不自动安装软件、不修改 fuzzer 源码或系统配置。

功能验证：默认值/无副作用 dry-run、超量拒绝、参数映射、三 Actor 实际 CPU 亲和性、
Actor 故障联动停止、SIGINT 后目标子进程回收均通过；真实插桩目标配合实际 AFL++、
中央 Learner、Redis 的双 Actor 时间限制和单 Actor 执行次数限制短测通过。
外部 Redis 在实验结束后仍可响应 PING、非连续候选 CPU 子集正确绑定、
已有中央 Learner 租约时拒绝启动，以及 Learner 启动失败不启动任何 Actor 的检查也通过。
测试目录和临时测试脚本在验证结束后清理，启动管理器及本说明保留。

- `AFL_NO_MLP=1` / `AFL_NO_ACO=1` 分别关闭对应模块。
- `AFL_MLP_REDIS_HOST`、`AFL_MLP_REDIS_PORT`（后者优先于 `AFL_REDIS_PORT`）。
- 单机模式下 `AFL_MLP_PREFIX` 指定 Redis key 前缀。默认包含 actor PID 与单调时间，
  并行进程和后续运行分别隔离；不会删除全局键。
  外部发布者和 learner 必须使用同一前缀；多个 actor 要隔离前缀。
- `AFL_MLP_NO_LEARNER=1` 使用外部 learner；`AFL_MLP_MODEL=/absolute/model.onnx`
  使用固定本地模型并关闭自动 learner。固定文件模式不会监控文件热更新。
- `AFL_MC_SAMPLES`（1..64）、`AFL_MC_LAMBDA`、`AFL_NO_MC_DROPOUT`、
  `AFL_NN_WARMUP_EXECS`、`AFL_LEARNER_WARMUP_STEPS`、`AFL_MODEL_EXPORT_SECONDS`、
  `AFL_MODEL_CHECK_MS`，默认分别8、1、未设置、50000、500、60、30000。
- `AFL_ACO_RHO`、`AFL_ACO_RECENT`、`AFL_ACO_EPSILON`、`AFL_ACO_GAMMA`、
  `AFL_NO_EVAPORATION` 沿用 revision 的可选消融配置。
- `AFL_LEARNER_METRICS` 可保存实际批次样本数、正例数和损失。
- `AFL_HAVOC_STAGE_MAX` 是可选诊断上限，默认不设置，不改变原生阶段预算。
  短测设为32，以在短时间内完成更多种子轮次并验证模型更新；正式实验应不设置。

ACO 接入标准 havoc；MOpt (`-L`) 有独立变异循环，因此同时开启会明确报错，
需设置 `AFL_NO_ACO=1` 后才能运行 MOpt。非插桩/no-forkserver 模式会明确关闭 MLP；
本次未实现这些模式下的异步模型调度。验证覆盖普通 forkserver 模式的真实 libpng。

## 统计口径

`fuzzer_stats` 保留 AFL++ 原生执行速率、执行总数和覆盖率字段，同时增加：
`total_skipped`、`mlp_selected`、`mlp_decisions`、`mlp_feedback`、`mlp_forwards`、
`mlp_models`、`mlp_errors`、`mlp_last_mean/std/score`、`mlp_model_version`、
主线程累计推理/反馈/采用纳秒、后台加载次数/耗时/错误，以及 ACO 次数。

种子拒绝率 = `total_skipped / mlp_decisions`，其中
`mlp_decisions = total_skipped + mlp_selected`。不能将拒绝次数除以目标执行总数
当作种子拒绝率。无模型期间的默认选中也计入决策；forward 数用于确认实际推理。

## 协作扩展：全局共享与局部差异

设置 `AFL_COOP_GROUP` 后启用；未设置时继续使用独立 Actor/learner。
同组必须对应相同目标和同一次实验。协作 Actor 不自动启动 learner；需显式
启动一个中央 learner，避免每个 Actor 都训练和覆盖同一模型。

### 实现状态与可行性

| 方向 | 状态与实际实现 |
| --- | --- |
| 全局 MLP 权重共享 | 已实现。统一 Redis 模型/版本与训练队列，汇总所有同组 Actor 反馈 |
| 每 Actor 独立 MC 随机流 | 采用等价掩码输入方案。共享导出图有 input/mask1/mask2 三个输入，Actor 私有 xorshift64* 产生独立掩码；避免依赖 ORT 内部全局 RNG |
| 六维偏好向量 | 采用输出 logit 偏置方案。输入特征不缩放，避免改变训练分布；支持 fast/deep/frontier 固定角色和自定义6维系数 |
| 周期性调整偏好向量 | 未实现，采用启动时固定角色/向量；动态调整仅用于 ACO 的局部权重 |
| 真正稀有路径的“探矿型”偏好 | 未实现稀有边频率建模。frontier 用新种子追赶指标 handicap 和较低使用次数作为替代；handicap 不是路径稀有度 |
| 全局/本地双层信息素 | 已实现。决策使用 (1-local_weight)*global + local_weight*local，本地矩阵不会被全局覆盖 |
| 停滞时提高局部权重 | 已实现。每经过一个停滞周期增加0.05，最高0.95；发现新队列条目/崩溃后回到基础权重 |
| 稀疏奖励残差 | 已实现。只累计获奖序列的非零转移增量；默认奖励阈值50或崩溃触发，正常退出也尝试刷新 |
| 全局汇总和衰减 | 已实现为 Redis 原子 Lua 汇总，不额外依赖 Python 聚合线程；按服务端时间执行指数衰减 |
| 后台同步与热替换 | 已实现。ACO 使用独立后台线程和原子入/出邮箱，主线程只采用完整内存快照；模型沿用独立后台 Session 加载与退休回收 |
| 重传去重 | 已实现。Actor启动身份+批次序号，Redis在同一个原子脚本中检查并记录已应用序号，避免丢ACK后重复计奖 |
| 中央 learner 防重复与发布隔离 | 已实现。SET NX PX租约，Lua校验持有者后才发布；旧进程丢失租约后退出，不能删除新持有者租约 |
| 自动恢复训练状态/高可用中央 learner | 未实现。中央进程退出后可手动重启，但不自动恢复优化器/训练检查点；Redis故障后也不提供跨节点强一致保证 |
| 种子排他分工 | 未实现。没有分布式种子占用锁；差异化是概率性的，不保证两个Actor永远不处理同一个种子 |
| 总通信量下降85%、覆盖收益提高、零阻塞 | 未验证，不能作为已实现效果宣称。推理和MLP反馈仍有主线程成本 |

MC 掩码是 Bernoulli(0.8) 的0/1采样乘1.25，与训练 Dropout(p=0.2) 的
inverted dropout 数学形式一致。每次 forward 重新取掩码；同一个 Actor 不固定
一张永久掩码。`AFL_ACTOR_SEED` 只控制该随机流，并不使整个 fuzzing 实验完全可复现。
协作模式拒绝缺少显式掩码输入的旧模型；单机模式兼容旧单输入 ONNX 模型，
但旧图的运行时随机流不提供此独立控制保证。

偏好使用以下有界描述量，避免直接将六维原始输入乘权重：
`[-f0/(1+f0), -f1/(1+f1), f2/(1+f2), depth/(10+depth),
handicap/(10+handicap), 1/(1+use_count/50)]`。
原 MC 评分先限幅到[0,1]，再执行
`sigmoid(logit(clamp(score,1e-7,1-1e-7)) + strength * dot(alpha,g))`。
这与“在最后一层前注入六维掩码”不同，属于明确的替代实现。

### 协作配置

| 环境变量 | 默认/含义 |
| --- | --- |
| AFL_COOP_GROUP | 未设置则关闭；1..80位字母/数字/下划线/短横线，必须按目标和实验区分 |
| AFL_ACTOR_ID | 协作必填；每个Actor不同，最多80字节 |
| AFL_ACTOR_SEED | 默认由Actor ID哈希生成；控制独立MC掩码流 |
| AFL_MLP_ROLE | fast/deep/frontier；未设置则按ID哈希分配 |
| AFL_MLP_PREFERENCE | 可选6个逗号分隔系数，各在[-4,4]，覆盖角色向量 |
| AFL_MLP_PREFERENCE_STRENGTH | 0.75，范围[0,4]；0禁用偏好偏置 |
| AFL_ACO_LOCAL_WEIGHT | fast=0.2、deep=0.6、frontier=0.8，可显式配置[0,1] |
| AFL_ACO_MAX_LOCAL_WEIGHT | 0.95，必须不低于基础局部权重 |
| AFL_COOP_STAGNATION_SECONDS | 60秒；每周期增加0.05局部权重 |
| AFL_ACO_DELTA_THRESHOLD | 50；按每次获奖变异的奖励5或1累计，不按序列长度重复累计阈值 |
| AFL_COOP_SYNC_MS | 1000ms，范围100..60000；只有版本变化才下载完整矩阵 |
| AFL_COOP_FLUSH_MS | 0，关闭定时上报；可设为正值启用额外的低产Actor刷新通道 |
| AFL_COOP_GLOBAL_DECAY | 0.001/秒；全局指数衰减率，与本地每次反馈的rho不是同一时间单位 |

角色默认向量分别为 fast=(1,.2,0,0,0,0)、deep=(0,0,.7,1,0,0)、
frontier=(0,0,.2,0,.5,1)。协作时本地启发式默认使用 gamma=.999 的近期统计，
可用 `AFL_ACO_RECENT=0` 关闭。设置局部权重1时也应将最大权重设为1。

中央 learner 与两个 Actor 的启动示例（分别运行，使用同一个可达的Redis）：

```sh
# 中央 learner：该组只启动一个
AFL_COOP_GROUP=libpng_run1 AFL_MLP_REDIS_PORT=16381 \
  python3 -u utils/afl-mlp-learner.py

# Actor A
AFL_COOP_GROUP=libpng_run1 AFL_ACTOR_ID=fast1 AFL_MLP_ROLE=fast \
  AFL_ACTOR_SEED=111 AFL_MLP_REDIS_PORT=16381 \
  ./afl-fuzz -S fast1 -i /absolute/seeds -o /absolute/shared-output -m none -- /absolute/target

# Actor B
AFL_COOP_GROUP=libpng_run1 AFL_ACTOR_ID=deep1 AFL_MLP_ROLE=deep \
  AFL_ACTOR_SEED=222 AFL_MLP_REDIS_PORT=16381 \
  ./afl-fuzz -S deep1 -i /absolute/seeds -o /absolute/shared-output -m none -- /absolute/target
```

Redis前缀自动派生为 `mlpaco:{libpng_run1}:`，不得另设不一致的AFL_MLP_PREFIX。
不同组模型、训练队列、矩阵和去重记录均隔离；本功能不删除其他组数据。
中央租约10秒，正常周期续租；模型和版本经过持有者校验后同时发布。
全局矩阵和去重记录在最后写入24小时后过期；活跃批次会续期。

ACO出站至多保留一个待发批次加一个后台在途批次，其余奖励保留在固定大小
残差矩阵中。连接/读写超时200ms，失败后重试同批次；断网时继续使用已知全局
快照和本地矩阵。退出刷新有时间上限，仍未发送的奖励计入coop_unsent_cells；
不保证进程崩溃或长时间断网时零数据丢失。Crash触发跳过阈值，但不绕过在途
批次背压，也不承诺立即送达网络。

新增统计：mlp_actor_seed、mlp_explicit_masks、mlp_base_score、mlp_preference_bias，
以及coop_enabled、aco_global_version、aco_local_weight、coop_batches、
coop_sparse_cells、coop_payload_bytes、coop_retries、coop_errors、
coop_snapshots、coop_unsent_cells。
其中coop_enabled表示ACO协作后台已启动；单独关闭ACO时，共享MLP仍可工作。
coop_payload_bytes只统计获确认稀疏更新中索引/数值的字节数，不包含RESP、
SCRIPT LOAD、快照、模型和训练数据传输，不能据此计算总带宽降幅。

### 协作功能验证（2026-11-26）

- ASan/UBSan：混合权重端点、局部蒸发边界、128长度序列、稀疏残差、
  Crash强制提交、背压保留、停滞权重上调通过。
- 实际ONNX推理：相同输入/种子逐次输出完全一致；不同种子在200/200次
  forward中产生不同值；禁用掩码后输出一致。该结果证明随机流机制，
  不等于证明实际覆盖探索去同质化程度。
- 真实libpng：一个中央learner、两个同组Actor、一个隔离组Actor，全部正常结束。
  同组Actor最终采用同一版本；中央完成342次训练更新；全局矩阵版本131。
- fast/deep分别执行15,932/18,162次目标，采用41/41个模型版本，推理和加载错误均0。
  最终偏好偏置分别约-0.6873/+0.6092，局部权重0.2/0.6。
- 两者分别上传64/67批、479/466个非零转移项；每批平均约7.48/6.96项，
  明显少于306项全矩阵。这里只对比奖励更新元素数，不声称总通信下降85%。
- 暂停测试Redis两秒，执行次数仍由4,068增至4,514；发生重试后恢复，
  两组最终未发送项均0。Redis Lua重复批次不重复更新；非法索引在修改前拒绝。
- 重复中央learner被拒绝；旧learner失去租约后退出且不能覆盖模型或删除新租约。
- 损坏全局快照被忽略并保留旧版本，恢复合法快照后继续采用。
- 单机自动learner回归通过。最终版本另以默认阈值同步方式完成双Actor回归。
  最终20秒回归两者执行6,238/5,702次，上传12/10批，采用相同final-shared模型，
  推理错误和退出未发送项均为0。

协作短测使用加速预热、32次诊断阶段上限及部分更短的同步/导出间隔；
这些参数仅用于覆盖功能路径。未做多目标长时覆盖对比、整体CPU开销或端到端
通信量基准，未验证Redis Cluster路由、跨节点高可用或各上游执行模式。
测试结束后清理本轮测试脚本、数据、日志、模型、二进制与临时目录，
保留生产源码、实际afl-fuzz和这一份说明。

本轮最终 `afl-fuzz` SHA-256：
`e7f569134ac564d78d924a994726e53bd3f354184e62fcb347ef10f418b388f4`。

参考：[ONNX Dropout定义](https://onnx.ai/onnx/operators/onnx__Dropout.html)、
[Redis SET与NX/PX](https://redis.io/docs/latest/commands/set/)、
[Redis持有者校验与租约说明](https://redis.io/docs/latest/develop/clients/patterns/distributed-locks/)。

## 首次移植功能验证记录（2026-11-26，扩展前）

在 Ubuntu 22.04 / WSL 中构建并运行，目标为已有的 AFL 兼容插桩 libpng
driver，输入为 PNGSuite 种子。测试使用独立 Redis 端口和原生 `/tmp` 输出目录。

| 检查内容 | 结果 |
| --- | --- |
| 实际 afl-fuzz 编译、ONNX/hiredis/pthread 链接 | 通过 |
| ACO 全矩阵蒸发、大小奖励、无奖励蒸发、序列重置和128长度上限 | ASan/UBSan 检查通过 |
| ACO 可选近期历史、epsilon 探索、关闭蒸发 | 检查通过 |
| 六维特征、索引与使用次数区分、阈值50和动态衰减 | ASan/UBSan 检查通过 |
| MLP/ACO 同时关闭，回到原生执行 | 通过，两类计数均为0 |
| 真实 libpng 在线反馈、训练、导出、后台加载与MC8筛选 | 通过 |
| Dropout 保留与非零不确定性 | 通过，60秒短测56个采样点标准差大于0 |
| 损坏 ONNX 候选被拒绝，旧有效模型继续使用 | 通过 |
| 随后发布有效 v2，主线程采用新模型并继续执行 | 通过 |
| Redis 不可用、尚无模型 | 通过，默认选中并持续执行 |
| Redis 在 fuzzer 启动后恢复 | 通过，模型加载和反馈发送均恢复 |
| 固定本地模型，两个 actor 同时运行，MC=1和MC=64 | 通过；MC1标准差为0，MC64标准差非零 |
| 不指定 AFL_LEARNER_SCRIPT，自动发现本目录 learner | 通过，实际训练和模型采用成功 |
| 非法 MC=0 / MC=65 | 明确报错退出 |
| ACO 与 MOpt 同时开启 | 明确报错退出；关闭模块后原生 MOpt 运行通过 |

一轮60秒在线短测的最终状态：目标执行25,898次，种子决策2,489次，
模型拒绝1,300次，成功发送479次训练反馈；learner完成474次 batch update，
actor采用28个模型版本并执行19,792次 forward，推理/加载错误均为0，
ACO选择63,512次。批次允许不足64条，因此 batch update 数不等同样本数。
外部模型热替换短测中，6次损坏模型加载尝试均被拒绝，最终采用有效v2，
推理错误为0。

短测把 actor 预热改为0/500次执行、learner预热改为1/5次更新、导出间隔改为
1/2秒、检查间隔改为200ms，并设置诊断阶段上限32，以便短时间覆盖在线流程。
这些设置仅存在于测试进程环境；源码正式默认值仍为上文列出的值。
这些功能测试数据不用于宣称吞吐优势、零阻塞或长期实验稳定性，也不代表
QEMU/Frida/IJON/自定义变异器等所有上游模式已逐一验证。

按要求，验证结束后删除本次测试脚本、测试数据、日志、测试二进制、
临时模型和测试备份，仅保留修改后的生产源码、构建的 `afl-fuzz` 和本说明。
仓库原有 `test/` 等上游测试内容保持原样。

扩展前构建的 `afl-fuzz` SHA-256（历史记录，不是当前二进制）：
`dcab8bab1689978e9d52fd660dc474eaed1648cc4bea6a8a770e8703415ac1f8`。
包含最终 Redis 前缀隔离及 learner 退出回收修正的版本已重新编译，
MC1/64并行、本地模型、Redis恢复及默认learner启动测试再次通过。

## 上次 WSL 实验清理

已在确认结束后清理实验 `mlpaco-probe-261125-102421` 的以下目录：

- `/home/xxy25/fuzzbench-probe-data/mlpaco-probe-261125-102421`
- `/home/xxy25/fuzzbench-probe-reports/experimental/mlpaco-probe-261125-102421`

同级原始 AFL/AFL_revision 源码、历史归档和其他实验未删除。
