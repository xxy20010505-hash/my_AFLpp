#!/usr/bin/env python3
"""Manage one AFL-MLPACO campaign on Linux/WSL; see README.revision.md."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('must be >= 0')
    return number


def positive(value):
    number = nonnegative(value)
    if not number:
        raise argparse.ArgumentTypeError('must be > 0')
    return number


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('-N', '--actors', type=positive, default=1, help='number of fuzzing Actors, excluding Learner/Redis')
    p.add_argument('-V', '--seconds', type=nonnegative, default=21600, help='fuzzing time limit per Actor; 0 disables')
    p.add_argument('-E', '--execs', type=nonnegative, default=0, help='approximate execution limit per Actor; 0 disables')
    p.add_argument('-m', '--memory', default='1024', help='target memory limit in MB, or none')
    p.add_argument('-t', '--timeout', type=positive, default=1000, help='timeout per target execution, in milliseconds')
    p.add_argument('-i', '--input', required=True, type=Path, help='seed directory')
    p.add_argument('-o', '--output', type=Path, help='new campaign directory; default: runs/<target>_<timestamp>_<random>')
    p.add_argument('--max-workers', type=positive, help='additional Actor cap, never exceeding available CPUs')
    p.add_argument('--cpus', help='optional comma-separated subset of CPUs available to this process')
    p.add_argument('--group', help='unique collaboration group; generated automatically by default')
    p.add_argument('--redis-host', default='127.0.0.1', help='Redis host; non-localhost requires --redis-port')
    p.add_argument('--redis-port', type=positive, help='connect to existing Redis; otherwise start a private localhost Redis')
    p.add_argument('--afl-fuzz', type=Path, default=ROOT/'afl-fuzz')
    p.add_argument('--learner', type=Path, default=ROOT/'utils/afl-mlp-learner.py')
    p.add_argument('--startup-timeout', type=positive, default=120, help='seconds allowed for each service to become ready')
    p.add_argument('--dry-run', action='store_true', help='validate and print commands; do not create files or start processes')
    p.add_argument('target', nargs=argparse.REMAINDER, help='-- /path/target [args, e.g. @@]')
    args = p.parse_args(argv)
    if sys.platform != 'linux': p.error('run this script inside Linux/WSL, not Windows Python')
    if args.target[:1] == ['--']: args.target = args.target[1:]
    if not args.target: p.error('missing target: -- /path/target [arguments]')
    if not args.seconds and not args.execs: p.error('at least one of -V or -E must be nonzero')
    if args.memory != 'none' and (not args.memory.isdigit() or int(args.memory) <= 0):
        p.error('-m must be a positive integer MB value, or none')
    if args.redis_port and args.redis_port > 65535: p.error('--redis-port must be <= 65535')
    if not args.redis_port and args.redis_host not in ('127.0.0.1', 'localhost'):
        p.error('a remote Redis requires --redis-port')
    available = sorted(os.sched_getaffinity(0))
    cpus = available
    if args.cpus:
        try: cpus = [int(s) for s in args.cpus.split(',')]
        except ValueError: p.error('--cpus must be comma-separated integer CPU IDs')
        if len(cpus) != len(set(cpus)) or not set(cpus) <= set(available):
            p.error(f'--cpus must contain distinct available CPU IDs; available: {available}')
    cap = len(cpus)
    if args.max_workers:
        if args.max_workers > cap: p.error(f'--max-workers exceeds the {cap} available/selected CPUs')
        cap = args.max_workers
    if args.actors > cap: p.error(f'requested {args.actors} Actors, maximum {cap}; available CPUs: {cpus}')
    args.cpus = cpus
    args.input = args.input.resolve()
    if not args.input.is_dir() or not any(f.is_file() for f in args.input.iterdir()):
        p.error(f'input must be a directory containing seed files: {args.input}')
    for key in ('afl_fuzz', 'learner'):
        value = getattr(args, key).resolve(); setattr(args, key, value)
        if not value.is_file(): p.error(f'file not found: {value}')
    if not os.access(args.afl_fuzz, os.X_OK): p.error(f'not executable: {args.afl_fuzz}')
    executable = shutil.which(args.target[0])
    if not executable: p.error(f'target not executable/found: {args.target[0]}')
    args.target[0] = str(Path(executable).resolve())
    suffix = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+secrets.token_hex(4)
    target_name = re.sub(r'[^A-Za-z0-9_-]', '_', Path(args.target[0]).name)[:32]
    args.group = args.group or f'{target_name}_{suffix}'
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', args.group): p.error('--group must be 1..80 letters/digits/_/-')
    args.output = (args.output or ROOT/'runs'/f'{target_name}_{suffix}').resolve()
    if args.output.exists(): p.error(f'output must not exist (existing experiments are never overwritten): {args.output}')
    for key in ('AFL_MLP_MODEL', 'AFL_HAVOC_STAGE_MAX'):
        if key in os.environ: p.error(f'unset {key} before starting a managed cooperative campaign')
    return args


def redis_command(host, port, *words):
    payload = b'*'+str(len(words)).encode()+b'\r\n'
    for word in words:
        data = str(word).encode(); payload += b'$'+str(len(data)).encode()+b'\r\n'+data+b'\r\n'
    with socket.create_connection((host, port), timeout=1) as sock:
        sock.sendall(payload)
        with sock.makefile('rb') as f:
            line = f.readline()
            if line.startswith(b'+'): return line[1:-2].decode()
            if line == b'$-1\r\n': return None
            if line.startswith(b'$'):
                length = int(line[1:]); return f.read(length).decode()
            raise RuntimeError(f'Redis rejected command: {line.decode(errors="replace").strip()}')


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); return sock.getsockname()[1]


class Interrupted(Exception):
    def __init__(self, signum): self.signum = signum


def main(argv=None):
    a = parse_args(argv)
    port = a.redis_port or free_port()
    python = os.environ.get('AFL_MLP_PYTHON', sys.executable)
    if not shutil.which(python): raise RuntimeError(f'Learner Python not found: {python}')
    if not a.redis_port and not shutil.which('redis-server'): raise RuntimeError('redis-server not found; install it or use --redis-port')
    env = os.environ.copy()
    env.update(AFL_COOP_GROUP=a.group, AFL_MLP_PREFIX=f'mlpaco:{{{a.group}}}:',
               AFL_MLP_REDIS_HOST=a.redis_host, AFL_MLP_REDIS_PORT=str(port),
               AFL_MLP_NO_LEARNER='1', AFL_NO_UI='1', PYTHONUNBUFFERED='1')
    output = a.output
    env['AFL_LEARNER_METRICS'] = str(output/'learner_metrics.csv')
    actor_commands = []
    for i in range(a.actors):
        name = f'actor{i+1:03d}'
        command = [str(a.afl_fuzz), '-M' if i == 0 else '-S', name,
                   '-i', str(a.input), '-o', str(output/'findings'), '-b', str(a.cpus[i]),
                   '-m', a.memory, '-t', str(a.timeout)]
        if a.seconds: command += ['-V', str(a.seconds)]
        if a.execs: command += ['-E', str(a.execs)]
        command += ['--', *a.target]
        actor_commands.append((name, command))
    learner_cmd = [python, '-u', str(a.learner)]
    service_cpus = a.cpus[a.actors:] or a.cpus
    summary = {'status':'planned', 'actors':a.actors, 'available_cpus':sorted(os.sched_getaffinity(0)),
               'selected_cpus':a.cpus, 'seconds_per_actor':a.seconds, 'executions_per_actor':a.execs,
               'target_memory_mb':a.memory, 'target_timeout_ms':a.timeout,
               'group':a.group, 'output':str(output), 'redis_host':a.redis_host, 'redis_port':port,
               'private_redis':not bool(a.redis_port), 'learner_command':learner_cmd,
               'services_allowed_cpus':service_cpus, 'actor_processes':[
                   {'id':name,'cpu':a.cpus[i],'role':('fast','deep','frontier')[i%3],'command':cmd}
                   for i,(name,cmd) in enumerate(actor_commands)]}
    print(json.dumps(summary, indent=2), flush=True)
    if a.dry_run: return 0
    if a.redis_port:
        if redis_command(a.redis_host,port,'PING') != 'PONG': raise RuntimeError('Redis PING failed')
        if redis_command(a.redis_host,port,'GET',env['AFL_MLP_PREFIX']+'learner_lease'):
            raise RuntimeError('this cooperative group already has an active Learner; choose another --group')
    output.mkdir(parents=True, exist_ok=False)
    (output/'logs').mkdir()
    children = []
    def record():
        temporary = output/'experiment.json.tmp'
        temporary.write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
        temporary.replace(output/'experiment.json')
    def spawn(command, name, child_env, cpus):
        with (output/'logs'/f'{name}.log').open('wb') as log:
            proc = subprocess.Popen(command, env=child_env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        children.append((name,proc))
        os.sched_setaffinity(proc.pid, set(cpus))
        return proc
    def stopped(signum, _frame): raise Interrupted(signum)
    previous = {sig:signal.signal(sig,stopped) for sig in (signal.SIGINT,signal.SIGTERM)}
    code = 1
    try:
        summary['status'] = 'starting'; record()
        if not a.redis_port:
            redis_proc = spawn(['redis-server','--bind','127.0.0.1','--port',str(port),
                                '--save','','--appendonly','no','--daemonize','no','--dir',str(output)],
                               'redis',env,service_cpus)
            deadline = time.monotonic()+a.startup_timeout
            while True:
                if redis_proc.poll() is not None: raise RuntimeError('private Redis exited; see logs/redis.log')
                try:
                    if redis_command('127.0.0.1',port,'PING') == 'PONG': break
                except (OSError,RuntimeError): pass
                if time.monotonic() > deadline: raise RuntimeError('private Redis startup timed out')
                time.sleep(.1)
        learner = spawn(learner_cmd,'learner',env,service_cpus)
        deadline = time.monotonic()+a.startup_timeout
        while True:
            if learner.poll() is not None: raise RuntimeError('Learner exited during startup; see logs/learner.log')
            if '[Learner] Ready.' in (output/'logs/learner.log').read_text(errors='replace'): break
            if time.monotonic() > deadline: raise RuntimeError('Learner startup timed out; see logs/learner.log')
            time.sleep(.2)
        actors = []
        for i,(name,cmd) in enumerate(actor_commands):
            actor_env = env.copy()
            actor_env.update(AFL_ACTOR_ID=name, AFL_MLP_ROLE=('fast','deep','frontier')[i%3],
                             AFL_ACTOR_SEED=str(secrets.randbits(63)))
            proc = spawn(cmd,name,actor_env,[a.cpus[i]])
            summary['actor_processes'][i].update(pid=proc.pid, mc_seed=actor_env['AFL_ACTOR_SEED'])
            actors.append(proc)
        summary['status']='running'; summary['started_at_utc']=dt.datetime.now(dt.timezone.utc).isoformat(); record()
        print(f'Running {a.actors} Actors; logs and manifest: {output}', flush=True)
        while True:
            if learner.poll() is not None: raise RuntimeError('central Learner exited; stopping campaign')
            if not a.redis_port and redis_proc.poll() is not None: raise RuntimeError('private Redis exited; stopping campaign')
            statuses = [proc.poll() for proc in actors]
            if any(status not in (None,0) for status in statuses): raise RuntimeError(f'Actor failed: {statuses}; see logs')
            if all(status == 0 for status in statuses): break
            time.sleep(.2)
        code=0; summary['status']='completed'
    except Interrupted as exc:
        code=128+exc.signum; summary['status']='interrupted'; summary['signal']=exc.signum
    except Exception as exc:
        summary['status']='failed'; summary['error']=str(exc); print(f'ERROR: {exc}',file=sys.stderr,flush=True)
    finally:
        # Only process groups created by this manager are signalled. External Redis is never stopped.
        for sig in previous: signal.signal(sig,signal.SIG_IGN)
        def stop_group(proc, sig):
            try: os.killpg(proc.pid,sig)
            except ProcessLookupError: pass
        for name,proc in reversed(children):
            if name.startswith('actor'): stop_group(proc,signal.SIGINT)
        deadline=time.monotonic()+15
        while any(proc.poll() is None for name,proc in children if name.startswith('actor')) and time.monotonic()<deadline:
            time.sleep(.1)
        for sig,grace in ((signal.SIGTERM,5),(signal.SIGKILL,2)):
            for _,proc in reversed(children): stop_group(proc,sig)
            deadline=time.monotonic()+grace
            while any(proc.poll() is None for _,proc in children) and time.monotonic()<deadline: time.sleep(.1)
        for name,proc in children:
            proc.wait(timeout=2)
        summary['exit_code']=code
        summary['finished_at_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
        summary['process_exit_codes']={name:proc.returncode for name,proc in children}
        record()
        for sig,handler in previous.items(): signal.signal(sig,handler)
    print(f"Campaign {summary['status']}: {output}",flush=True)
    return code


if __name__ == '__main__':
    try: sys.exit(main())
    except (OSError,RuntimeError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr); sys.exit(1)
