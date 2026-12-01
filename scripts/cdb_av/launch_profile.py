"""Launch a verified deployment profile in the foreground;never reuse a busy GPU."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from deployment_bundle import verify


def plan(root, profile, gpu, port, seed, run_dir, inherited=None, kv_policy="complete"):
    manifest = verify(root)
    if kv_policy not in ('complete', 'safe_sequence', 'model_domains', 'domain_sequence', 'domain_refill'):
        raise ValueError('Unknown KV reservation policy')
    features = {'safe_sequence': ('cdb_av_kv_safety.py',),
                'model_domains': ('cdb_av_kv_domains.py',),
                'domain_sequence': ('cdb_av_kv_domains.py', 'cdb_av_kv_domain_safety.py'),
                'domain_refill': ('cdb_av_kv_domains.py', 'cdb_av_kv_domain_safety.py', 'cdb_av_kv_progress.py')}
    if (kv_policy in features
            and not all((root/'source/vllm/v1/spec_decode'/name).is_file()
                        for name in features[kv_policy])):
        raise ValueError('Deployment does not implement KV policy: '+kv_policy)
    profiles = json.loads((root/'PROFILES.json').read_text())
    if profile not in profiles:
        raise ValueError('Unknown deployment profile: '+profile)
    command = profiles[profile]['command'].copy()
    command[0] = str(root/'python')
    for flag,value in [('--port',port),('--seed',seed)]:
        command[command.index(flag)+1] = str(value)
    env = {k:v for k,v in (os.environ if inherited is None else inherited).items()
           if not k.startswith(('CDB_','BASELINE_','VLLM_','CUDA_'))
           and k not in ('PYTHONPATH','PYTHONHOME','PYTHONSTARTUP')}
    env.update(profiles[profile]['environment'])
    if kv_policy == 'domain_refill':
        env.update(profiles[profile].get('domain_refill_environment', {}))
    for key in ['PYTHONPATH','PYTHONHOME','PYTHONSTARTUP']:
        env.pop(key,None)
    env.update(CUDA_VISIBLE_DEVICES=str(gpu),BASELINE_OBSERVE_DIRECTORY=str(run_dir/'observer'),
               CDB_AV_KV_RESERVATION_POLICY=kv_policy)
    return dict(command=command,environment=env,source_commit=manifest['source_commit'],
                package=str(root),profile=profile,GPU_index=gpu)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package',type=Path,required=True)
    parser.add_argument('--profile',required=True)
    parser.add_argument('--gpu',type=int,default=3)
    parser.add_argument('--port',type=int,default=18136)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--kv-reservation-policy',choices=('complete','safe_sequence','model_domains','domain_sequence', 'domain_refill'),default='complete')
    args=parser.parse_args();root=args.package.resolve();run_dir=args.run_dir.resolve()
    value=plan(root,args.profile,args.gpu,args.port,args.seed,run_dir,kv_policy=args.kv_reservation_policy)
    public={k:v for k,v in value.items() if k!='environment'}
    public['environment']={k:v for k,v in value['environment'].items() if k.startswith(('CDB_','BASELINE_','VLLM_','CUDA_'))}
    if args.dry_run:
        print(json.dumps(public,indent=2));return
    import fcntl
    uuid=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    with ExitStack() as stack:
        locks=[]
        legacy=Path('/home/yypan/CDB-AV/baseline-comparison-20261113')/('gpu'+str(args.gpu)+'.lock')
        lock_paths=([legacy] if legacy.parent.is_dir() else [])+[Path('/tmp/cdb-av-'+uuid+'.lock')]
        for path in lock_paths:
            lock=stack.enter_context(path.open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
        busy=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        if busy:raise RuntimeError('Selected GPU already has compute processes')
        run_dir.mkdir(parents=True,exist_ok=False);(run_dir/'observer').mkdir()
        (run_dir/'observer/epoch.txt').write_text('measurement')
        public['GPU_UUID']=uuid
        (run_dir/'LAUNCH.json').write_text(json.dumps(public,indent=2)+'\n')
        def terminate(signum,frame):raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,terminate)
        proc=subprocess.Popen(value['command'],env=value['environment'],cwd=run_dir,
                              start_new_session=True,pass_fds=tuple(lock.fileno() for lock in locks))
        (run_dir/'PROCESS.json').write_text(json.dumps(dict(API_pid=proc.pid,process_group=proc.pid),indent=2)+'\n')
        try:proc.wait()
        except KeyboardInterrupt:pass
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        if proc.returncode not in (0,-signal.SIGTERM):
            raise SystemExit(proc.returncode if proc.returncode>0 else 1)


if __name__=='__main__':main()
