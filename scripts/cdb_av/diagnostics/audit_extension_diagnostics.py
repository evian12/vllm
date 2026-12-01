"""Audit two read-only Extension-baseline short diagnoses."""
import hashlib,json,re
from pathlib import Path
BASE=Path('/home/yypan/CDB-AV/results')
BASELINE=BASE/'cdb_draft_extension_adoption_20261201/development'
OUT={}
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for kind in ['shadow','cost']:
 root=BASE/f'cdb_extension_baseline_{kind}_20261201';job=root/f'baseline_{kind}'
 result=read(job/'RESULT.json');assert result['passed'];assert result['source_commit']=='dbb3f587a31c139b4abf8db9eab7c085cf757c6c'
 assert read(root/'STATUS.json')['stage']=='completed'
 assert not read(job/'TEARDOWN.json')['SIGKILL'];assert not read(job/'TEARDOWN.json')['owned_GPU_processes_remaining']
 for phase,n,tokens in [('warmup',16,2885),('measurement',8,16384)]:
  s=result['phases'][phase];assert s['strict_tokens']==tokens and s['AR_tokens']==0
  assert s['summary']['completed']==n and s['summary']['failed']==0 and s['summary']['output_tokens']==tokens
 launch=read(job/'LAUNCH.json');env=launch['environment'];assert env['CUDA_VISIBLE_DEVICES']=='2'
 assert env['CDB_AV_WINDOW_H']=='8' and env['CDB_AV_HF_THRESHOLD']=='0.8' and env['CDB_AV_DRAFT_EXTENSION']=='1'
 assert 'CDB_AV_UNPINNED_READY_SELECTION' not in env
 traces=list((job/'bootstrap').glob('*.json'));assert traces
 for tr in traces:
  t=read(tr);assert t['no_site'] and t['editable_hooks']==[]
  assert Path(t['vllm_origin']).resolve().is_relative_to((root/'candidate/source/vllm').resolve())
 manifest=read(BASELINE/'DEPLOYMENT.json')
 mismatches=[n for n,h in manifest['files'].items() if n.startswith('source/') and sha(root/'candidate'/n)!=h]
 assert not mismatches,mismatches
 obs=next(d for p in (job/'observer').glob('*.json') if (d:=read(p)).get('cdb_output_tokens_audited'))
 assert obs['cdb_output_tokens_audited']==19269
 assert obs['cdb_target_ar_rows']==0
 assert sum(obs.get(f'cdb_phase_{phase}_calls',0) for phase in ['decode','mixed_prefill','mixed_prefill_decode','chunked_draft_prefill'])==obs['cdb_draft_dispatches']
 assert sum(obs.get(f'cdb_phase_{phase}_request_rows',0) for phase in ['decode','mixed_prefill','mixed_prefill_decode','chunked_draft_prefill'])==obs['cdb_draft_request_rows']
 assert obs['cdb_target_prefill_rows']+obs['cdb_target_verify_rows']==obs['cdb_target_request_rows']
 prom=(job/'metrics_after_measurement.prom').read_text()
 preemption_values=re.findall(r'^vllm:num_preemptions_total(?:\{[^}]*\})? (\S+)',prom,re.M);assert preemption_values
 preempt=sum(map(float,preemption_values));assert preempt==0
 out=dict(source_commit=result['source_commit'],passed=True,algorithm_changes=0,requests=24,output_tokens=19269,measurement_requests=8,measurement_output_tokens=16384,failed=0,AR_tokens=0,preemptions=preempt,all_baseline_source_hashes_match=True,plan_sha256=result['phases']['measurement']['summary']['plan_sha256'],scope='diagnostic;not original open128 or performance comparison',observer_scope='warmup plus measurement',observer=obs)
 if kind=='shadow':out['ready_shadow']=read(job/'READY_SHADOW.json')
 else:
  out['cost']=read(job/'COST_CENSUS.json')
  samples=[]
  for line in (job/'server.log').read_text().splitlines():
   if '[CDB_DRAFT_STAGE_TIMING]' in line:samples.append(json.loads(line.split('[CDB_DRAFT_STAGE_TIMING]',1)[1]))
  out['bounded_GPU_samples']=len(samples)
  out['GPU_sample_scope']='Early samples exhausted during warmup; do not describe as long-request stage costs'
  out['cost_measurement_seconds']={k:round(v['total_ms']/1000,6) for k,v in out['cost']['phases']['measurement'].items()}
 (root/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n');OUT[kind]=out
assert OUT['shadow']['plan_sha256']==OUT['cost']['plan_sha256']
print(json.dumps({k:{n:v for n,v in d.items() if n not in ['observer','cost','ready_shadow']} for k,d in OUT.items()},indent=2))
