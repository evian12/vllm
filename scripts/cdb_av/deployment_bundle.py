"""Create and verify an explicitly host-bound, relocatable CDB deployment.

External Python dependencies, model weights and CUDA libraries remain declared
dependencies. This tool does not freeze or accept the resulting candidate.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile


CRITICAL = ('torch', 'vllm', 'transformers', 'triton', 'flashinfer-python', 'numpy', 'safetensors')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(8<<20), b''):
            h.update(data)
    return h.hexdigest()


def relative(name):
    p = Path(name)
    if p.is_absolute() or not p.parts or '..' in p.parts:
        raise ValueError('Expected a nonempty package-relative path')
    return p


def executable_files(root):
    return {str(path.relative_to(root)) for area in ('source', 'runtime', 'tools')
            for path in (root/area).rglob('*') if path.is_file()
            and path.suffix in ('.py', '.so', '.pyc')}


def abi():
    return dict(SOABI=sysconfig.get_config_var('SOABI'), machine=platform.machine(), system=platform.system())


def verify(root, models=False, environment=True):
    root = root.resolve()
    manifest = read(root/'DEPLOYMENT.json')
    if manifest['abi'] != abi():
        raise RuntimeError('Python/platform ABI mismatch')
    if environment:
        for name, expected in manifest['critical_dependencies'].items():
            if importlib.metadata.version(name) != expected:
                raise RuntimeError('External dependency version mismatch: '+name)
    if any(path.is_symlink() for path in root.rglob('*')):
        raise RuntimeError('Deployment contains an undeclared symbolic link')
    for name, expected in manifest['files'].items():
        path = root/relative(name)
        if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file() or sha(path) != expected:
            raise RuntimeError('Deployment file mismatch: '+name)
    expected = {name for name in manifest['files'] if name.startswith(('source/', 'runtime/', 'tools/'))
                and Path(name).suffix in ('.py', '.so')}
    if executable_files(root) != expected:
        raise RuntimeError('Unmanifested Python/native executable file')
    if models:
        for folder, files in manifest['external_models'].items():
            for name, expected in files.items():
                if sha(Path(folder)/relative(name)) != expected:
                    raise RuntimeError('External model mismatch: '+folder+'/'+name)
    return manifest


def git(source, *args):
    return subprocess.check_output(['git', '-C', str(source), *args], text=True).strip()


def admission_profiles(profiles):
    # The stable profile keeps its frozen scheduler environment. The explicit
    # domain_refill launch uses the audited CDB development configuration.
    options = ['--max-http-requests', '128',
               '--max-http-request-body-bytes', str(4 << 20),
               '--http-request-body-timeout', '30']
    domain_refill_environment = {
        'CDB_AV_DRAFT_EXTENSION': '1',
        'CDB_AV_PRESERVE_PREFILL_KV_HEADROOM': '1',
        'CDB_AV_RECLAIM_READY_ROWS': '0',
    }
    result = {}
    for name, profile in profiles.items():
        command = profile['command']
        overrides = domain_refill_environment.copy()
        if (profile['environment'].get('CDB_AV_INITIAL_ADMIT') == '3'
                and '--max-num-seqs' in command
                and command[command.index('--max-num-seqs') + 1] == '4'):
            overrides['CDB_AV_INITIAL_ADMIT'] = '4'
        result[name] = dict(profile, command=command+options,
                            domain_refill_environment=overrides)
    return result


def build(source, frozen, output, artifacts, expected_commit):
    source, frozen, output = source.resolve(), frozen.resolve(), output.resolve()
    if git(source, 'rev-parse', 'HEAD') != expected_commit or git(source, 'status', '--porcelain'):
        raise RuntimeError('Build requires the declared clean source commit')
    output.mkdir()
    (output/'source').mkdir()
    process = subprocess.Popen(['git', '-C', str(source), 'archive', expected_commit], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=process.stdout, mode='r|') as archive:
            archive.extractall(output/'source', filter='data')
    finally:
        process.stdout.close()
    if process.wait():
        raise RuntimeError('git archive failed')
    # Tracked links may refer only to files within the archived source.
    for path in list((output/'source').rglob('*')):
        if path.is_symlink():
            target = path.resolve()
            if not target.is_relative_to(output/'source') or not target.is_file():
                raise RuntimeError('Unsupported archive link: '+str(path))
            data = target.read_bytes()
            path.unlink()
            path.write_bytes(data)
    for record in artifacts:
        name = relative(record['path'])
        src = source/name
        if sha(src) != record['sha256']:
            raise RuntimeError('Native artifact identity mismatch: '+str(name))
        dest = output/'source'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    shutil.copytree(frozen/'runtime', output/'runtime', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(frozen/'data', output/'data')
    shutil.copytree(frozen/'native_sources', output/'native_sources')
    if (output/'native_sources/cdb_av_prefix_types.c').read_bytes() != (source/'csrc/cdb_av_prefix_types.c').read_bytes():
        raise RuntimeError('Prefix native rebuild source differs from current Git source')
    # The strict auditor is also an executable dependency, not just a setting.
    if (output/'runtime/cdb_ar_output_audit.py').read_bytes() != (source/'scripts/cdb_av/cdb_ar_output_audit.py').read_bytes():
        raise RuntimeError('Frozen runtime output auditor differs from source')
    (output/'tools').mkdir()
    for name in ('deployment_bundle.py', 'deployment_bootstrap.py'):
        shutil.copyfile(Path(__file__).with_name(name), output/'tools'/name)
    deps = dict(interpreter=sys.executable, base_interpreter=sys._base_executable,
                site_packages=sysconfig.get_path('purelib'), stdlib=sysconfig.get_path('stdlib'),
                Python=sys.version, platform=platform.platform(),
                policy='-S; explicit dependency site, source, runtime, stdlib and CUTLASS DSL path; no executable .pth or editable finder')
    write(output/'DEPENDENCIES.json', deps)
    # The wrapper is relocatable and is the interpreter inherited by spawn.
    script = '#!/bin/sh\nset -eu\nROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)\nexec '+shlex.quote(sys.executable)+' -S "$ROOT/tools/deployment_bootstrap.py" "$@"\n'
    (output/'python').write_text(script)
    (output/'python').chmod(0o755)
    reference = read(frozen/'PACKAGE.json')
    profiles = admission_profiles(reference['profiles'])
    write(output/'PROFILES.json', profiles)
    write(output/'EXTERNAL_MODELS.json', reference['external_models'])
    write(output/'DEPLOYMENT_POLICY.json', dict(status='candidate_not_accepted_not_frozen',
        source_commit=expected_commit, models='Only declared target/draft model pairs and immutable profiles tested',
        mutated_weights_sleep_reload='Unvalidated deployment APIs; TargetGraph rejects sleep config; no hotreload certification',
        execution='BF16/FA2,synchronous,singleGPU UniExecutor,original H/K/HF/verification and progress reservation',
        failure='Untrusted ownership ACK retains CPU leases; engine fails closed; recovery uses a fresh process',
        request_scope='Frozen tokenID workload and separately declared text/API boundary probes; not every OpenAI feature',
        HTTP_ingress='Per API worker:128 in-flight requests including SSE cleanup,4MiB wire body,30s total body receive;GET/HEAD health/metrics bypass. Not model-batch multiplicity,multiworker aggregate or RSS bound',
        native_build='Six small C modules can be rebuilt separately; CUDA libraries are pinned reused binaries',
        external_dependencies='Same-host pinned interpreter/site/model/driver dependencies remain external; not fresh-venv or cross-host certification',
        limits='No new TPS gain,full performance acceptance,unbounded soak or comprehensive freeze'))
    files = {str(path.relative_to(output)): sha(path) for path in sorted(output.rglob('*'))
             if path.is_file() and '__pycache__' not in path.parts}
    manifest = dict(source_commit=expected_commit,
        abi=abi(), critical_dependencies={name: importlib.metadata.version(name) for name in CRITICAL},
        external_models=reference['external_models'], files=files, accepted=False, frozen=False,
        provenance='Git archive plus explicit artifact allowlist and frozen runtime; no old source editable imports')
    write(output/'DEPLOYMENT.json', manifest)
    verify(output)
    return manifest


def rebuild(root, output):
    manifest = verify(root)
    output.mkdir()
    records = []
    for name in ['s13_split_prefix', 's18_certificate', 's24_prefix_pack', 's30_prefix_snapshot', 's35_worker_prefix_match', 'cdb_av_prefix_types']:
        source = root/'native_sources'/(name+'.c')
        target = output/('_'+name+sysconfig.get_config_var('EXT_SUFFIX'))
        if name == 'cdb_av_prefix_types':
            args = shlex.split(sysconfig.get_config_var('CC'))+['-shared','-fPIC','-O3','-std=c11','-Wall','-Wextra','-Werror']
            shipped = root/'source/vllm/v1/spec_decode'/target.name
        elif name in ['s13_split_prefix','s18_certificate','s24_prefix_pack']:
            args = ['gcc','-shared','-O3','-fPIC']
            shipped = root/'runtime'/target.name
        else:
            args = shlex.split(sysconfig.get_config_var('LDSHARED'))+['-O3','-fPIC']
            shipped = root/'runtime'/target.name
        args += ['-I'+sysconfig.get_path('include'), source.name, '-o', str(target)]
        subprocess.run(args, cwd=source.parent, check=True)
        records.append(dict(module=name, source_sha256=sha(source), command=args, output_sha256=sha(target),
                            shipped_sha256=sha(shipped), binary_matches_shipped=sha(target)==sha(shipped)))
    write(output/'REBUILD.json', records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    b = sub.add_parser('build')
    for name in ('source','frozen','output','artifacts'):b.add_argument('--'+name,type=Path,required=True)
    b.add_argument('--commit',required=True)
    v = sub.add_parser('verify');v.add_argument('--package',type=Path,required=True);v.add_argument('--models',action='store_true')
    n = sub.add_parser('rebuild-native');n.add_argument('--package',type=Path,required=True);n.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.action=='build':result=build(args.source,args.frozen,args.output,read(args.artifacts),args.commit)
    elif args.action=='verify':result=verify(args.package,models=args.models)
    else:result=rebuild(args.package,args.output)
    print(json.dumps(dict(action=args.action,verified=True,accepted=False,frozen=False,
                         entries=len(result) if isinstance(result,list) else len(result.get('files',{})))))


if __name__=='__main__':
    main()
