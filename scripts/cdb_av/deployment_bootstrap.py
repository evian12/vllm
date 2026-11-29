"""Explicit dependency/source bootstrap; also used by multiprocessing children.

This isolates package imports, not an operating-system security sandbox.
"""
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys


def configure(root):
    root = root.resolve()
    if not sys.flags.no_site:
        raise RuntimeError('Deployment bootstrap requires Python -S')
    declared = json.loads((root/'DEPENDENCIES.json').read_text())
    stdlib = Path(declared['stdlib']).resolve()
    dependencies = Path(declared['site_packages']).resolve()
    if not stdlib.is_dir() or not dependencies.is_dir():
        raise RuntimeError('Declared external Python dependency directories missing')
    paths = [root/'runtime', root/'source', dependencies]
    # Reproduce the one required dependency .pth path without executing .pth code.
    cutlass = dependencies/'nvidia_cutlass_dsl/dsl_packages'
    if cutlass.is_dir():
        paths.append(cutlass)
    paths += [stdlib.parent/('python'+str(sys.version_info.major)+str(sys.version_info.minor)+'.zip'), stdlib, stdlib/'lib-dynload']
    sys.path[:] = [str(path) for path in paths]
    sys.dont_write_bytecode = True
    spec = importlib.util.find_spec('vllm')
    if spec is None or spec.origin is None or not Path(spec.origin).resolve().is_relative_to(root/'source'):
        raise RuntimeError('vLLM must resolve exclusively from the deployment source')
    if any(name.startswith('__editable__') for name in sys.modules):
        raise RuntimeError('Unexpected editable import hook')
    executable = root/'python'
    sys.executable = str(executable)
    import multiprocessing
    multiprocessing.set_executable(str(executable))
    if os.environ.get('CDB_DEPLOY_BOOT_TRACE'):
        trace = Path(os.environ['CDB_DEPLOY_BOOT_TRACE'])
        trace.mkdir(parents=True, exist_ok=True)
        (trace/(str(os.getpid())+'.json')).write_text(json.dumps(dict(
            pid=os.getpid(), parent=os.getppid(), no_site=bool(sys.flags.no_site), root=str(root),
            executable=sys.executable, vllm_origin=spec.origin, sys_path=list(sys.path),
            editable_hooks=[name for name in sys.modules if name.startswith('__editable__')]), indent=2)+'\n')
    # -S deliberately disables automatic sitecustomize in all processes.
    # Install the declared package hooks explicitly, including in spawned Workers.
    runpy.run_path(str(root/'runtime/sitecustomize.py'), run_name='_cdb_deployment_sitecustomize')
    return declared


def main():
    root = Path(__file__).resolve().parent.parent
    declared = configure(root)
    args = sys.argv[1:]
    optimize = 0
    while args and args[0] in ('-S', '-s', '-B', '-u', '-E', '-O', '-OO'):
        flag = args.pop(0)
        if flag in ('-O', '-OO'):
            optimize = max(optimize, len(flag)-1)
    if sys.flags.optimize < optimize:
        interpreter = declared['interpreter']
        os.execv(interpreter, [interpreter, '-S', '-'+('O'*optimize),
                              str(Path(__file__).resolve()), *args])
    if not args:
        raise RuntimeError('Expected -m, -c or an explicit Python script')
    if args[0] == '-m' and len(args) >= 2:
        sys.argv = args[1:]
        runpy.run_module(args[1], run_name='__main__', alter_sys=True)
    elif args[0] == '-c' and len(args) >= 2:
        sys.argv = ['-c']+args[2:]
        exec(compile(args[1], '<deployment-command>', 'exec'), {'__name__': '__main__'})
    else:
        script = Path(args[0]).resolve()
        if not script.is_file():
            raise RuntimeError('Python script does not exist')
        sys.argv = [str(script)]+args[1:]
        runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
