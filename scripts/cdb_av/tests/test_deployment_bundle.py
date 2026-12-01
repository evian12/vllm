"""Deployment integrity and real relocated multiprocessing bootstrap controls."""
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1]/'deployment_bundle.py'
if not TOOL.exists():
    TOOL = Path(__file__).with_name('deployment_bundle.py')
spec = importlib.util.spec_from_file_location('deployment_under_test', TOOL)
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)/'payload'
        for area in ['source/vllm', 'runtime', 'tools', 'deps']:
            (self.root/area).mkdir(parents=True)
        (self.root/'source/vllm/__init__.py').write_text('marker="relocated-source"\n')
        (self.root/'runtime/sitecustomize.py').write_text('import os\nos.environ["BOOTSTRAP_HOOK"]="installed"\n')
        (self.root/'tools/deployment_bootstrap.py').write_bytes(TOOL.with_name('deployment_bootstrap.py').read_bytes())
        self.dependencies = dict(stdlib=sysconfig.get_path('stdlib'), site_packages=str(self.root/'deps'), interpreter=sys._base_executable)
        bundle.write(self.root/'DEPENDENCIES.json', self.dependencies)
        (self.root/'python').write_text('#!/bin/sh\nROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)\nexec '+shlex.quote(sys.executable)+' -S "$ROOT/tools/deployment_bootstrap.py" "$@"\n')
        (self.root/'python').chmod(0o755)
        self.manifest = dict(abi=bundle.abi(), critical_dependencies={}, external_models={},
            files={str(p.relative_to(self.root)): bundle.sha(p) for p in self.root.rglob('*') if p.is_file()})
        bundle.write(self.root/'DEPLOYMENT.json', self.manifest)

    def run_bootstrap(self, *args):
        env = dict(os.environ, PYTHONPATH='/does/not/exist', PYTHONDONTWRITEBYTECODE='1')
        return subprocess.run([str(self.root/'python'), *args], cwd=self.temp.name, env=env,
                              capture_output=True, text=True, timeout=30)

    def test_profiles_add_explicit_ingress_limits_without_mutating_reference(self):
        reference = {"model_1024": dict(command=["python", "-m", "server"],
                                      environment={"H": "8"})}
        hardened = bundle.admission_profiles(reference)
        self.assertEqual(reference["model_1024"]["command"], ["python", "-m", "server"])
        args = hardened["model_1024"]["command"]
        self.assertEqual(args[:3], reference["model_1024"]["command"])
        self.assertEqual(args[args.index("--max-http-requests")+1], "128")
        self.assertEqual(args[args.index("--max-http-request-body-bytes")+1], "4194304")
        self.assertEqual(args[args.index("--http-request-body-timeout")+1], "30")
        self.assertEqual(hardened["model_1024"]["environment"], {"H": "8"})

    def test_clean_manifest_and_corruption(self):
        bundle.verify(self.root, environment=False)
        (self.root/'source/vllm/__init__.py').write_text('marker="changed"\n')
        with self.assertRaisesRegex(RuntimeError, 'mismatch'):
            bundle.verify(self.root, environment=False)

    def test_new_executable_and_bytecode_rejected(self):
        for name in ['unexpected.py', 'unexpected.pyc']:
            with self.subTest(name=name):
                p = self.root/'runtime'/name
                p.write_bytes(b'not in manifest')
                with self.assertRaisesRegex(RuntimeError, 'Unmanifested'):
                    bundle.verify(self.root, environment=False)
                p.unlink()

    def test_unmanifested_directory_symlink_rejected(self):
        (self.root/'source/alias').symlink_to(self.root/'runtime', target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, 'symbolic link'):
            bundle.verify(self.root, environment=False)

    def test_manifest_path_escape_rejected(self):
        self.manifest['files']['../escape.py'] = 'ignored'
        bundle.write(self.root/'DEPLOYMENT.json', self.manifest)
        with self.assertRaises(ValueError):
            bundle.verify(self.root, environment=False)

    def test_abi_mismatch_rejected(self):
        self.manifest['abi']['SOABI'] = 'unsupported'
        bundle.write(self.root/'DEPLOYMENT.json', self.manifest)
        with self.assertRaisesRegex(RuntimeError, 'ABI'):
            bundle.verify(self.root, environment=False)

    def test_integrity_check_survives_python_optimized_mode(self):
        (self.root/'source/vllm/__init__.py').write_text('changed=True\n')
        code = 'import importlib.util; s=importlib.util.spec_from_file_location("t",'+repr(str(TOOL))+'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); m.verify(__import__("pathlib").Path('+repr(str(self.root))+'),environment=False)'
        p = subprocess.run([sys.executable, '-O', '-c', code], capture_output=True, text=True, timeout=20)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('Deployment file mismatch', p.stderr)

    def test_relocation_and_no_executable_pth(self):
        # Deliberately hostile .pth must not be run, even though dependencies
        # are explicitly present on the import path.
        (self.root/'deps/old_editable.pth').write_text('raise RuntimeError("PTH_EXECUTED")\n')
        moved = self.root.with_name('moved_again')
        self.root.rename(moved)
        self.root = moved
        self.dependencies['site_packages'] = str(self.root/'deps')
        bundle.write(self.root/'DEPENDENCIES.json', self.dependencies)
        p = self.run_bootstrap('-c', 'import vllm,os,sys,json; print(json.dumps([vllm.marker,vllm.__file__,os.environ["BOOTSTRAP_HOOK"],sys.flags.no_site]))')
        self.assertEqual(p.returncode, 0, p.stderr)
        value = json.loads(p.stdout)
        self.assertEqual(value[0], 'relocated-source')
        self.assertTrue(value[1].startswith(str(self.root/'source')))
        self.assertEqual(value[2:], ['installed', 1])

    def test_missing_source_cannot_fall_back_to_dependencies(self):
        (self.root/'source/vllm/__init__.py').unlink()
        (self.root/'source/vllm').rmdir()
        (self.root/'deps/vllm').mkdir()
        (self.root/'deps/vllm/__init__.py').write_text('marker="old-source"\n')
        p = self.run_bootstrap('-c', 'import vllm')
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('resolve exclusively', p.stderr)

    def test_bootstrap_applies_optimized_interpreter_flag(self):
        p = self.run_bootstrap('-O', '-c', 'import sys; print(sys.flags.optimize)')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.strip(), '1')

    def test_real_spawn_child_uses_same_relocated_bootstrap(self):
        (self.root/'source/spawn_helper.py').write_text('def report(q):\n import vllm,os,sys\n q.put([vllm.__file__,os.environ.get("BOOTSTRAP_HOOK"),sys.flags.no_site,sys.executable])\n')
        script = self.root/'source/spawn_probe.py'
        script.write_text('import multiprocessing as mp,json\nfrom spawn_helper import report\nif __name__=="__main__":\n c=mp.get_context("spawn");q=c.Queue();p=c.Process(target=report,args=(q,));p.start();print(json.dumps(q.get(timeout=15)));p.join(15);q.close();q.join_thread();assert p.exitcode==0\n')
        p = self.run_bootstrap(str(script))
        self.assertEqual(p.returncode, 0, p.stderr)
        value = json.loads(p.stdout)
        self.assertTrue(value[0].startswith(str(self.root/'source')))
        self.assertEqual(value[1:3], ['installed', 1])
        self.assertEqual(value[3], str(self.root/'python'))


if __name__ == '__main__':
    unittest.main()
