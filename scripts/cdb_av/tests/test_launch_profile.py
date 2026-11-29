"""Deployment launcher uses the pinned source and explicit environment only."""
import importlib.util
import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

TOOL=Path(__file__).resolve().parents[1]/'launch_profile.py'
if not TOOL.exists():TOOL=Path(__file__).with_name('launch_profile.py')
spec=importlib.util.spec_from_file_location('launch_under_test',TOOL)
module=importlib.util.module_from_spec(spec)
with patch.object(sys,'path',[str(TOOL.parent),*sys.path]):
    spec.loader.exec_module(module)


class LaunchPlanTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.profile=dict(command=['oldpython','-m','server','--port','1','--seed','0'],
            environment={'CDB_AV_WINDOW_H':'8','PYTHONPATH':'stale'})
        (self.root/'PROFILES.json').write_text(json.dumps({'test':self.profile}))
        self.guard=patch.object(module,'verify',return_value={'source_commit':'declared-sha'})
        self.verify=self.guard.start();self.addCleanup(self.guard.stop)
    def call(self,**kw):
        return module.plan(self.root,'test',3,18136,44,self.root/'run',**kw)
    def test_launcher_is_pinned_and_seed_port_are_explicit(self):
        p=self.call(inherited={})
        self.assertEqual(p['command'],[str(self.root/'python'),'-m','server','--port','18136','--seed','44'])
        self.assertEqual(p['source_commit'],'declared-sha');self.verify.assert_called_once_with(self.root)
    def test_old_editable_and_runtime_overrides_removed(self):
        p=self.call(inherited={'PYTHONPATH':'other','PYTHONHOME':'other','PYTHONSTARTUP':'other',
            'CDB_AV_WINDOW_H':'999','CUDA_VISIBLE_DEVICES':'0','PATH':'kept'})
        self.assertFalse({'PYTHONPATH','PYTHONHOME','PYTHONSTARTUP'}&p['environment'].keys())
        self.assertEqual(p['environment']['CDB_AV_WINDOW_H'],'8')
        self.assertEqual(p['environment']['CUDA_VISIBLE_DEVICES'],'3')
        self.assertEqual(p['environment']['PATH'],'kept')
    def test_unknown_profile_rejected(self):
        with self.assertRaisesRegex(ValueError,'Unknown'):
            module.plan(self.root,'missing',3,1,42,self.root/'run',{})
    def test_plan_doesnot_modify_profile_or_create_a_run_directory(self):
        before=(self.root/'PROFILES.json').read_bytes();self.call(inherited={})
        self.assertEqual((self.root/'PROFILES.json').read_bytes(),before)
        self.assertFalse((self.root/'run').exists())


if __name__=='__main__':unittest.main()
