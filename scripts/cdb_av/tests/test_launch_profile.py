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

    def test_safe_policy_requires_implementation_in_the_verified_package(self):
        with self.assertRaisesRegex(ValueError, 'does not implement'):
            self.call(inherited={}, kv_policy='safe_sequence')
        feature=self.root/'source/vllm/v1/spec_decode/cdb_av_kv_safety.py'
        feature.parent.mkdir(parents=True);feature.write_text('# implemented')
        before=(self.root/'PROFILES.json').read_bytes()
        result=self.call(inherited={'CDB_AV_KV_RESERVATION_POLICY':'complete'},kv_policy='safe_sequence')
        self.assertEqual(result['environment']['CDB_AV_KV_RESERVATION_POLICY'],'safe_sequence')
        self.assertEqual((self.root/'PROFILES.json').read_bytes(),before)

    def test_model_domains_requires_its_own_verified_implementation(self):
        folder=self.root/'source/vllm/v1/spec_decode'
        folder.mkdir(parents=True);(folder/'cdb_av_kv_safety.py').write_text('# older safe feature')
        with self.assertRaisesRegex(ValueError, 'does not implement'):
            self.call(inherited={},kv_policy='model_domains')
        (folder/'cdb_av_kv_domains.py').write_text('# model domains feature')
        before=(self.root/'PROFILES.json').read_bytes()
        result=self.call(inherited={'CDB_AV_KV_RESERVATION_POLICY':'safe_sequence'},kv_policy='model_domains')
        self.assertEqual(result['environment']['CDB_AV_KV_RESERVATION_POLICY'],'model_domains')
        self.assertEqual(result['environment']['CDB_AV_WINDOW_H'],'8')
        self.assertEqual((self.root/'PROFILES.json').read_bytes(),before)
        self.assertFalse((self.root/'run').exists())

    def test_domain_sequence_requires_both_domain_and_vector_implementations(self):
        folder=self.root/'source/vllm/v1/spec_decode';folder.mkdir(parents=True)
        (folder/'cdb_av_kv_domains.py').write_text('# domains')
        with self.assertRaisesRegex(ValueError,'does not implement'):
            self.call(inherited={},kv_policy='domain_sequence')
        (folder/'cdb_av_kv_domain_safety.py').write_text('# vector safety')
        value=self.call(inherited={},kv_policy='domain_sequence')
        self.assertEqual(value['environment']['CDB_AV_KV_RESERVATION_POLICY'],'domain_sequence')
        (folder/'cdb_av_kv_domains.py').unlink()
        with self.assertRaisesRegex(ValueError,'does not implement'):
            self.call(inherited={},kv_policy='domain_sequence')

    def test_domain_refill_requires_progress_implementation(self):
        folder=self.root/'source/vllm/v1/spec_decode';folder.mkdir(parents=True)
        for name in ['cdb_av_kv_domains.py','cdb_av_kv_domain_safety.py']:
            (folder/name).write_text('# previous implementation')
        with self.assertRaisesRegex(ValueError,'does not implement'):
            self.call(inherited={},kv_policy='domain_refill')
        (folder/'cdb_av_kv_progress.py').write_text('# progress implementation')
        value=self.call(inherited={},kv_policy='domain_refill')
        self.assertEqual(value['environment']['CDB_AV_KV_RESERVATION_POLICY'],'domain_refill')
        self.assertNotIn('CDB_AV_DRAFT_EXTENSION', value['environment'])

    def test_adopted_options_apply_only_to_domain_refill(self):
        from deployment_bundle import admission_profiles

        folder = self.root / 'source/vllm/v1/spec_decode'
        folder.mkdir(parents=True)
        for name in ('cdb_av_kv_domains.py', 'cdb_av_kv_domain_safety.py',
                     'cdb_av_kv_progress.py'):
            (folder / name).write_text('# implemented')
        self.profile['command'] += ['--max-num-seqs', '4']
        self.profile['environment']['CDB_AV_INITIAL_ADMIT'] = '3'
        profiles = admission_profiles({'test': self.profile})
        (self.root / 'PROFILES.json').write_text(json.dumps(profiles))

        adopted = self.call(inherited={'CDB_AV_DRAFT_EXTENSION': '0',
                                       'CDB_AV_INITIAL_ADMIT': '2'},
                            kv_policy='domain_refill')['environment']
        self.assertEqual(adopted['CDB_AV_DRAFT_EXTENSION'], '1')
        self.assertEqual(adopted['CDB_AV_PRESERVE_PREFILL_KV_HEADROOM'], '1')
        self.assertEqual(adopted['CDB_AV_RECLAIM_READY_ROWS'], '0')
        self.assertEqual(adopted['CDB_AV_INITIAL_ADMIT'], '4')
        for policy in ('complete', 'domain_sequence'):
            prior = self.call(inherited={}, kv_policy=policy)['environment']
            self.assertEqual(prior['CDB_AV_INITIAL_ADMIT'], '3')
            for key in profiles['test']['domain_refill_environment'].keys() - {'CDB_AV_INITIAL_ADMIT'}:
                self.assertNotIn(key, prior)

        self.profile['command'][-1] = '3'
        smaller = admission_profiles({'test': self.profile})['test']
        self.assertNotIn('CDB_AV_INITIAL_ADMIT', smaller['domain_refill_environment'])

    def test_default_policy_does_not_inherit_experimental_override(self):
        for policy in ['safe_sequence','model_domains','domain_sequence','domain_refill']:
            with self.subTest(policy=policy):
                result=self.call(inherited={'CDB_AV_KV_RESERVATION_POLICY':policy})
                self.assertEqual(result['environment']['CDB_AV_KV_RESERVATION_POLICY'],'complete')

    def test_unknown_policy_is_rejected_before_starting_a_service(self):
        with self.assertRaisesRegex(ValueError, 'Unknown KV'):
            self.call(inherited={},kv_policy='unsafe')


if __name__=='__main__':unittest.main()
