"""Offline behavioral checks for the model-switch and MTP reset patches; run with the Terminal's own Python."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import unittest

if __name__ == '__main__' and len(sys.argv) == 2:
    sys.path.insert(0, str(Path(sys.argv.pop()).resolve()))
from strata_cli.launch.settings import LaunchSettings
from strata_cli.launch.screens import ModelScreen, PicturesScreen


class SwitchTest(unittest.TestCase):
    def setUp(self):
        self.s = LaunchSettings(name='original', family='qwen', model='IQ3_S', gpus=[0, 1], vision='gpu',
                                tuned_at='2026-12-20', tuned_preset='tuned-id', drafting='dflash2',
                                tune='thorough', tune_allow_small=True, api_key='test-value',
                                extra={'STRATA_VEGA20_W64': '1', 'STRATA_P2P_HANDOFF': '1', '--spec': '4',
                                       'STRATA_VEGA20_MTP_PIPE': '1', 'STRATA_W64_Q8': '1', 'STRATA_UNRELATED': '9'})
        self.ctx = NS(settings=self.s, tune_chosen=True, notes=[], invalidate_rows=Mock(), refresh_disk=Mock(),
                      computer=NS(usable_gpus=[{'arch':'gfx906'}]), catalog=Mock())
        self.screen = NS(ctx=self.ctx, input_open=lambda:False)
        self.screen.reset_vega20_tuning = lambda prev: ModelScreen.reset_vega20_tuning(self.screen, prev)

    def pick(self, *key):
        self.screen.menu = lambda:NS(current=NS(key=key))
        self.screen.rows = [NS(key=key, verdict='fits')]
        ModelScreen.commit(self.screen)

    def check_reset(self):
        self.assertIsNone(self.s.name)
        self.assertFalse(self.s.is_tuned or self.s.tune_allow_small or self.ctx.tune_chosen)
        self.assertEqual(self.s.tune, 'skip')
        self.assertNotIn(self.s.drafting, ('dflash2', 'mtp'))
        self.assertEqual(self.s.extra, {'STRATA_VEGA20_W64':'1','STRATA_P2P_HANDOFF':'1','STRATA_UNRELATED':'9'})
        self.assertEqual((self.s.gpus,self.s.vision,self.s.api_key), ([0,1],'gpu','test-value'))
        self.ctx.invalidate_rows.assert_called_once_with()

    def test_same(self):
        before = self.s.to_dict()
        self.pick('qwen', 'IQ3_S')
        self.assertEqual(self.s.to_dict(), before)
        self.ctx.invalidate_rows.assert_not_called()

    def test_new_quant(self):
        self.pick('qwen', 'IQ3_XXS')
        self.check_reset()

    def test_pipeline_preset(self):
        self.s.drafting = 'mtp'
        self.s.extra.update({k: '1' for k in (
            '--short-read', '--spec-min-p', 'STRATA_ADAPT_MID', 'STRATA_ATTN_LANECELL',
            'STRATA_FUSE_HITS', 'STRATA_FUSE_WAIT', 'STRATA_MMVF_ROWS',
            'STRATA_MTP_2TIER_VOCAB', 'STRATA_MTP_HIP_PRIO',
        )})
        self.pick('qwen', 'IQ3_XXS')
        self.check_reset()

    def test_dual_profile_is_model_specific(self):
        self.s.extra.update({'--expert-profile': '/data/q3-profile.bin', '--layer-split': '23',
                             'STRATA_VEGA20_ADAPT_WORKER': '1', 'STRATA_VEGA20_BOUND_FRESH': '1',
                             'STRATA_VEGA20_BACK_FIRST': '1', 'STRATA_VEGA20_EXPERT_BATCH': '0',
                             'STRATA_QFUSE_HC': '1', '--spec-min-p': '0.70'})
        previous = self.s.vega20_model_key()
        self.assertFalse(self.s.reset_vega20_tuning(previous))
        self.assertIn('--expert-profile', self.s.extra)
        self.pick('qwen', 'IQ3_XXS')
        self.check_reset()

    def test_new_family(self):
        self.pick('qwen36','UD-Q4_K_XL')
        self.check_reset()

    def test_custom(self):
        item = dict(id='mine', base_family='qwen', base_model='IQ3_S', display_name='Other weights')
        with patch('strata_cli.launch.custom.entries',return_value=[item]):
            self.pick('qwen','IQ3_S','mine')
        self.assertEqual(self.s.custom_id,'mine')
        self.check_reset()

    def test_local(self):
        item=dict(candidate_selection=dict(family='qwen',model='IQ3_S',custom=True),file_count=1)
        self.screen.close_field=self.screen.open_field=self.screen.say=Mock()
        with patch('strata_control.models.own_path_problem',return_value=None), \
                patch('strata_control.retired.folder_reason',return_value=None), \
                patch('strata_control.models.plan_import',return_value=item), \
                patch('strata_control.models.import_target',return_value='/models/different.gguf'):
            ModelScreen.check_own(self.screen, '/models/different.gguf')
        self.check_reset()

    def test_manual_off(self):
        self.s.drafting = self.s.mtp = 'off'
        self.pick('qwen','IQ3_XXS')
        self.assertEqual((self.s.drafting,self.s.mtp), ('off','off'))

    def test_other_preset(self):
        self.s.extra = {'--spec':'2'}
        self.pick('qwen','IQ3_XXS')
        self.assertEqual(self.s.extra,{'--spec':'2'})
        self.assertTrue(self.s.is_tuned)

    def test_reader_selection(self):
        self.ctx.catalog.installed_backend.return_value = 'hip'
        with patch('strata_control.vision_reader.find',return_value={'cpu':True,'gpu':True}) as readers:
            for self.s.family in ('qwen','qwen36','unsloth'):
                self.assertTrue(PicturesScreen.has_hip_readers(self.screen))
            readers.return_value = {'cpu':True,'gpu':False}
            self.assertFalse(PicturesScreen.has_hip_readers(self.screen))


if __name__ == '__main__':
    unittest.main()
