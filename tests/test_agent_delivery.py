import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from app.step4_omr.agent_delivery import inspect_run, audit_export
from app import agent_step4_cli as cli


class DeliveryChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.rd = Path(tmp.name)
        self.tasks = self.rd / 'step4_omr/agent_tasks'
        self.tasks.mkdir(parents=True)
        self.saved = {}
        self.rows = []
        for i in range(1,4):
            row = dict(page_no=1 if i < 3 else 2, unit_key='u'+str(i), measures=[i], window_file='a.png')
            self.rows.append(row)
            self.saved['u%d::a.png'%i] = dict(row, measures=[dict(global_m=i, voices=[
                dict(voice=1, events=[dict(kind='measure_rest',staff=1)])])])
        (self.tasks/'manifest.json').write_text(json.dumps(dict(windows=self.rows,run_id=self.rd.name)))

    def check(self, **kw):
        return inspect_run(self.rd,cli._win_fname,snapshot=self.saved,show_review=True,**kw)

    def verify_page(self):
        rev=self.check()['review']
        return self.check(confirm=rev['page'],token=rev['review_token'],evidence='test: checked rest fixtures')

    def test_missing_window(self):
        self.saved.pop('u2::a.png')
        res=self.check()
        self.assertFalse(res['ok'])
        self.assertEqual(res['pending_windows'],1)
        self.assertEqual(res['first_pending']['measures'],[2])

    def test_mismatch_or_placeholder(self):
        d=self.saved['u2::a.png']
        d['measures'][0]['global_m']=3
        self.assertTrue(self.check()['blocked_by_incomplete_windows'])
        d['measures'][0].update(global_m=2,vlm_notes='MISSING_FROM_VLM_FALLBACK_REST')
        self.assertEqual(self.check()['first_pending']['reason'],'empty_or_placeholder')

    def test_never_skip_required_retry(self):
        d=self.saved['u1::a.png']
        d.update(save_attempt=1,save_needs_fix=True)
        self.assertEqual(self.check()['windows_requiring_retry_count'],1)
        d['save_attempt']=2
        self.assertEqual(self.check()['windows_requiring_retry_count'],0)
        self.assertEqual(self.check()['review_pages_pending'],[1,2])

    def test_confirm_invalidates_only_edited_page(self):
        self.assertFalse(self.check()['ok'])
        self.verify_page()
        self.assertTrue(self.verify_page()['ok'])
        self.saved['u3::a.png']['measures'][0]['header_directions']=[dict(type='words',text='test')]
        self.assertEqual(self.check()['review_pages_pending'],[2])
        self.assertFalse(self.check(confirm=2,token='wrong',evidence='test test')['ok'])

    def test_mismatched_scope(self):
        self.assertTrue(self.check(jobs=[SimpleNamespace(unit_key='u1')])['blocked_by_page_scope'])

    def test_disappearing_category(self):
        output=self.rd/'fake.xml'
        output.write_text('<score-partwise><part><measure><direction><direction-type>'
                          '<words>test</words></direction-type></direction></measure></part></score-partwise>')
        self.saved['u1::a.png']['measures'][0]['header_directions'] = [
            dict(type='words',text='test'),dict(type='dynamics',value='p')]
        audit=audit_export(self.saved.values(),output)
        self.assertEqual(audit['absent_in_export'],['dynamics'])
        self.assertEqual(audit['xml_counts']['words'],1)

    def test_prompt_paths(self):
        for mode in ['standard','precision','workbuddy']:
            for fn in (cli.build_agent_full_pipeline_prompt,cli.build_agent_handoff_prompt):
                result=fn(profile=mode)
                for part in ('first_pending','first_required_retry','marks-review','status --brief','serially'):
                    self.assertIn(part,result)

    def test_partial_even_when_unfixed_allowed(self):
        job=SimpleNamespace(layout_run_id='L',unit_key='u1')
        with patch.object(cli,'load_step4_jobs',return_value=({}, {},[job])), patch.object(cli,'_load_s4a',return_value={}):
            result=cli.cmd_compile(self.rd,allow_unfixed=True)
            self.assertFalse(result['ok'])
            self.assertFalse((self.rd/'step4_omr/step4b_vlm_raw.json').exists())

    def test_stale_layout_missing_reference_window(self):
        from app.step4_omr.agent_delivery import verify_layout
        j = SimpleNamespace(unit_key='u1')
        layout = {'u1':dict(reading_windows=[dict(window_file='a.png'),dict(window_file='b.png')])}
        fail=verify_layout(self.rd,[j],layout,{'u1::a.png':self.saved['u1::a.png']},lambda *_:('simple',''))
        self.assertEqual(fail['mismatched_windows'],['u1::b.png'])

    def test_marks_roundtrip(self):
        row=self.saved['u1::a.png']['measures'][0]
        row['header_directions'] = [dict(type='words',text='original text'),dict(type='dynamics',value='mf')]
        self.assertIn([1,'words','original text'],self.check()['review']['windows'][0]['saved_marks'])

    def test_damaged_manifest(self):
        (self.tasks/'manifest.json').write_text('{')
        self.assertTrue(self.check()['blocked_by_manifest'])
