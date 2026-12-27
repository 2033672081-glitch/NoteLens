import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from app import agent_step4_cli as cli
from app.step4_omr.agent_delivery import inspect_run
from app.step4_omr.agent_quality import diagnostics, final_checks, layout_checks, same_draft
from app.step4_omr.verifier import verify_measure


class AgentQualityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.rd = Path(temp.name)
        self.tasks = self.rd / 'step4_omr/agent_tasks'
        self.tasks.mkdir(parents=True)
        self.row = dict(page_no=1, system_idx=1, unit_key='u', window_file='x.png', measures=[2])
        self.manifest = self.tasks / 'manifest.json'
        self.manifest.write_text(json.dumps(dict(windows=[self.row],run_id=self.rd.name)))
        self.event = dict(kind='note',type='half',dots=1,pitch='E4')
        self.bar = dict(global_m=2,time_sig='3/4',voices=[dict(events=[self.event])])
        self.doc = dict(self.row,measures=[self.bar])
        self.obs = {'1':dict(m=2,meter='3/4',detail='beat 1 dotted half E4',marks=[],verified_absent=True)}

    def check(self, **kw):
        return inspect_run(self.rd,cli._win_fname,snapshot={'u::x.png':self.doc},show_review=True,**kw)

    def confirm(self):
        token=self.check()['review']['review_token']
        return self.check(confirm=1,token=token,evidence=json.dumps(self.obs))

    def test_unknown_and_free_never_exact(self):
        for ts, free, kind in ((None,False,'unknown'),('3/4',True,'free'),('3/4',False,'exact')):
            v=verify_measure(dict(self.bar,time_sig=ts,unmeasured=free), active_ts_str=None,
                n_staves=1,is_unpitched=False,barline_trust='high',unit_trust='high')
            self.assertEqual(v['beat_check'],kind)
            self.assertEqual(bool(v['voice_beats'][0]['exact']),kind=='exact')

    def test_retries_do_not_hide_missing_meter(self):
        self.bar.pop('time_sig')
        self.doc.update(save_attempt=3,save_needs_fix=False)
        self.assertEqual(self.check()['first_quality_repair']['reason'],'unknown_meter')
        self.doc['entry_state']={'time_sig':'3/4'}
        self.assertTrue(self.confirm()['ok'])

    def test_merged_and_tuplet(self):
        self.bar['voices'][0]['events']=[self.event]*2
        self.assertTrue(self.check()['blocked_by_rhythm'])
        self.bar['voices'][0]['events']=[dict(self.event,type='eighth',dots=0,tuplet=dict(actual=3,normal=2))]*9
        self.assertEqual(self.check()['review']['windows'][0]['rhythm'][0]['issue'],'')
        self.assertTrue(self.confirm()['ready_to_compile'])

    def test_generic_evidence_rejected(self):
        rev=self.check()['review']
        self.assertTrue(self.check(confirm=1,token=rev['review_token'],evidence='all notes reviewed')['blocked_by_visual_evidence'])
        self.obs['1'].pop('verified_absent')
        self.assertFalse(self.confirm()['ok'])

    def test_omitted_marks_and_keys(self):
        self.bar['header_directions']=[dict(type='dynamics',value='p')]
        self.bar['attributes_changes']=[dict(staff=1,fifths=-2)]
        self.assertFalse(self.confirm()['ok'])
        self.obs['1'].update(marks=['dynamics'],key_changes=[-2])
        self.assertTrue(self.confirm()['ok'])
        self.event['pitch']='F4'
        self.assertFalse(self.check()['ok'])

    def test_free_evidence(self):
        self.bar['unmeasured']=True
        self.obs['1']['meter']='free'
        self.assertFalse(self.confirm()['ok'])
        self.obs['1']['free_reason']='printed cadenza without barlines'
        self.assertTrue(self.confirm()['ok'])

    def test_ossia_hint(self):
        page=dict(systems=[dict(system_idx=i,sp=sp) for i,sp in enumerate([11,8,11])])
        self.assertEqual(layout_checks(page)[0]['system_idx'],1)
        self.assertEqual(len(page['systems']),3)

    def test_draft_match_only_hint(self):
        self.bar['voices'][0]['events']=[self.event]*6
        self.assertTrue(same_draft([self.bar],{2:[dict(type_draft='half',pitch_draft='E4',dots=1)]*6}))

    def test_empty_patch_preserves_page(self):
        p=self.rd/'step2_roster.json'
        orig=json.dumps(dict(pages=[dict(page_no=1,resolved_staves=[dict(staff_id=1)])]))
        p.write_text(orig)
        r=cli.cmd_step2_apply(self.rd,json.dumps(dict(pages=[dict(page_no=1,staves=[])])))
        self.assertFalse(r['ok'])
        self.assertEqual(p.read_text(),orig)

    def test_invalid_barline_patch(self):
        p=self.rd/'step3_page_layout.json'
        orig=json.dumps(dict(pages=[dict(page_no=1,systems=[dict(system_idx=1)])]))
        p.write_text(orig)
        for v in ({'barlines':[1,3]},dict(barline_overrides=[dict(page_no=1,systems_xs={'1':[10,5]})])):
            self.assertFalse(cli.cmd_step3_fix(self.rd,json.dumps(v))['ok'])
            self.assertEqual(p.read_text(),orig)

    def test_layout_wrapper_and_expired_manifest(self):
        p=self.rd/'step3_page_layout.json'
        layout=dict(layout_run_id='old',total_measures=2,pages=[dict(page_no=1,systems=[dict(system_idx=1)])])
        p.write_text(json.dumps(layout))
        self.manifest.write_text(json.dumps(dict(windows=[self.row],layout_run_id='old')))
        with patch('app.score_cropper.apply_step3_barline_override',return_value=dict(layout=layout)):
            r=cli.cmd_step3_fix(self.rd,json.dumps(dict(barline_overrides=[dict(page_no=1,systems_xs={'1':[0,50,100]})])))
        self.assertEqual(r['total_measures'],2)
        self.assertTrue(self.check()['blocked_by_manifest'])

    def test_bad_xml_not_eligible_for_sync(self):
        p=self.rd/'out.xml'
        p.write_text('<score-partwise/>')
        report=dict(status='WARN',measures_total=143,measures_beat_exact=34)
        quality=final_checks(report,{},[],p,{},dict(measures_total=138,after_ghost_exact=138))
        self.assertEqual(quality['final_total'],143)
        self.assertIn('widespread_beat_errors',quality['blockers'])

    def test_support_bundle_scope(self):
        (self.rd/'llm_config.json').write_text('secret')
        (self.rd/'source.pdf').write_bytes(b'pdf')
        with zipfile.ZipFile(diagnostics(self.rd,{})['path']) as archive:
            self.assertEqual(set(archive.namelist()),{'diagnostic.json','step4_omr/agent_tasks/manifest.json'})

    def test_all_prompts(self):
        for mode in ('standard','precision','workbuddy'):
            txt=cli.build_agent_full_pipeline_prompt(profile=mode)
            for word in ('evidence_schema','first_quality_repair','systems_xs','time_sig','diagnostic-zip'):
                self.assertIn(word,txt)
            self.assertNotIn('NEVER run '+chr(96)+'step3-fix'+chr(96)+' a second time',txt)
