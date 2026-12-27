"""CPU unit tests plus optional end-to-end audit of real development outputs."""
import inspect
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import codec
from codec import Box
import reader
import run_exp3
import trial
import verify_exp3 as audit


class EngineeringTests(unittest.TestCase):
    def test_numbers_and_entities(self):
        for p,y,want in [('CAT','cat',(1,1)), ('Cat','cats',(0,0)), ('', '0',(0,0)),
                         ('1,000.0','1000',(1,1)), ('0','0.0',(1,1)), ('0.1','0',(0,0)),
                         ('95','100',(0,1)), ('105.01','100',(0,0)), ('−10','-10',(1,1)),
                         ('15.2%','15.2',(1,1)),('123456789123456789','123456789123456788',(0,1))]:
            self.assertEqual(reader.score(p,y),want)
            self.assertEqual(audit.compare(p,y),want)

    def test_reader_inputs_and_localization(self):
        self.assertEqual(list(inspect.signature(reader.reader).parameters),['ocr_boxes','query'])
        self.assertEqual(list(inspect.signature(reader.blind).parameters),['query'])
        labels = [Box(.12,.2,'Alpha',.99),Box(.13,.45,'Beta',.99)]
        values = [Box(.85,.2,'89',.99),Box(.5,.45,'42',.99)]
        self.assertEqual(reader.reader(labels+values,'Which country has the highest value?'),
                         (labels[0],0))
        self.assertEqual(reader.reader(labels+values,'What is the value of Beta?')[0].text,'42')
        self.assertIsNone(reader.reader(labels+values,'What is the sum of Alpha and Beta?')[0])
        self.assertEqual(codec.cell(1,1),15)
        for i in range(16):
            self.assertEqual(codec.cell((i%4+.5)/4,(i//4+.5)/4),i)

    def test_layout_and_truncation(self):
        labels = [Box(.13,.24,'βeta',.62,'green'),Box(.55,.76,'19.4%',.96,'blue')]
        encoded = codec.layout(labels,350)
        decoded,block = codec.unpack(encoded+b'pixels')
        self.assertEqual(block,b'pixels')
        for d,orig in zip(decoded,labels):
            self.assertEqual(d.text,orig.text)
            self.assertEqual(d.color,orig.color)
            self.assertLessEqual(abs(d.x-orig.x),.5/255)
        seq = [Box(i/250,.5,str(i**3),.87) for i in range(250)]
        blob = codec.layout(seq,250)
        self.assertLessEqual(len(blob),250)
        self.assertTrue(0<len(codec.unpack(blob)[0])<len(seq))

    def test_receiver_gets_decoded_pixels(self):
        image = np.random.default_rng(123).integers(0,256,(200,300,3),dtype=np.uint8)
        for local in (False,True):
            data = codec.indexed(image,6,900) if local else codec.webp(image,900)
            self.assertTrue(0<len(data)<=900)
            expected = cv2.imdecode(np.frombuffer(data[int(local):],np.uint8),cv2.IMREAD_COLOR)
            with patch.object(codec,'measure',return_value=[[.5,.5,'8',1.]]) as spy:
                box = codec.receive(None,data,local)[0]
                np.testing.assert_array_equal(spy.call_args.args[1],expected)
                if local:
                    self.assertEqual(codec.cell(box.x,box.y),6)

    def test_all_arms_feedback(self):
        class FakeTX:
            def send(self,cap,tile):
                return bytes([tile]),[Box(.3,.3,str(tile),.95)]
        states = {k:({'tile':None},[],7,[]) for k in ('E','X','Blind','K25','K50','K100')}
        with patch.object(trial,'packet',side_effect=lambda out,wire,tile:tile), \
             patch.object(trial,'reader',return_value=(None,3)),patch.object(trial,'blind',return_value=1):
            observations = trial.online(FakeTX(),states,900,'private',None)
        for key,state in observations.items():
            self.assertEqual(state['feedback_bytes'],1)
            self.assertEqual(state['minus']['second'],7)
            self.assertEqual(state['plus']['second'],1 if key=='Blind' else 3)

    def test_mmi_conjunction(self):
        m = {f'{arm}-{base}/{key}':[.04,.001,.08] for arm,base in audit.TESTS
             for key in ['1','0.75','mean','high']}
        m.update({'hit_gain':[.1], 'E-X/0':[-.01], 'E-X/1':[.04], 'interaction':[.05]})
        self.assertTrue(run_exp3.decision(m)['joint_pass'])
        m['E-K/mean'][0] = .029
        self.assertEqual(run_exp3.decision(m),audit.adjudicate(m))
        self.assertFalse(run_exp3.decision(m)['joint_pass'])

    def test_unbalanced_paired_bootstrap(self):
        sample = [dict(table_cluster_id=i,value=v) for i,v in [('a',1),('a',1),('b',0)]]
        with patch.object(run_exp3,'metrics',side_effect=lambda r,c:{'v':r['value']}):
            self.assertEqual(run_exp3.estimate(sample,{})['v'],[2/3,0,1])


@unittest.skipUnless(os.getenv('EXP3_OUT'),'Set EXP3_OUT to include real output audit')
class DevelopmentTests(unittest.TestCase):
    def test_independent_reproduction(self):
        root = Path(os.environ['EXP3_OUT'])
        summary = Path(os.getenv('EXP3_SUMMARY','dev_summary.json'))
        result = audit.verify(root,summary,Path(os.environ['EXP3_MANIFEST']))
        self.assertLess(result['max_abs_error'],1e-12)

    def test_frozen_replay(self):
        root = Path(os.environ['EXP3_OUT'])
        rerun = root/'replay'
        audit.verify(rerun,rerun/'summary.json',Path(os.environ['EXP3_MANIFEST']),root/'calibration.json')
        actual = audit.read_lines(rerun/'dev_per_sample.jsonl')
        expected = [r for r in audit.read_lines(root/'dev_per_sample.jsonl') if r['role']=='dev_eval']
        self.assertEqual(len(actual),len(expected))
        for a,b in zip(actual,expected):
            self.assertEqual(a,b)
        original = json.loads(Path(os.getenv('EXP3_SUMMARY','dev_summary.json')).read_bytes())
        frozen = json.loads((rerun/'summary.json').read_bytes())
        for k,m in frozen['results'].items():
            self.assertEqual(m,original['results'][k])


if __name__=='__main__':
    unittest.main()
