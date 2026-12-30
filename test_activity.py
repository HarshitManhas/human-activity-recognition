import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from data_kth import ACTIONS, PEOPLE, STEPS, build_dataset, motion
from activity import METHODS, OUT, Recognizer, partition, scores, augment
from predict import resample, classify

class TestActivity(unittest.TestCase):
    def test_subject_split(self):
        all_people=[i for ids in PEOPLE.values() for i in ids]
        self.assertEqual(sorted(all_people),list(range(1,26)))
        test=pd.read_csv(OUT/'predictions.csv')
        self.assertEqual(sorted(test.person.unique()),sorted(PEOPLE['test']))
        self.assertTrue(test.id.is_unique)
        self.assertTrue((test.end<=test.video_frames).all())

    def test_static_and_short_clips(self):
        clip=np.zeros((30,60,80),dtype=np.uint8)
        self.assertEqual(motion(clip).shape,(STEPS,3,24,32))
        self.assertEqual(float(np.abs(motion(clip)).max()),0.)
        with self.assertRaises(ValueError):
            motion(clip[:10])
        self.assertEqual(len(resample(clip,30)),25)

    def test_flip_direction(self):
        torch.manual_seed(42)
        x=torch.ones(20,STEPS,3,24,32)
        y=augment(x)
        self.assertTrue((y[:,:,1]<0).any() and (y[:,:,1]>0).any())
        self.assertTrue(torch.equal(x[:,:,[0,2]],y[:,:,[0,2]]))

    def test_selection(self):
        val=pd.read_csv(OUT/'validation.csv')
        cfg=json.loads((OUT/'config.json').read_text())
        top=val.sort_values(['macro_f1','cross_entropy'],ascending=[False,True]).iloc[0]
        self.assertEqual(cfg['selected'],top.model)

    def test_metrics(self):
        rows=pd.read_csv(OUT/'predictions.csv')
        table=pd.read_csv(OUT/'metrics.csv').set_index('model')
        y=np.array([ACTIONS.index(v) for v in rows.action])
        with np.load(OUT/'probabilities.npz') as saved:
            for method in METHODS:
                p=saved[method]
                np.testing.assert_allclose(p.sum(1),1,atol=1e-5)
                labels=p.argmax(1)
                np.testing.assert_array_equal(np.array(ACTIONS)[labels],rows[method])
                np.testing.assert_allclose(scores(y,labels),table.loc[method,['accuracy','macro_f1']].to_numpy())

    def test_inference(self):
        seq=np.zeros((50,60,80),dtype=np.uint8)
        seq[:,20:40,30:44]=255
        out=classify(seq,Recognizer())
        self.assertEqual(list(out.index),METHODS)
        np.testing.assert_allclose(out.sum(1),1,atol=1e-5)

    @unittest.skipUnless(Path('data/motion.npz').exists(),'Requires downloaded KTH dataset cache')
    def test_replay(self):
        x,meta=build_dataset()
        self.assertEqual(len(meta),2391)
        self.assertEqual(meta.groupby('person').split.nunique().max(),1)
        self.assertEqual(set(meta[meta.split=='train'].person),set(PEOPLE['train']))
        test,_=partition(x,meta,'test')
        output=Recognizer().predict(test)
        with np.load(OUT/'probabilities.npz') as ref:
            for m in METHODS:
                np.testing.assert_allclose(output[m],ref[m],atol=2e-5,rtol=1e-4)

if __name__=='__main__':
    unittest.main()
