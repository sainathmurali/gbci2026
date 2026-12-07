"""Analytical diagonal-SPD tests of the scientific update rules."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.trialwise_feedback import (FeedbackConfig, TrialwiseFeedback, SubsetDispersion,
    modified_dispersion, five_metrics)


def cov(x):return np.eye(2)*np.exp(x)


class FeedbackTests(unittest.TestCase):
    def test_corrected_overlapping_tail(self):
        xs=np.array([0.,1,2,3,4,20])
        # Diagonal affine-invariant distance = sqrt(2)*abs(log scale difference).
        expect=np.mean([np.abs(g-g.mean()).mean()*np.sqrt(2) for g in (xs[:5],xs[-5:])])
        self.assertAlmostEqual(modified_dispersion([cov(x) for x in xs]),expect)
        state=SubsetDispersion()
        for x in xs:value=state.append(cov(x))
        self.assertAlmostEqual(value,expect)

    def test_underfilled_subset_is_unavailable(self):
        self.assertTrue(np.isnan(modified_dispersion([cov(0),cov(1)])))

    def calibrated(self):
        engine=TrialwiseFeedback(FeedbackConfig(queue=2,rest_queue=4,subset=2))
        engine.start_block()
        for i in range(4):engine.update('left' if i%2==0 else 'right',cov(i*.1),cov(i*.03))
        engine.end_block();return engine

    def test_anchor_is_fixed_and_previous_class_holds(self):
        e=self.calibrated(); anchor=e.anchor_means['left'].copy();p=e.anchor_phis['left']
        e.start_block();before=e.means['right'].copy()
        e.update('left',cov(1),cov(.2))
        np.testing.assert_allclose(e.means['right'],before)
        self.assertEqual(e.phis['left'],p) # one within-block sample holds dispersion
        e.update('left',cov(2),cov(.3))
        np.testing.assert_allclose(e.anchor_means['left'],anchor)
        # queue [exp(1)I,exp(2)I], geometric mean exp(1.5)I
        expected=cov(.1*np.log(anchor[0,0])+.9*1.5)
        np.testing.assert_allclose(e.means['left'],expected,rtol=1e-7)

    def test_prefix_causality_and_determinism(self):
        a,b=self.calibrated(),self.calibrated();a.start_block();b.start_block()
        for i in range(5):
            x,y=a.update('left' if i%2==0 else 'right',cov(.4+i*.1),cov(.1+i*.02))
            xx,yy=b.update('left' if i%2==0 else 'right',cov(.4+i*.1),cov(.1+i*.02))
            np.testing.assert_allclose(list(x.values()),list(xx.values()))
        a.update('right',cov(100),cov(-100))
        self.assertFalse(np.allclose(a.means['right'],b.means['right']))

    def test_scale_and_stability_formula(self):
        means={'left':cov(0),'right':cov(1),'rest':cov(2)}
        phis={'left':1.,'right':2.,'rest':3.}
        a=five_metrics(means,phis);b=five_metrics(means,phis,scale=2)
        self.assertAlmostEqual(a['left-right'],np.sqrt(2)/3)
        self.assertAlmostEqual(a['left-rest'],2*np.sqrt(2)/4)
        self.assertEqual(a['stability_right'],1/3)
        self.assertEqual(b['left-rest'],2*a['left-rest'])
        self.assertEqual(b['stability_right'],a['stability_right'])

    def test_indefinite_input_rejected(self):
        e=TrialwiseFeedback();e.start_block()
        with self.assertRaises(np.linalg.LinAlgError):e.update('left',-np.eye(2),np.eye(2))

if __name__=='__main__':unittest.main()
