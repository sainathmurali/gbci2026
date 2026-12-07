import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gbci.paper import (behavioral_category, trajectory_summary, correlations, cohen_d,
                        group_statistics, validate_runwise, classifier_summary)
from gbci.metrics import five_runwise_metrics, oas_covariances


class PaperTests(unittest.TestCase):
    def test_behavioral_boundaries(self):
        self.assertEqual(behavioral_category(1.),'No Improvement')
        self.assertEqual(behavioral_category(-1.),'No Improvement')
        self.assertEqual(behavioral_category(1.01),'Improved')
        self.assertEqual(behavioral_category(-1.01),'Worsened')

    def test_delta_precedes_group_median(self):
        rows=[]
        for subject,start,end in [('A',0.,20.),('B',100.,1000.),('C',101.,102.)]:
            for run,value in [(1,start),(5,end)]:
                rows.append(dict(Subject=subject,Run=run,Metric_Value=value,Category='Improved',band='broadband',metric='left-right'))
        result=trajectory_summary(pd.DataFrame(rows))
        self.assertEqual(result.loc[result.Run==5,'Median'].iloc[0],20.)

    def test_raw_correlation_filter_has_untrimmed_control(self):
        d=pd.DataFrame(dict(Subject=list('ABCDE'),Run=1,Metric_Value=[.1,.2,.3,3.,4.],Y_Reported_Performance=[1.,3.,2.,5.,4.],metric='left-right',band='alpha',Category='Improved'))
        result=correlations(d);r=result[result.Category=='All'].set_index('Filtering')
        self.assertEqual(r.loc['legacy_raw_abs2','N'],3)
        self.assertEqual(r.loc['untrimmed','N'],5)

    def test_signed_effect(self):
        self.assertAlmostEqual(cohen_d([1.,2.,3.],[4.,5.,6.]),-3.)

    def test_permutation_is_seeded_with_ties(self):
        d=pd.DataFrame(dict(Subject=range(9),Category=['Improved']*3+['No Improvement']*3+['Worsened']*3,Performance_Slope=[0.]*9,feature=[0.,0.,1.,1.,2.,2.,3.,3.,4.]))
        a=group_statistics(d,permutations=50,seed=42)
        b=group_statistics(d,permutations=50,seed=42)
        pd.testing.assert_frame_equal(a,b)
        self.assertGreaterEqual(a.p_permutation.iloc[0],1/51)

    def test_released_cohort_and_mdm(self):
        d=pd.read_csv(ROOT/'data/derived/runwise_metrics.csv');fixed=validate_runwise(d)
        self.assertEqual(len(fixed),6600)
        self.assertEqual(d.drop_duplicates('Subject').Category.value_counts().to_dict(),{'No Improvement':20,'Improved':13,'Worsened':11})
        _,info=classifier_summary(pd.read_csv(ROOT/'data/derived/classifier_results.csv'),d)
        self.assertAlmostEqual(info['Pearson_r'],.3211431391993907)
        self.assertAlmostEqual(info['Pearson_p'],.03354007989816143)

    def test_paper_distinctiveness_scale(self):
        def covs(center):return np.array([np.eye(2)*np.exp(center+x) for x in (-.1,.1)])
        out=five_runwise_metrics(covs(0),covs(1),covs(2))
        self.assertAlmostEqual(out['left-right'],10.)
        self.assertAlmostEqual(out['left-rest'],20.)
        self.assertAlmostEqual(out['stability_left'],1/(1+np.sqrt(2)*.1))

    def test_covariance_validation(self):
        x=np.random.default_rng(4).normal(size=(3,4,100))
        self.assertEqual(oas_covariances(x).shape,(3,4,4))
        with self.assertRaises(ValueError):oas_covariances(np.full((3,4,100),np.nan))
        with self.assertRaises(ValueError):five_runwise_metrics(-np.ones((2,2,2)),np.ones((2,2,2)),np.ones((2,2,2)))


if __name__=='__main__':unittest.main()
