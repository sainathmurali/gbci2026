"""Checks of paper-figure statistical definitions, independent of real EEG values."""
import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_gbcic_trialwise_results import tag,trajectory_tables,correlations,cohen_d


class PaperResultTests(unittest.TestCase):
    def test_delta_before_group_median_and_run_order(self):
        rows=[]
        for sub,baseline,last in [('A',0.,20.),('B',100.,1000.),('C',101.,102.)]:
            for run,value in [(5,last),(1,baseline)]:
                rows.append(dict(Subject=sub,Run=run,Metric_Value=value,metric='left-right',band='broadband',Category='Improved'))
        raw=pd.DataFrame(rows)
        d=pd.concat([tag(raw,'Static','static',-1,'runs1to5_calibration_sensitivity'),tag(raw,'Trialwise','trial_mean',0,'runs1to5_calibration_sensitivity')])
        summary,_,_=trajectory_tables(d)
        self.assertTrue((summary.loc[summary.Run==5,'Median']==20).all())
        # Median change (20) differs from change in group medians (102-100=2).
        self.assertTrue((summary.loc[summary.Run==1,'Median']==0).all())

    def test_legacy_correlation_filter_is_raw_and_has_untrimmed_control(self):
        d=pd.DataFrame(dict(Subject=list('ABCDE'),Run=1,Metric_Value=[.1,.2,.3,3.,4.],Y_Reported_Performance=[1.,3.,2.,5.,4.],metric='left-right',band='alpha',Category='Improved'))
        both=pd.concat([tag(d,'Static','static',-1,'runs1to5_calibration_sensitivity'),tag(d,'Trialwise','trial_mean',0,'runs1to5_calibration_sensitivity')])
        # Two runs are needed for the descriptive correlation/run slope.
        both=pd.concat([both,both.assign(Run=2)],ignore_index=True)
        result,_,_,_=correlations(both)
        a=result[(result.Source=='Static')&(result.Run==1)&(result.Category=='All')]
        legacy=a[a.Filtering=='legacy_raw_abs2'].iloc[0];untrimmed=a[a.Filtering=='untrimmed'].iloc[0]
        self.assertEqual(legacy.N,3);self.assertEqual(untrimmed.N,5)
        self.assertAlmostEqual(legacy.rho,spearmanr([.1,.2,.3],[1,3,2]).statistic)
        self.assertAlmostEqual(untrimmed.rho,spearmanr(d.Metric_Value,d.Y_Reported_Performance).statistic)

    def test_signed_pooled_cohen_d(self):
        self.assertAlmostEqual(cohen_d([1.,2.,3.],[4.,5.,6.]),-3.)
        self.assertEqual(cohen_d([1.,1.],[1.,1.]),0.)

if __name__=='__main__':unittest.main()
