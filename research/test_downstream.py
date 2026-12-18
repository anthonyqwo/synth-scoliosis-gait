"""REP-01 score, pairing and missing-run tests."""
import unittest
from .downstream import metrics,summarize


class DownstreamTests(unittest.TestCase):
    good = [[204,0,0],[0,126,0],[0,0,419]]
    bad = [[204,0,0],[126,0,0],[419,0,0]]

    def test_confusion(self):
        self.assertTrue(all(x==1 for x in metrics(self.good).values()))
        self.assertAlmostEqual(metrics(self.bad)['macro_f1'],408/(749+204)/3)
        with self.assertRaises(ValueError):
            metrics([[0]*3]*3)

    def test_pairs(self):
        data=[('E9',0,self.good,'A'),('E9',1,self.bad,'A'),('E12',1,self.good,'A')]
        _,summary,pairs=summarize(data)
        self.assertEqual(len(pairs),1)
        self.assertEqual(pairs[0]['seed'],1)
        self.assertEqual(pairs[0]['recall_neutral'],100)
        self.assertAlmostEqual(summary[0]['recall_neutral_sd'],.5**.5)
        self.assertEqual(summary[1]['macro_f1_sd'],'')
        with self.assertRaises(ValueError):
            summarize(data+data)
