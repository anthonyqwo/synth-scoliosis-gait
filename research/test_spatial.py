"""Data-free E12 checks."""
import unittest
from unittest.mock import patch
import json
from pathlib import Path

import numpy as np

from .generate import plausible, retarget
from .source import samples


class SpatialTests(unittest.TestCase):
    def test_angle_and_reflection(self):
        p = np.zeros((17,6))
        p[:,1] = np.linspace(1,0,17)
        p[:,0] = .03*np.sin(np.pi*p[:,1])
        p[:,3] = .1
        p[:,4] = .2
        p[:,5] = np.linspace(-.21,.28,17)
        template = np.tile([[[-.03,.02,0],[.03,.02,0],[.03,-.02,0],[-.03,-.02,0]]],(17,1,1))
        for target in (2.,10.,35.):
            a,angle = retarget(p,template,target,False)
            b,angle_m = retarget(p,template,target,True)
            np.testing.assert_allclose(a*[ -1,1,1,1,-1,-1],b,atol=1e-6)
            np.testing.assert_allclose([angle,angle_m],target,atol=.001)
        with self.assertRaises(ValueError):
            retarget(p*0,template,10,False)

    def test_source_uses_spatial_clips(self):
        root = Path('fake/sil')
        paths = {i:root/i/'positive'/'000_180'/'clip.pkl' for i in ['real','S_test']}
        with patch('research.source.train',return_value=(root,paths)) as load, \
                patch.object(Path,'exists',return_value=False), \
                patch.object(Path,'read_text',return_value=json.dumps(dict(clip='a_b.npz',curve='c'))):
            rows = samples('E12')
        load.assert_called_once_with('E12')
        self.assertEqual(rows[-1],('S_test',paths['S_test'],1,'motion-a','c','positive'))

    def test_temporal_excludes_view_transition(self):
        from .paired_quality import temporal
        x = np.zeros((90,64,64),dtype=np.uint8)
        x[45:] = 255
        self.assertEqual(temporal(x),0)
        x[1] = 255
        self.assertAlmostEqual(temporal(x),2/88)

    def test_recheck_after_scaling(self):
        p = np.zeros((17,6))
        p[:,1] = np.linspace(1,0,17)
        p[8,0] = .04
        p[:,5] = np.linspace(-.1,.1,17)
        tpl = np.tile([[[-.03,.02,0],[.03,.02,0],[.03,-.02,0],[-.03,-.02,0]]],(17,1,1))
        result,angle,mix = retarget(p,tpl,35,False,True)
        self.assertGreater(mix,0)
        self.assertTrue(plausible(result))
        self.assertAlmostEqual(angle,35,places=3)
