import unittest
import numpy as np
from .hybrid import project


class HybridTests(unittest.TestCase):
    def test_identity_and_views(self):
        seq = np.zeros((3,64,64),np.uint8)
        seq[:,10:52,26:39] = 255
        tracks = np.array([[32,32,13,34,c,14] for c in [1,0,-1]])
        p = np.zeros((17,6))
        p[:,1] = np.linspace(1,0,17)
        original,peaks = project(seq,tracks,p)
        np.testing.assert_array_equal(original,seq)
        np.testing.assert_allclose(peaks,0,atol=1e-6)
        p[:,0] = .12*np.sin(p[:,1]*np.pi)
        moved,peaks = project(seq,tracks,p)
        np.testing.assert_array_equal(moved[1],seq[1])
        np.testing.assert_array_equal(np.sort(moved.reshape(3,-1)),np.sort(seq.reshape(3,-1)))
        centers = [(np.nonzero(f)[1]).mean() for f in moved]
        self.assertGreater(centers[0],centers[1])
        self.assertLess(centers[2],centers[1])
        p[:,2] = p[:,0]
        p[:,0] = 0
        depth,peaks = project(seq,tracks,p)
        self.assertGreater(peaks[1],1)
        self.assertEqual(peaks[0],0)
        self.assertEqual(peaks[2],0)
