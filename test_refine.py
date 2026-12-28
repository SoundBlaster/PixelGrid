import unittest
import numpy as np
from refine import variants
from pixelgrid import recover
from test_pixelgrid import warp


class RefinementTests(unittest.TestCase):
    def test_baseline_matches_strip_model(self):
        src = np.random.default_rng(42).integers(0, 256, (19, 23, 3), dtype=np.uint8)
        img = warp(src, .6)
        expected, _ = recover(img, mode='adaptive', grid=(23, 19))
        grid = np.array(img.convert('RGBA'))
        all_runs = {k: out for k, out, score in variants(grid, (23, 19))}
        np.testing.assert_array_equal(expected, all_runs['B'])
        self.assertEqual(set(all_runs), {'B','M','P','C','MP','MC','PC','MPC'})
        for key, out, score in variants(grid, (23,19), {'MPC'}):
            self.assertEqual(key, 'MPC')
            np.testing.assert_array_equal(out, all_runs[key])
            self.assertTrue(np.all((0<=score)&(score<=1)))

    def test_aligned(self):
        src = np.random.default_rng(8).integers(0, 256, (17,21,3), dtype=np.uint8)
        grid = np.asarray(warp(src, 0).convert("RGBA"))
        for key, out, _ in variants(grid, (21,17)):
            np.testing.assert_array_equal(out[...,:3],src,err_msg=key)
