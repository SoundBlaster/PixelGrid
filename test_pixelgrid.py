"""Run with python -m unittest -v test_pixelgrid from this folder."""
import io
import unittest

import numpy as np
from PIL import Image

from pixelgrid import indexed, recover


def warp(src, amplitude, pitch=12):
    """Render a known grid with varying phase and width along both axes."""
    h, w = src.shape[:2]
    n, m = pitch*h, pitch*w
    v, u = np.mgrid[:n, :m]
    v, u = (v+.5)/n, (u+.5)/m
    x = w*u + amplitude * np.sin(np.pi*u) * np.sin(4*np.pi*v + 5*u)
    y = h*v + amplitude * np.sin(np.pi*v) * np.cos(4*np.pi*u - 4*v)
    return Image.fromarray(src[y.astype(int), x.astype(int)])


class GridTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261228)
        colors = rng.integers(10, 240, (12, 3), dtype='uint8')
        self.sprite = colors[rng.integers(0, len(colors), (40, 50))]

    def test_fractional_pitch(self):
        image = Image.fromarray(self.sprite).resize((640, 512), Image.Resampling.NEAREST)
        out, stats = recover(image)
        self.assertEqual(stats['grid'], [50, 40])
        self.assertEqual(stats['pitch'], [12.8, 12.8])
        np.testing.assert_array_equal(out[:, :, :3], self.sprite)

    def test_smooth_warp(self):
        image = warp(self.sprite, 1.)
        raw, _ = recover(image, grid=(50, 40), mode='uniform')
        out, stats = recover(image)
        self.assertEqual(stats['mode'], 'adaptive')
        self.assertEqual(stats['grid'], [50, 40])
        self.assertGreater(np.count_nonzero(np.any(raw[..., :3] != self.sprite, axis=-1)), 500)
        np.testing.assert_array_equal(out[..., :3], self.sprite)

    def test_variable_width_and_height(self):
        rng = np.random.default_rng(42)
        ry = rng.integers(9, 14, 40)
        rx = rng.integers(9, 14, 50)
        stretched = self.sprite.repeat(ry, axis=0).repeat(rx, axis=1)
        out, _ = recover(Image.fromarray(stretched), grid=(50, 40), mode='adaptive')
        np.testing.assert_array_equal(out[..., :3], self.sprite)

    def test_jpeg(self):
        stream = io.BytesIO()
        warp(self.sprite, 0).save(stream, 'JPEG', quality=92, subsampling=2)
        stream.seek(0)
        with Image.open(stream) as image:
            out, stats = recover(image)
        self.assertEqual(stats['grid'], [50, 40])
        self.assertLess(np.abs(out[..., :3].astype(float) - self.sprite).mean(), 4)

    def test_half_cell(self):
        full = np.asarray(warp(self.sprite, 0)).copy()
        full[12:18, 12:24] = [0, 0, 0]
        full[18:24, 12:24] = [255, 255, 255]
        out, stats = recover(Image.fromarray(full), detail=True)
        self.assertEqual(stats['split_cells'], 1)
        self.assertEqual(out.shape[:2], (80, 100))
        self.assertEqual(out[2, 2, 0], 0)
        self.assertEqual(out[3, 2, 0], 255)

    def test_indexed_alpha(self):
        image = warp(self.sprite, 0).convert('RGBA')
        image.paste((80, 120, 45, 0), (12, 12, 24, 24))
        out, _ = recover(image)
        png = indexed(out, colors=8)
        self.assertLessEqual(len(png.getcolors()), 8)
        f = io.BytesIO()
        png.save(f, 'PNG')
        f.seek(0)
        with Image.open(f) as image:
            a = np.asarray(image.convert('RGBA'))[..., 3]
        np.testing.assert_array_equal(a, out[..., 3])
        self.assertEqual(a[1, 1], 0)
        self.assertEqual(a[1, 2], 255)

    def test_palette_reuse_and_determinism(self):
        out, _ = recover(warp(self.sprite, 0))
        a, b = indexed(out, 6), indexed(out, 6)
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertEqual(a.getpalette(), b.getpalette())
        c = indexed(out, reference=a)
        np.testing.assert_array_equal(a.convert('RGB'), c.convert('RGB'))

    def test_solid_image(self):
        white = Image.new('RGB', (100, 75), 'white')
        with self.assertRaisesRegex(ValueError, 'grid'):
            recover(white)
        out, _ = recover(white, grid=(10, 5))
        self.assertTrue(np.all(out == 255))


if __name__ == '__main__':
    unittest.main()
