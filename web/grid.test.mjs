import { test } from "node:test";
import assert from "node:assert/strict";
import { recover, detect } from "../docs/js/grid.js";
function sample(w = 12, h = 9, k = 8) {
  const width = w * k,
    height = h * k,
    data = new Uint8ClampedArray(width * height * 4);
  const expected = new Uint8ClampedArray(w * h * 4);
  for (let j = 0; j < h; j++)
    for (let i = 0; i < w; i++) {
      const c = [i % 2 ? 230 : 30, j % 2 ? 212 : 42, i + j, 255];
      expected.set(c, (j * w + i) * 4);
      for (let y = j * k; y < (j + 1) * k; y++)
        for (let x = i * k; x < (i + 1) * k; x++)
          data.set(c, (y * width + x) * 4);
    }
  return { image: { width, height, data }, expected };
}
test("find non-square grid and recover unmodified colors", () => {
  const { image, expected } = sample();
  assert.deepEqual(detect(image), [12, 9]);
  for (let flags = 0; flags < 8; flags++) {
    const result = recover(image, {
      cols: 12,
      rows: 9,
      mesh: !!(flags & 1),
      pyramid: !!(flags & 2),
      confidence: !!(flags & 4),
    });
    assert.deepEqual(result.image.data, expected);
    assert.ok(result.scores.every((s) => s >= 0 && s <= 1));
  }
});
test("uniform mode and alpha", () => {
  const { image } = sample();
  for (let y = 0; y < 8; y++)
    image.data.fill(0, 4 * y * image.width, 4 * (y * image.width + 8));
  const result = recover(image, { cols: 12, rows: 9, uniform: true });
  assert.equal(result.image.data[3], 0);
  assert.equal(result.image.data[7], 255);
});
test("reject oversized grids", () =>
  assert.throws(() => recover(sample().image, { cols: 80, rows: 80 })));
