import { prepare } from "../docs/js/grid.js";
import fs from "node:fs";
const rows = fs
  .readFileSync("benchmarks/ablation.csv", "utf8")
  .trim()
  .split(/\r?\n/)
  .slice(1);
function read(n) {
  const buf = Buffer.allocUnsafe(n);
  for (let offset = 0; offset < n;) {
    const len = fs.readSync(0, buf, offset, n - offset, null);
    if (!len) throw Error("unexpected EOF");
    offset += len;
  }
  return buf;
}
console.log("image,amplitude,variant,python_errors,ts_errors,difference");
for (let k = 0; k < rows.length; k += 8) {
  const t = read(80 * 80 * 3);
  const data = new Uint8ClampedArray(read(960 * 960 * 4));
  const run = prepare(
    { width: 960, height: 960, data },
    { cols: 80, rows: 80 },
  );
  for (const row of rows.slice(k, k + 8)) {
    const [name, amp, code, py] = row.split(",");
    const { image: out } = run({
      mesh: code.includes("M"),
      pyramid: code.includes("P"),
      confidence: code.includes("C"),
    });
    let errors = 0;
    for (let i = 0; i < 6400; i++)
      for (let c = 0; c < 3; c++) {
        if (t[i * 3 + c] !== out.data[i * 4 + c]) {
          errors++;
          break;
        }
      }
    console.log([name, amp, code, py, errors, errors - Number(py)].join(","));
  }
}
