// Package tsc output as a single offline file, without third-party runtime code.
import { readFileSync as read, writeFileSync } from "node:fs";
const text = (name) => read("docs/" + name, "utf8");
const images = Object.fromEntries(
  ["portrait", "mosaic"].map((n) => [
    n,
    "data:image/png;base64," + read("docs/" + n + ".png").toString("base64"),
  ]),
);
const worker =
  text("js/grid.js").replace(/^export /gm,"") +
  "\n" +
  text("js/worker.js").replace(/^import [^;]+;/, "");
const app =
  "const images=" +
  JSON.stringify(images) +
  ";\n" +
  "const workerURL=URL.createObjectURL(new Blob([" +
  JSON.stringify(worker) +
  '],{type:"text/javascript"}));\n' +
  text("js/app.js")
    .replace('"./js/worker.js", { type: "module" }', "workerURL")
    .replace('"./" + kind + ".png"', "images[kind]");
const html = text("index.html")
  .replace(
    '<link rel="stylesheet" href="./style.css" />',
    () => "<style>" + text("style.css") + "</style>",
  )
  .replace(
    '<script type="module" src="./js/app.js"></script>',
    () => '<script type="module">' + app + "</script>",
  );
if (
  !html.includes("new Worker(workerURL") ||
  !html.includes("fetch(images[kind])")
)
  throw Error("Check tsc output before packaging");
writeFileSync("PixelGrid.html", html);
