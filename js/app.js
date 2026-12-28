const el = (id) => document.getElementById(id);
const control = (id) => el(id);
const title = (id, s) => {
    el(id).textContent = s;
};
const size = (r) => r.width + " × " + r.height;
const percent = (v) => v.toLocaleString("ru-RU", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
}) + "%";
let truth, source, output;
let scores, worker, timer, generation = 0;
const save = el("save");
const error = (e) => title("status", String(e).replace(/^Error: ?/, ""));
function surface(im) {
    const c = document.createElement("canvas");
    c.width = im.width;
    c.height = im.height;
    const ctx = c.getContext("2d");
    const frame = ctx.createImageData(im.width, im.height);
    frame.data.set(im.data);
    ctx.putImageData(frame, 0, 0);
    return c;
}
function paint(id, im) {
    const c = el(id), scale = control("zoom").checked ? 0.35 : 1;
    c.width = Math.max(1, Math.round(im.width * scale));
    c.height = Math.max(1, Math.round(im.height * scale));
    const ctx = c.getContext("2d");
    ctx.drawImage(surface(im), Math.round((c.width - im.width) / 2), Math.round((c.height - im.height) / 2));
}
function distort(t) {
    const a = +control("amp").value / 100;
    title("ampValue", a.toFixed(2).replace(".", ","));
    const width = t.width * 12, height = t.height * 12, data = new Uint8ClampedArray(width * height * 4);
    const from = new Uint32Array(t.data.buffer), to = new Uint32Array(data.buffer);
    for (let j = 0; j < height; j++) {
        const v = (j + 0.5) / height;
        for (let i = 0; i < width; i++) {
            const u = (i + 0.5) / width;
            const x = Math.floor(t.width * u +
                a * Math.sin(Math.PI * u) * Math.sin(4 * Math.PI * v + 5 * u));
            const y = Math.floor(t.height * v +
                a * Math.sin(Math.PI * v) * Math.cos(4 * Math.PI * u - 4 * v));
            to[j * width + i] = from[y * t.width + x];
        }
    }
    return { width, height, data };
}
function redraw() {
    if (!source)
        return;
    paint("input", source);
    if (!output)
        return;
    const compare = truth && truth.width === output.width && truth.height === output.height;
    for (const id of ["errorOption", "truthOption"])
        el(id).disabled = !compare;
    if (!compare && ["errors", "truth"].includes(control("view").value))
        control("view").value = "normal";
    const mode = control("view").value;
    const d = output.data.slice();
    let errors = 0;
    for (let j = 0; j < scores.length; j++) {
        const i = j * 4;
        const bad = !!(compare &&
            truth &&
            [0, 1, 2].some((k) => truth.data[i + k] !== d[i + k]));
        if (bad)
            errors++;
        if (mode === "errors" || mode === "risk") {
            const v = mode === "errors" ? Number(bad) : scores[j];
            d.set([231 - 40 * v, 235 - 192 * v, 227 - 202 * v, 255], i);
        }
    }
    title("resultTitle", { errors: "Ошибки RGB", risk: "Карта риска", truth: "Эталон" }[mode] || "Результат");
    title("hint", mode === "risk"
        ? "Краснее — выше риск до коррекции. PNG содержит сам спрайт."
        : mode === "errors"
            ? "Красным отмечены несовпадения RGB. PNG содержит сам спрайт."
            : "Сохраняется спрайт в размере сетки.");
    paint("output", mode === "truth" && truth ? truth : { ...output, data: d });
    title("outSize", size(output));
    title("resultInfo", compare
        ? percent(100 * (1 - errors / scores.length)) + " · ошибок " + errors
        : "PNG · " + size(output));
}
function stop() {
    clearTimeout(timer);
    worker?.terminate();
    save.disabled = true;
    output = undefined;
}
function render(estimate = false, delay = 0) {
    stop();
    const im = source;
    if (!im)
        return;
    title("status", "Обработка…");
    title("inSize", size(im));
    title("resultInfo", "Вычисление…");
    paint("input", im);
    const uniform = control("method").value === "uniform";
    el("experiments").disabled = uniform;
    const settings = {
        cols: +control("cols").value,
        rows: +control("rows").value,
        mesh: control("mesh").checked,
        pyramid: control("pyramid").checked,
        confidence: control("confidence").checked,
        uniform,
    };
    timer = window.setTimeout(() => {
        const began = performance.now();
        const current = new Worker("./js/worker.js", { type: "module" });
        worker = current;
        const fail = (e) => {
            if (current !== worker)
                return;
            error(e);
            title("resultInfo", "Проверьте параметры");
            title("outSize", "");
            el("output").width = 1;
            current.terminate();
        };
        current.onerror = (e) => fail(e.message || "Не удалось запустить обработку.");
        current.onmessage = ({ data }) => {
            if (current !== worker)
                return;
            if (data.error)
                return fail(data.error);
            current.terminate();
            const result = data.image;
            output = result;
            scores = data.scores;
            control("cols").value = String(result.width);
            control("rows").value = String(result.height);
            redraw();
            save.disabled = false;
            const note = estimate ? "Проверьте оценку размера. " : "";
            title("status", note + "Готово за " + Math.round(performance.now() - began) + " мс");
        };
        current.postMessage({ source: im, settings, estimate });
    }, delay);
}
async function load(kind, file) {
    const id = ++generation;
    stop();
    source = truth = undefined;
    title("status", "Чтение…");
    try {
        const blob = file || (await (await fetch("./" + kind + ".png")).blob());
        const bitmap = await createImageBitmap(blob);
        if (id !== generation) {
            bitmap.close();
            return;
        }
        const { width, height } = bitmap;
        if (width * height > 12e6 ||
            Math.max(width, height) > 5000 ||
            Math.min(width, height) < 4) {
            bitmap.close();
            throw Error("Допустимый размер от 4 пикселей по оси до 5000, максимум 12 Мп.");
        }
        const c = document.createElement("canvas");
        c.width = width;
        c.height = height;
        const ctx = c.getContext("2d");
        ctx.drawImage(bitmap, 0, 0);
        bitmap.close();
        const im = {
            width,
            height,
            data: ctx.getImageData(0, 0, width, height).data,
        };
        for (const name of ["portrait", "mosaic"])
            el(name).setAttribute("aria-pressed", String(name === kind));
        el("demo").hidden = !!file;
        el("uploadInfo").hidden = !file;
        control("view").value = "normal";
        if (file) {
            source = im;
            title("sourceInfo", "Локальный файл");
            title("uploadInfo", file.name +
                " · Проверьте размер сетки и при необходимости задайте его вручную.");
        }
        else {
            truth = im;
            source = distort(im);
            control("cols").value = control("rows").value = "80";
            title("sourceInfo", "Эталон 80 × 80 · шаг 12 px");
        }
        render(!!file);
    }
    catch (e) {
        if (id === generation)
            error(e);
    }
}
for (const id of ["portrait", "mosaic"])
    el(id).onclick = () => load(id);
el("open").onclick = () => control("file").click();
control("file").onchange = () => {
    const file = control("file").files?.[0];
    if (file)
        load("upload", file);
    control("file").value = "";
};
el("detect").onclick = () => render(true);
for (const id of ["cols", "rows", "method", "mesh", "pyramid", "confidence"])
    el(id).onchange = () => render();
el("amp").oninput = () => {
    if (truth) {
        source = distort(truth);
        render(false, 100);
    }
};
el("view").onchange = el("zoom").onchange = redraw;
el("reset").onclick = () => {
    for (const id of ["mesh", "pyramid", "confidence", "zoom"])
        control(id).checked = false;
    control("method").value = "adaptive";
    control("amp").value = "80";
    load("portrait");
};
save.onclick = () => {
    if (!output)
        return;
    const a = document.createElement("a");
    a.download = "pixelgrid-" + output.width + "x" + output.height + ".png";
    a.href = surface(output).toDataURL("image/png");
    a.click();
};
load("portrait");
export {};
