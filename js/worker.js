import { recover, detect } from "./grid.js";
self.onmessage = (e) => {
    try {
        const { source, settings, estimate } = e.data;
        if (estimate) {
            const [cols, rows] = detect(source);
            if (!cols || !rows)
                throw Error("Размер не определён. Введите число строк и столбцов вручную.");
            Object.assign(settings, { cols, rows });
        }
        const { image, scores } = recover(source, settings);
        self.postMessage({ image, scores });
    }
    catch (error) {
        self.postMessage({ error: String(error) });
    }
};
