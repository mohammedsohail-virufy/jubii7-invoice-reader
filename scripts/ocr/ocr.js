// Usage: node ocr.js <out_dir> <image> [image...]  -> writes <out_dir>/<image-name>.txt, prints confidence.
// PSM env var sets Tesseract's page segmentation mode (default 3 = automatic, 4 = single column, 6 = single block).
const Tesseract = require("tesseract.js");
const fs = require("fs");
const path = require("path");
(async () => {
  const [outDir, ...images] = process.argv.slice(2);
  const worker = await Tesseract.createWorker(["eng", "ara"], 1);
  if (process.env.PSM) await worker.setParameters({ tessedit_pageseg_mode: process.env.PSM, preserve_interword_spaces: "1" });
  for (const image of images) {
    const { data } = await worker.recognize(image);
    fs.writeFileSync(path.join(outDir, path.basename(image) + ".txt"), data.text, "utf8");
    console.log(JSON.stringify({ image: path.basename(image), confidence: data.confidence }));
  }
  await worker.terminate();
})();
