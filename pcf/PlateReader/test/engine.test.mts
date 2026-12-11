// Node test of the real engine.ts: embedded base64 pack -> unzip -> ORT wasm (wasmBinary) -> detect + OCR.
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { PlateEngine, letterboxParams, findPlates, DET_SIZE, OCR_W, OCR_H } from '../PlateReader/engine.ts';
const require = createRequire(import.meta.url);
const sharp = require('../../../node_modules/sharp');
const { MODEL_PACK_B64 } = await import('../PlateReader/embedded/modelPack.ts');

const zip = new Uint8Array(Buffer.from(MODEL_PACK_B64, 'base64'));
let t = performance.now();
const engine = await PlateEngine.create(zip);
console.log(`engine ready in ${(performance.now() - t).toFixed(0)} ms`);

const imgs = process.argv.slice(2);
if (!imgs.length) console.log('usage: node --experimental-strip-types test/engine.test.mts <image> [...]');
for (const f of imgs) {
  const file = path.resolve(f);
  const { width: W, height: H } = await sharp(file).metadata();
  const raw = await sharp(file).removeAlpha().raw().toBuffer();
  // same search as the app: full frame, then zoomed centre crops / zoomed refinement for small plates
  const detectRegion = async (x: number, y: number, w: number, h: number) => {
    const lb = letterboxParams(w, h);
    const nw = Math.round(w * lb.scale), nh = Math.round(h * lb.scale);
    const img = await sharp(raw, { raw: { width: W, height: H, channels: 3 } }).extract({ left: x, top: y, width: w, height: h }).resize(nw, nh)
      .extend({ top: lb.padY, bottom: DET_SIZE - nh - lb.padY, left: lb.padX, right: DET_SIZE - nw - lb.padX, background: { r: 114, g: 114, b: 114 } }).ensureAlpha().raw().toBuffer();
    return (await engine.detect({ data: img, width: DET_SIZE, height: DET_SIZE }, lb)).map((b) => ({ ...b, x1: b.x1 + x, x2: b.x2 + x, y1: b.y1 + y, y2: b.y2 + y }));
  };
  t = performance.now();
  const boxes = await findPlates(detectRegion, W, H);
  if (!boxes.length) { console.log(`${f}: no plate found`); continue; }
  const b = boxes[0];
  const crop = await sharp(file).removeAlpha().extract({ left: Math.round(b.x1), top: Math.round(b.y1), width: Math.round(b.x2 - b.x1), height: Math.round(b.y2 - b.y1) }).resize(OCR_W, OCR_H, { fit: 'fill' }).ensureAlpha().raw().toBuffer();
  const r = await engine.read({ data: crop, width: OCR_W, height: OCR_H }, b);
  console.log(`${f}: ${r.text} (raw ${r.raw}, conf ${r.confidence.toFixed(3)}, ${r.region} ${(r.regionConfidence * 100).toFixed(1)}%, det ${b.score.toFixed(2)}) in ${(performance.now() - t).toFixed(0)} ms`);
}
