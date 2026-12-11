// Far / near plates: shrink (or enlarge) a photo so the plate is N px wide, paste it on a noise background
// in a FWxFH frame, then compare one full-frame detection (old) with findPlates (multi-pass, used by the app).
//   npm run test:far                                   (1920x1080, plates 300..50 px)
//   FW=1080 FH=1920 SIZES=1000,820,400,100 npm run test:far   (portrait phone frame)
//   CASES="photo.jpg:120:51F86688" npm run test:far               (other image: plate width in px + expected text)
import { createRequire } from 'node:module';
import { PlateEngine, letterboxParams, findPlates, DET_SIZE, OCR_W, OCR_H, type Box } from '../PlateReader/engine.ts';
const require = createRequire(import.meta.url);
const sharp = require('../../../node_modules/sharp');
const { MODEL_PACK_B64 } = await import('../PlateReader/embedded/modelPack.ts');
const engine = await PlateEngine.create(new Uint8Array(Buffer.from(MODEL_PACK_B64, 'base64')));

const FW = Number(process.env.FW ?? 1920), FH = Number(process.env.FH ?? 1080);
type Raw = { data: Buffer; w: number; h: number };
const rawOf = (img: any) => img.removeAlpha().raw().toBuffer({ resolveWithObject: true }).then((r: any) => ({ data: r.data, w: r.info.width, h: r.info.height }));

async function makeFrame(src: string, f: number): Promise<Raw> {
  const m = await sharp(src).metadata();
  const w = Math.round(m.width * f), h = Math.round(m.height * f);
  const cw = Math.min(w, FW), ch = Math.min(h, FH); // a near plate: the photo is larger than the frame -> keep its centre
  const small = await sharp(await sharp(src).resize(w, h).toBuffer()).extract({ left: Math.floor((w - cw) / 2), top: Math.floor((h - ch) / 2), width: cw, height: ch }).toBuffer();
  const bg = await sharp({ create: { width: FW, height: FH, channels: 3, background: { r: 0, g: 0, b: 0 }, noise: { type: 'gaussian', mean: 110, sigma: 35 } } }).blur(3).png().toBuffer();
  return rawOf(sharp(bg).composite([{ input: small, left: Math.round((FW - cw) / 2), top: Math.round((FH - ch) / 2) }]));
}

async function detectRegion(fr: Raw, x: number, y: number, w: number, h: number): Promise<Box[]> {
  const lb = letterboxParams(w, h);
  const nw = Math.round(w * lb.scale), nh = Math.round(h * lb.scale);
  const img = await sharp(fr.data, { raw: { width: fr.w, height: fr.h, channels: 3 } }).extract({ left: x, top: y, width: w, height: h })
    .resize(nw, nh).extend({ top: lb.padY, bottom: DET_SIZE - nh - lb.padY, left: lb.padX, right: DET_SIZE - nw - lb.padX, background: { r: 114, g: 114, b: 114 } }).ensureAlpha().raw().toBuffer();
  const boxes = await engine.detect({ data: img, width: DET_SIZE, height: DET_SIZE }, lb);
  return boxes.map((b) => ({ ...b, x1: b.x1 + x, x2: b.x2 + x, y1: b.y1 + y, y2: b.y2 + y }));
}

async function ocr(fr: Raw, b: Box) {
  const l = Math.max(0, Math.round(b.x1)), t = Math.max(0, Math.round(b.y1));
  const crop = await sharp(fr.data, { raw: { width: fr.w, height: fr.h, channels: 3 } }).extract({ left: l, top: t, width: Math.max(1, Math.round(b.x2) - l), height: Math.max(1, Math.round(b.y2) - t) })
    .resize(OCR_W, OCR_H, { fit: 'fill' }).ensureAlpha().raw().toBuffer();
  return engine.read({ data: crop, width: OCR_W, height: OCR_H }, b);
}

/** zoom ROI around a box: 2.5x its size (at least 160 px), clamped to the frame */
function roiAround(b: Box) {
  const cx = (b.x1 + b.x2) / 2, cy = (b.y1 + b.y2) / 2;
  const w = Math.min(FW, Math.max(160, (b.x2 - b.x1) * 2.5)), h = Math.min(FH, Math.max(160, (b.y2 - b.y1) * 2.5, w / 2));
  const x = Math.round(Math.min(Math.max(0, cx - w / 2), FW - w)), y = Math.round(Math.min(Math.max(0, cy - h / 2), FH - h));
  return [x, y, Math.round(w), Math.round(h)] as const;
}

// CASES="img.png:plateWidthPx:TRUTH;..." to test other images
const cases: [string, number, string][] = process.env.CASES
  ? process.env.CASES.split(';').map((c) => { const i = c.lastIndexOf(':'), j = c.lastIndexOf(':', i - 1); return [c.slice(0, j), Number(c.slice(j + 1, i)), c.slice(i + 1)] as [string, number, string]; })
  : [['../../1.jpg', 406, '51F94442'], ['test/fixtures/synth-51F86688.png', 328, '51F86688'], ['test/fixtures/synth-30E12345.png', 333, '30E12345']];
const fmt = (r: any, b?: Box) => r ? `${r.raw === r.truth ? 'OK ' : 'ERR'} ${r.raw.padEnd(9)} ${r.confidence.toFixed(2)}` : 'NO BOX            ';
for (const [src, plateW, truth] of cases) {
  console.log(`\n${src} (${truth})  plateW | old (1 pass) | new findPlates`);
  for (const pw of (process.env.SIZES ?? '300,200,150,120,100,80,65,50').split(',').map(Number)) {
    const fr = await makeFrame(src, pw / plateW);
    const old = (await detectRegion(fr, 0, 0, FW, FH))[0];
    const oRes = old ? { ...(await ocr(fr, old)), truth } : undefined;
    const t0 = performance.now();
    let passes = 0;
    const c = (await findPlates((x, y, w, h) => { passes++; return detectRegion(fr, x, y, w, h); }, FW, FH))[0];
    const cRes = c ? { ...(await ocr(fr, c)), truth } : undefined;
    const ms = Math.round(performance.now() - t0);
    console.log(`  ${String(pw).padStart(4)}px  old: ${fmt(oRes)} | new: ${fmt(cRes)}  (${passes} pass) ${ms} ms`);
  }
}
