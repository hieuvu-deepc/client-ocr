// Test pipeline: YOLOv9 plate detector -> CCT plate OCR (fast-plate-ocr), all ONNX.
// Same models / pre- and post-processing as the browser version (index.html).
const ort = require('onnxruntime-node');
const sharp = require('sharp');

const ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_';
const DET_SIZE = 384;

async function detect(sess, file) {
  const img = sharp(file).removeAlpha();
  const { width: W, height: H } = await img.metadata();
  const r = Math.min(DET_SIZE / W, DET_SIZE / H);
  const nw = Math.round(W * r), nh = Math.round(H * r);
  const padX = Math.floor((DET_SIZE - nw) / 2), padY = Math.floor((DET_SIZE - nh) / 2);
  const { data } = await sharp(file).removeAlpha().resize(nw, nh).extend({
    top: padY, bottom: DET_SIZE - nh - padY, left: padX, right: DET_SIZE - nw - padX,
    background: { r: 114, g: 114, b: 114 },
  }).raw().toBuffer({ resolveWithObject: true });
  const N = DET_SIZE * DET_SIZE, t = new Float32Array(3 * N);
  for (let i = 0; i < N; i++) for (let c = 0; c < 3; c++) t[c * N + i] = data[i * 3 + c] / 255;
  const out = (await sess.run({ images: new ort.Tensor('float32', t, [1, 3, DET_SIZE, DET_SIZE]) })).output0;
  const boxes = [];
  for (let i = 0; i < out.dims[0]; i++) {
    const [, x1, y1, x2, y2, , score] = out.data.slice(i * 7, i * 7 + 7);
    boxes.push({
      x1: (x1 - padX) / r, y1: (y1 - padY) / r, x2: (x2 - padX) / r, y2: (y2 - padY) / r, score,
    });
  }
  return { boxes, W, H };
}

async function ocr(sess, file, b, W, H, slots) {
  const left = Math.max(0, Math.round(b.x1)), top = Math.max(0, Math.round(b.y1));
  const width = Math.min(W, Math.round(b.x2)) - left, height = Math.min(H, Math.round(b.y2)) - top;
  const { data } = await sharp(file).removeAlpha().extract({ left, top, width, height })
    .resize(128, 64, { fit: 'fill' }).raw().toBuffer({ resolveWithObject: true });
  const res = await sess.run({ input: new ort.Tensor('uint8', Uint8Array.from(data), [1, 64, 128, 3]) });
  const plate = res[sess.outputNames[0]];
  let text = '', confs = [];
  for (let s = 0; s < slots; s++) {
    const p = plate.data.slice(s * 37, s * 37 + 37);
    let k = 0; for (let j = 1; j < 37; j++) if (p[j] > p[k]) k = j;
    if (ALPHABET[k] !== '_') { text += ALPHABET[k]; confs.push(p[k]); }
  }
  let region = '';
  if (res.region) {
    const regions = require('fs').readFileSync('models/cct_s_v2_global_plate_config.yaml', 'utf8')
      .match(/plate_regions:\s*\[([\s\S]*?)\]/)[1].match(/'([^']+)'/g).map(s => s.slice(1, -1));
    const rp = res.region.data; let k = 0; for (let j = 1; j < rp.length; j++) if (rp[j] > rp[k]) k = j;
    region = `${regions[k]} (${(rp[k] * 100).toFixed(1)}%)`;
  }
  return { text, minConf: Math.min(...confs), region };
}

// Format VN plate: 51F86688 -> 51F-866.88, 60A99999 -> 60A-999.99, 30E1234 -> 30E-1234,
// motorbike 59X112345 -> 59X1-123.45
function formatVN(t) {
  const m = t.match(/^(\d{2})([A-Z]{1,2})(\d{4,6})$/);
  if (!m) return t;
  let [, prov, series, num] = m;
  if (num.length === 6) { series += num[0]; num = num.slice(1); }
  return num.length === 5 ? `${prov}${series}-${num.slice(0, 3)}.${num.slice(3)}` : `${prov}${series}-${num}`;
}

(async () => {
  const det = await ort.InferenceSession.create('models/yolo-v9-t-384-license-plates-end2end.onnx');
  const models = [['cct_s_v2_global', 10], ['cct_xs_v2_global', 10], ['cct_s_v1_global', 9]];
  const ocrs = {};
  for (const [m] of models) ocrs[m] = await ort.InferenceSession.create(`models/${m}.onnx`);
  for (const f of ['1.png', '2.png']) {
    const t0 = performance.now();
    const { boxes, W, H } = await detect(det, f);
    const tDet = performance.now() - t0;
    console.log(`\n== ${f} (${W}x${H}) detect ${tDet.toFixed(0)}ms, ${boxes.length} box(es)`);
    for (const b of boxes.filter(b => b.score >= 0.4)) {
      console.log(`  box [${b.x1.toFixed(0)},${b.y1.toFixed(0)},${b.x2.toFixed(0)},${b.y2.toFixed(0)}] score=${b.score.toFixed(3)}`);
      for (const [m, slots] of models) {
        const t1 = performance.now();
        const r = await ocr(ocrs[m], f, b, W, H, slots);
        console.log(`    ${m.padEnd(17)} raw=${r.text.padEnd(10)} -> ${formatVN(r.text).padEnd(11)} minConf=${r.minConf.toFixed(3)} ${r.region} (${(performance.now() - t1).toFixed(0)}ms)`);
      }
    }
  }
})();
