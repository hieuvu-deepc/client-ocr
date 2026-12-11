// Plate detection (YOLOv9 end2end) + plate OCR (fast-plate-ocr CCT v2), fully client-side via onnxruntime-web (WASM).
import * as ort from "onnxruntime-web/wasm";
import { unzipSync, strFromU8 } from "fflate";

export const DET_SIZE = 384;
export const OCR_W = 128;
export const OCR_H = 64;
const ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_";
const DET_MIN_SCORE = 0.4;

export interface Box { x1: number; y1: number; x2: number; y2: number; score: number }
export interface PlateRead {
    text: string;      // formatted, e.g. 51F-866.88
    raw: string;       // model output, e.g. 51F86688
    confidence: number; // min per-character probability (0..1)
    region: string;
    regionConfidence: number;
    detScore: number;
    box: Box;
}
export interface RGBAImage { data: Uint8ClampedArray | Uint8Array; width: number; height: number }

export class PlateEngine {
    private det: ort.InferenceSession;
    private ocr: ort.InferenceSession;
    private regions: string[];
    private slots: number;

    private constructor(det: ort.InferenceSession, ocr: ort.InferenceSession, regions: string[], slots: number) {
        this.det = det; this.ocr = ocr; this.regions = regions; this.slots = slots;
    }

    /** zip = the packed archive produced by scripts/pack-assets.js */
    static async create(zip: Uint8Array): Promise<PlateEngine> {
        const files = unzipSync(zip);
        ort.env.wasm.numThreads = 1; // no SharedArrayBuffer / cross-origin isolation inside Power Apps
        ort.env.wasm.proxy = false;
        ort.env.wasm.wasmBinary = files["ort.wasm"];
        const opts: ort.InferenceSession.SessionOptions = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
        const det = await ort.InferenceSession.create(files["det.onnx"], opts);
        const ocr = await ort.InferenceSession.create(files["ocr.onnx"], opts);
        const yaml = strFromU8(files["ocr.yaml"]);
        const regions = (yaml.match(/plate_regions:\s*\[([\s\S]*?)\]/)?.[1].match(/'([^']+)'/g) ?? []).map((s) => s.slice(1, -1));
        const slots = Number(yaml.match(/max_plate_slots:\s*(\d+)/)?.[1] ?? 10);
        return new PlateEngine(det, ocr, regions, slots);
    }

    /** Detector input: letterboxed 384x384 RGBA (gray 114 padding) -> NCHW float32 /255 */
    async detect(letterboxed: RGBAImage, lb: Letterbox): Promise<Box[]> {
        const N = DET_SIZE * DET_SIZE, d = letterboxed.data, t = new Float32Array(3 * N);
        for (let i = 0; i < N; i++) {
            t[i] = d[i * 4] / 255; t[N + i] = d[i * 4 + 1] / 255; t[2 * N + i] = d[i * 4 + 2] / 255;
        }
        const res = await this.det.run({ [this.det.inputNames[0]]: new ort.Tensor("float32", t, [1, 3, DET_SIZE, DET_SIZE]) });
        const out = res[this.det.outputNames[0]];
        const o = out.data as Float32Array, boxes: Box[] = [];
        for (let i = 0; i < out.dims[0]; i++) {
            const k = i * 7, score = o[k + 6]; // [batch, x1, y1, x2, y2, class, score]
            if (score < DET_MIN_SCORE) continue;
            boxes.push({
                x1: clamp((o[k + 1] - lb.padX) / lb.scale, 0, lb.srcW), y1: clamp((o[k + 2] - lb.padY) / lb.scale, 0, lb.srcH),
                x2: clamp((o[k + 3] - lb.padX) / lb.scale, 0, lb.srcW), y2: clamp((o[k + 4] - lb.padY) / lb.scale, 0, lb.srcH), score,
            });
        }
        return boxes.filter((b) => b.x2 - b.x1 > 4 && b.y2 - b.y1 > 4).sort((a, b) => b.score - a.score);
    }

    /** OCR input: plate crop stretched to 128x64 RGBA -> NHWC uint8 RGB */
    async read(crop: RGBAImage, box: Box): Promise<PlateRead> {
        const d = crop.data, u = new Uint8Array(OCR_W * OCR_H * 3);
        for (let i = 0, j = 0; i < d.length; i += 4) { u[j++] = d[i]; u[j++] = d[i + 1]; u[j++] = d[i + 2]; }
        const res = await this.ocr.run({ [this.ocr.inputNames[0]]: new ort.Tensor("uint8", u, [1, OCR_H, OCR_W, 3]) });
        const p = res[this.ocr.outputNames[0]].data as Float32Array, A = ALPHABET.length;
        let raw = "", confidence = 1;
        for (let s = 0; s < this.slots; s++) {
            const k = argmax(p, s * A, A);
            if (ALPHABET[k] !== "_") { raw += ALPHABET[k]; confidence = Math.min(confidence, p[s * A + k]); }
        }
        if (!raw) confidence = 0;
        let region = "", regionConfidence = 0;
        const r = this.ocr.outputNames.includes("region") ? (res.region.data as Float32Array) : undefined;
        if (r && this.regions.length) {
            const k = argmax(r, 0, Math.min(r.length, this.regions.length));
            region = this.regions[k]; regionConfidence = r[k];
        }
        return { text: formatVN(raw), raw, confidence, region, regionConfidence, detScore: box.score, box };
    }
}

export interface Letterbox { scale: number; padX: number; padY: number; srcW: number; srcH: number }
export function letterboxParams(srcW: number, srcH: number): Letterbox {
    const scale = Math.min(DET_SIZE / srcW, DET_SIZE / srcH);
    const w = Math.round(srcW * scale), h = Math.round(srcH * scale);
    return { scale, padX: Math.floor((DET_SIZE - w) / 2), padY: Math.floor((DET_SIZE - h) / 2), srcW, srcH };
}

// ---------- multi-pass search (plates far from the camera) ----------
/** Runs the detector on the frame region (x, y, w, h) and returns boxes in frame coordinates. */
export type RegionDetector = (x: number, y: number, w: number, h: number) => Promise<Box[]>;

/** A plate at least this wide in detector pixels is found reliably: no need for the zoomed passes. */
const GOOD_DET_PX = 60;
/** Below this width (in detector pixels of a full-frame pass) the box is refined on a zoomed crop. */
const REFINE_BELOW_PX = 120;

/**
 * The detector sees the whole frame at 384x384, so a far plate is only a few pixels wide: it is missed or
 * its box is imprecise. Search the full frame, then (if nothing or only a small plate was found) the centre
 * half and the centre quarter of the frame (where the user aims), and re-detect small boxes on a zoomed crop
 * around them for a precise box. Returns boxes in frame coordinates, best score first.
 */
export async function findPlates(detect: RegionDetector, W: number, H: number): Promise<Box[]> {
    const rois = [[0, 0, W, H], [W / 4, H / 4, W / 2, H / 2], [W * 3 / 8, H * 3 / 8, W / 4, H / 4]]
        .map((r) => r.map(Math.round) as [number, number, number, number]);
    let found: Box[] = [];
    for (const [x, y, w, h] of rois) {
        const s = Math.min(DET_SIZE / w, DET_SIZE / h);
        // A box on an inner edge of the crop is a plate cut in half by the crop: ignore it.
        const boxes = (await detect(x, y, w, h)).filter((b) => !touchesCut(b, x, y, w, h, W, H));
        found = found.concat(boxes);
        if (boxes.some((b) => (b.x2 - b.x1) * s >= GOOD_DET_PX)) break;
    }
    found = dedupe(found);
    const full = Math.min(DET_SIZE / W, DET_SIZE / H);
    const out: Box[] = [];
    for (const b of found.slice(0, 3)) {
        if ((b.x2 - b.x1) * full >= REFINE_BELOW_PX) { out.push(b); continue; }
        const [x, y, w, h] = zoomAround(b, W, H);
        const refined = (await detect(x, y, w, h)).filter((r) => iou(r, b) > 0.3).sort((p, q) => iou(q, b) - iou(p, b))[0];
        out.push(refined ? { ...refined, score: Math.max(refined.score, b.score) } : b);
    }
    return out.sort((a, b) => b.score - a.score);
}

/** Crop 2.5x the box (at least 160 px, at least 2:1 wide), clamped to the frame. */
function zoomAround(b: Box, W: number, H: number): [number, number, number, number] {
    const cx = (b.x1 + b.x2) / 2, cy = (b.y1 + b.y2) / 2;
    const w = Math.min(W, Math.max(160, (b.x2 - b.x1) * 2.5));
    const h = Math.min(H, Math.max(160, (b.y2 - b.y1) * 2.5, w / 2));
    const x = clamp(cx - w / 2, 0, W - w), y = clamp(cy - h / 2, 0, H - h);
    return [Math.round(x), Math.round(y), Math.round(w), Math.round(h)];
}

function touchesCut(b: Box, x: number, y: number, w: number, h: number, W: number, H: number) {
    const m = 2;
    return (x > 0 && b.x1 <= x + m) || (y > 0 && b.y1 <= y + m) || (x + w < W && b.x2 >= x + w - m) || (y + h < H && b.y2 >= y + h - m);
}

function iou(a: Box, b: Box) {
    const iw = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1)), ih = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
    const inter = iw * ih, union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return union > 0 ? inter / union : 0;
}

/** Same plate found by several passes: keep the best-scoring box. */
function dedupe(boxes: Box[]) {
    const out: Box[] = [];
    for (const b of [...boxes].sort((p, q) => q.score - p.score)) if (!out.some((o) => iou(o, b) > 0.4)) out.push(b);
    return out;
}

/** 51F86688 -> 51F-866.88 ; 30E1234 -> 30E-1234 ; 59X112345 -> 59X1-123.45 ; otherwise unchanged */
export function formatVN(t: string): string {
    const m = t.match(/^(\d{2})([A-Z]{1,2})(\d{4,6})$/);
    if (!m) return t;
    let series = m[2], num = m[3];
    if (num.length === 6) { series += num[0]; num = num.slice(1); }
    return num.length === 5 ? `${m[1]}${series}-${num.slice(0, 3)}.${num.slice(3)}` : `${m[1]}${series}-${num}`;
}
export const isVNPlate = (raw: string) => /^\d{2}[A-Z]{1,2}\d{4,6}$/.test(raw);

function argmax(a: ArrayLike<number>, off: number, n: number) {
    let k = 0;
    for (let j = 1; j < n; j++) if (a[off + j] > a[off + k]) k = j;
    return k;
}
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

export function base64ToBytes(b64: string): Uint8Array {
    const i = b64.indexOf(","); // tolerate data: URIs
    const bin = atob(i >= 0 && b64.startsWith("data:") ? b64.slice(i + 1) : b64);
    const u = new Uint8Array(bin.length);
    for (let k = 0; k < bin.length; k++) u[k] = bin.charCodeAt(k);
    return u;
}
/** Returns the payload stored in the private "prBn" chunk of a PNG produced by scripts/pack-assets.js */
export function extractPngPayload(png: Uint8Array): Uint8Array {
    const sig = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
    if (png.length < 8 || sig.some((b, i) => png[i] !== b)) throw new Error("Resource không phải PNG hợp lệ");
    const view = new DataView(png.buffer, png.byteOffset, png.byteLength);
    for (let o = 8; o + 12 <= png.length;) {
        const len = view.getUint32(o);
        const type = String.fromCharCode(png[o + 4], png[o + 5], png[o + 6], png[o + 7]);
        if (type === "prBn") return png.subarray(o + 8, o + 8 + len);
        if (type === "IEND") break;
        o += 12 + len;
    }
    throw new Error("Không tìm thấy dữ liệu mô hình trong PNG");
}

export function concatBytes(parts: Uint8Array[]): Uint8Array {
    const out = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
    let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
}
