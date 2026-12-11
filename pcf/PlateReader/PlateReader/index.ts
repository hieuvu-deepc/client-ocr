import { IInputs, IOutputs } from "./generated/ManifestTypes";
import { PlateEngine, PlateRead, letterboxParams, findPlates, isVNPlate, DET_SIZE, OCR_W, OCR_H, base64ToBytes } from "./engine";
import { MODEL_PACK_B64, MODEL_PACK_BYTES } from "./embedded/modelPack";
import { nativePromiseSource, windowPromiseIsNative } from "./nativePromise";

// One engine per page, shared by every instance of the control (models are loaded once).
let enginePromise: Promise<PlateEngine> | undefined;
let sharedEngine: PlateEngine | undefined; // set once loaded; any instance can use it
let instanceCount = 0;
const nextFrame = () => new Promise((resolve) => setTimeout(resolve, 30)); // let the UI paint before blocking work

/**
 * The models are embedded in bundle.js (base64 zip, see scripts/pack-assets.js): nothing is downloaded,
 * so there is no resource loading that can fail. onProgress(text, fraction 0..1)
 */
function loadEngine(onProgress: (text: string, fraction: number) => void) {
    if (!enginePromise) {
        const t0 = performance.now();
        enginePromise = (async () => {
            onProgress("Đang giải nén mô hình…", 0.1);
            await nextFrame();
            const zip = base64ToBytes(MODEL_PACK_B64);
            if (zip.length !== MODEL_PACK_BYTES) throw new Error(`Gói mô hình sai kích thước (${zip.length} != ${MODEL_PACK_BYTES})`);
            log(`model pack decoded (${zip.length} bytes) in ${Math.round(performance.now() - t0)} ms`);
            onProgress("Đang khởi tạo mô hình…", 0.5);
            await nextFrame();
            const engine = await PlateEngine.create(zip);
            log(`engine ready in ${Math.round(performance.now() - t0)} ms`);
            sharedEngine = engine;
            return engine;
        })();
        enginePromise.catch(() => (enginePromise = undefined)); // allow retry
    }
    return enginePromise;
}

const VERSION = "0.0.14"; // keep in sync with ControlManifest.Input.xml (shown on screen to spot stale builds)

// In-memory log, viewable on the device by tapping the version label (no devtools inside the Power Apps mobile app).
const logLines: string[] = [];
const logListeners = new Set<() => void>();
const T0 = performance.now();
function pushLog(level: string, a: unknown[]) {
    const fmt = (x: unknown) => x instanceof Error ? `${x.name}: ${x.message}` : typeof x === "object" ? JSON.stringify(x) : String(x);
    logLines.push(`${((performance.now() - T0) / 1000).toFixed(2)}s ${level} ${a.map(fmt).join(" ")}`);
    if (logLines.length > 200) logLines.shift();
    logListeners.forEach((f) => f());
}
const log = (...a: unknown[]) => { console.info("[PlateReader]", ...a); pushLog("I", a); };
const logError = (...a: unknown[]) => { console.error("[PlateReader]", ...a); pushLog("E", a); };
/** Tap handler that still works if the host app swallows synthetic clicks (fires on pointerup), without double-firing. */
function onTap(el: HTMLElement, fn: () => void) {
    let last = 0;
    const fire = () => { const now = performance.now(); if (now - last < 600) return; last = now; fn(); };
    el.addEventListener("pointerup", (e) => { if (e.pointerType !== "mouse" || e.button === 0) fire(); });
    el.addEventListener("click", fire);
}
window.addEventListener("error", (e) => pushLog("E", ["window.error", e.message, `${e.filename}:${e.lineno}`]));
window.addEventListener("unhandledrejection", (e) => pushLog("E", ["unhandledrejection", e.reason]));
const MAX_FRAME_SIDE = 1920;
const PHOTO_MAX_SIDE = 1280;
const READY_TEXT = "Đưa biển số vào khung rồi bấm chụp";

export class PlateReader implements ComponentFramework.StandardControl<IInputs, IOutputs> {
    private notify: () => void;
    private root: HTMLDivElement;
    private video: HTMLVideoElement;
    private still: HTMLImageElement;
    private statusEl: HTMLDivElement;
    private resultEl: HTMLDivElement;
    private fileInput: HTMLInputElement;
    private shutter: HTMLButtonElement;
    private pickBtn: HTMLButtonElement;
    private fallbackMsg: HTMLDivElement;
    private loaderText: HTMLDivElement;
    private progressFill: HTMLDivElement;
    private unsubscribeLog?: () => void;

    private engine?: PlateEngine;
    private stream?: MediaStream;
    private facing: "environment" | "user" = "environment";
    private cameraOn = true;
    private busy = false;
    private frozen = false;
    private destroyed = false;
    private id = ++instanceCount;
    private lastW = NaN;
    private lastH = NaN;

    private frame = document.createElement("canvas");
    private lbCanvas = document.createElement("canvas");
    private cropCanvas = document.createElement("canvas");

    private out: IOutputs = { ScanId: 0, Status: "loading" };

    public init(context: ComponentFramework.Context<IInputs>, notifyOutputChanged: () => void, _state: ComponentFramework.Dictionary, container: HTMLDivElement): void {
        this.notify = notifyOutputChanged;
        context.mode.trackContainerResize(true);
        this.lbCanvas.width = DET_SIZE; this.lbCanvas.height = DET_SIZE;
        this.cropCanvas.width = OCR_W; this.cropCanvas.height = OCR_H;
        this.buildDom(container);
        this.cameraOn = context.parameters.CameraOn?.raw ?? true;

        void this.initEngine();
        if (this.cameraOn) void this.startCamera();
    }

    public updateView(context: ComponentFramework.Context<IInputs>): void {
        const w = context.mode.allocatedWidth, h = context.mode.allocatedHeight;
        this.root.style.width = w > 0 ? `${w}px` : "100%";
        this.root.style.height = h > 0 ? `${h}px` : "100%";
        if (w !== this.lastW || h !== this.lastH) {
            this.lastW = w; this.lastH = h;
            const c = this.root.parentElement;
            log(`size allocated=${w}x${h} container=${c?.clientWidth}x${c?.clientHeight} root=${this.root.clientWidth}x${this.root.clientHeight}`);
        }
        const on = context.parameters.CameraOn?.raw ?? true;
        if (on !== this.cameraOn) {
            this.cameraOn = on;
            if (on) void this.startCamera(); else this.stopCamera();
        }
    }

    public getOutputs(): IOutputs { return this.out; }

    public destroy(): void {
        this.destroyed = true;
        this.stopCamera();
        this.unsubscribeLog?.();
        this.root?.remove();
    }

    /** Loads the models at start-up; the shutter stays locked until the engine is ready. */
    private async initEngine() {
        this.setLoading("Đang tải mô hình…", 0.02);
        this.root.classList.remove("pr-loaderr");
        this.setStatus("", "loading");
        log(`#${this.id} initEngine (promise ${enginePromise ? "exists" : "new"}, shared ${sharedEngine ? "yes" : "no"})`);
        try {
            const engine = await loadEngine((text, f) => this.setLoading(text, f));
            log(`#${this.id} loadEngine resolved: ${engine ? engine.constructor?.name ?? typeof engine : String(engine)}`);
            if (!engine) throw new Error("loadEngine trả về rỗng");
            this.engine = engine;
            if (this.destroyed) { log(`#${this.id} destroyed before ready`); return; }
            this.setLoading("Sẵn sàng", 1);
            this.root.classList.remove("pr-loading");
            this.pickBtn.disabled = false;
            this.setStatus(READY_TEXT, "ready");
            log(`#${this.id} ready`);
        } catch (err) {
            const m = (err as Error)?.message ?? String(err);
            logError("load failed", err);
            this.loaderText.textContent = `Lỗi tải mô hình: ${m}`;
            this.root.classList.add("pr-loaderr");
            this.setStatus("", `error: ${m}`);
        }
    }

    private setLoading(text: string, fraction: number) {
        this.root.classList.add("pr-loading");
        this.pickBtn.disabled = true;
        this.loaderText.textContent = text;
        this.progressFill.style.width = `${Math.round(Math.max(0, Math.min(1, fraction)) * 100)}%`;
    }

    // ---------- DOM ----------
    private buildDom(container: HTMLDivElement) {
        const el = <K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, host: HTMLElement = this.root) => {
            const e = document.createElement(tag); if (cls) e.className = cls; host.appendChild(e); return e;
        };
        this.root = document.createElement("div");
        this.root.className = "pr-root";
        container.appendChild(this.root);
        // Diagnostics: does the touch reach the control at all, and which element gets it?
        for (const type of ["pointerdown", "touchstart"]) {
            this.root.addEventListener(type, (e) => {
                const t = e.target as HTMLElement;
                log(`${type} -> ${t.className || t.tagName}`);
            }, { capture: true, passive: true });
        }

        this.video = el("video");
        this.video.setAttribute("playsinline", ""); this.video.setAttribute("webkit-playsinline", "");
        this.video.muted = true; this.video.autoplay = true;
        this.still = el("img", "pr-still");
        el("div", "pr-guide");
        this.statusEl = el("div", "pr-status");

        const bar = el("div", "pr-bar");
        const flip = el("button", "pr-side", bar); flip.textContent = "⟲ Đổi cam"; flip.type = "button";
        onTap(flip, () => { this.facing = this.facing === "environment" ? "user" : "environment"; void this.startCamera(); });
        this.shutter = el("button", "pr-shutter", bar); this.shutter.type = "button"; this.shutter.title = "Chụp";
        // Not using `disabled`: a disabled button swallows taps silently. Locked look comes from .pr-loading.
        onTap(this.shutter, () => void this.capture());
        el("div", "pr-side pr-spacer", bar); // keeps the shutter centred

        this.resultEl = el("div", "pr-result");

        const fb = el("div", "pr-fallback");
        this.fallbackMsg = el("div", "pr-fallback-msg", fb);
        this.fallbackMsg.textContent = "Không mở được camera trong app.";
        this.pickBtn = el("button", "pr-pick", fb); this.pickBtn.type = "button"; this.pickBtn.textContent = "Chụp / chọn ảnh";
        this.pickBtn.disabled = true;
        this.fileInput = el("input", undefined, fb);
        this.fileInput.type = "file"; this.fileInput.accept = "image/*"; this.fileInput.setAttribute("capture", "environment");
        this.fileInput.style.display = "none";
        onTap(this.pickBtn, () => this.fileInput.click());
        this.fileInput.onchange = () => void this.readFile();

        // Loading card (visible until the engine is ready)
        const loader = el("div", "pr-loader");
        el("div", "pr-spinner", loader);
        this.loaderText = el("div", "pr-loader-text", loader);
        this.progressFill = el("div", "pr-progress-fill", el("div", "pr-progress", loader));
        const retry = el("button", "pr-retry", loader); retry.type = "button"; retry.textContent = "Thử lại";
        onTap(retry, () => void this.initEngine());

        // Tap the version label to open the on-device log (Power Apps mobile has no devtools).
        const ver = el("button", "pr-ver"); ver.type = "button"; ver.textContent = `v${VERSION} · log`;
        const panel = el("div", "pr-log");
        const head = el("div", "pr-log-head", panel);
        el("span", undefined, head).textContent = `PlateReader v${VERSION}`;
        const copy = el("button", "pr-log-btn", head); copy.type = "button"; copy.textContent = "Copy";
        const close = el("button", "pr-log-btn", head); close.type = "button"; close.textContent = "Đóng";
        const pre = el("pre", "pr-log-body", panel);
        const render = () => {
            if (!this.root.classList.contains("pr-showlog")) return;
            pre.textContent = logLines.join("\n");
            pre.scrollTop = pre.scrollHeight;
        };
        // Always-on ticker with the last log lines (no tap needed) + DebugLog output (bind it to a Label in the app).
        const ticker = el("div", "pr-ticker");
        let notifyTimer: number | undefined;
        const onLog = () => {
            render();
            ticker.textContent = logLines.slice(-5).join("\n");
            if (notifyTimer === undefined) {
                notifyTimer = window.setTimeout(() => {
                    notifyTimer = undefined;
                    if (this.destroyed) return;
                    this.out = { ...this.out, DebugLog: logLines.slice(-40).join("\n") };
                    this.notify?.();
                }, 800);
            }
        };
        this.unsubscribeLog = () => logListeners.delete(onLog);
        logListeners.add(onLog);
        onTap(ver, () => { this.root.classList.add("pr-showlog"); render(); });
        onTap(close, () => this.root.classList.remove("pr-showlog"));
        copy.onclick = async () => {
            try {
                await navigator.clipboard.writeText(`${navigator.userAgent}\n${logLines.join("\n")}`);
                copy.textContent = "Đã copy";
            } catch {
                copy.textContent = "Không copy được";
            }
        };
        log(`#${this.id} init v${VERSION}`, navigator.userAgent);
        log(`window.Promise native: ${windowPromiseIsNative} (bundle uses ${nativePromiseSource})`);
        log(`page: ${location.origin}${location.pathname}`);
        onLog();
    }

    private setStatus(text: string, status?: string) {
        this.statusEl.textContent = text;
        if (text) log(`status: ${text}`);
        if (status && status !== this.out.Status) { this.out = { ...this.out, Status: status }; this.notify(); }
    }

    // ---------- camera ----------
    /** Hides the live view and shows the message + "take/pick a photo" button. */
    private showFallback(message: string) {
        this.root.classList.add("pr-nocam");
        this.fallbackMsg.textContent = message;
    }

    private async startCamera() {
        this.stopCamera();
        try {
            if (!navigator.mediaDevices?.getUserMedia) throw new Error("getUserMedia không được hỗ trợ");
            this.stream = await navigator.mediaDevices.getUserMedia({
                audio: false,
                video: { facingMode: { ideal: this.facing }, width: { ideal: 1920 }, height: { ideal: 1080 } },
            });
            if (this.destroyed || !this.cameraOn) { this.stopCamera(); return; }
            this.video.srcObject = this.stream;
            await this.video.play().catch(() => undefined);
            this.root.classList.remove("pr-nocam");
        } catch (e) {
            logError("camera failed", e);
            this.showFallback(`Không mở được camera trong app (${(e as Error)?.name || e}). Bạn vẫn có thể chụp/chọn ảnh.`);
        }
    }

    private stopCamera() {
        this.stream?.getTracks().forEach((t) => t.stop());
        this.stream = undefined;
        if (this.video) this.video.srcObject = null;
    }

    // ---------- capture ----------
    private async capture() {
        const v = this.video;
        this.engine ??= sharedEngine;
        log(`#${this.id} shutter`, { engine: !!this.engine, loading: this.root.classList.contains("pr-loading"), promise: !!enginePromise, busy: this.busy, frozen: this.frozen, stream: !!this.stream, readyState: v.readyState, w: v.videoWidth });
        if (this.busy || this.frozen) return;
        if (!this.engine) {
            // Not loaded and no load in progress for this instance -> (re)start it instead of doing nothing.
            if (!this.root.classList.contains("pr-loading")) void this.initEngine(); else this.nudgeLoader();
            return;
        }
        if (!this.stream || v.readyState < 2 || !v.videoWidth) { this.setStatus("Camera chưa sẵn sàng, thử lại sau giây lát"); return; }
        this.drawToFrame(v, v.videoWidth, v.videoHeight);
        this.flash();
        await this.recognize();
    }

    private async readFile() {
        const f = this.fileInput.files?.[0];
        this.fileInput.value = "";
        this.engine ??= sharedEngine;
        if (!f || this.busy || !this.engine) return;
        const url = URL.createObjectURL(f);
        try { await this.recognizeUrl(url); } finally { URL.revokeObjectURL(url); }
    }

    private async recognizeUrl(url: string) {
        try {
            const img = new Image();
            img.src = url;
            await img.decode();
            this.drawToFrame(img, img.naturalWidth, img.naturalHeight);
        } catch (e) {
            this.setStatus(`Không đọc được ảnh: ${(e as Error)?.message ?? e}`);
            return;
        }
        await this.recognize();
    }

    /** Detect + OCR on this.frame, then show the result (or a "no plate" message). */
    private async recognize() {
        this.busy = true;
        this.root.classList.add("pr-busy");
        this.setStatus("Đang đọc biển số…");
        try {
            const reads = await this.process();
            if (reads.length) this.showResult(reads[0]);
            else this.setStatus("Không tìm thấy biển số, thử lại gần hơn / đủ sáng hơn");
        } catch (e) {
            logError("recognize failed", e);
            this.setStatus(`Lỗi khi đọc: ${(e as Error)?.message ?? e}`);
        } finally {
            this.busy = false;
            this.root.classList.remove("pr-busy");
        }
    }

    private drawToFrame(src: CanvasImageSource, w: number, h: number) {
        const s = Math.min(1, MAX_FRAME_SIDE / Math.max(w, h));
        this.frame.width = Math.round(w * s); this.frame.height = Math.round(h * s);
        this.frame.getContext("2d")!.drawImage(src, 0, 0, this.frame.width, this.frame.height);
    }

    /** Runs detection + OCR on this.frame. Returns reads sorted by detection score. */
    private async process(): Promise<PlateRead[]> {
        const engine = this.engine!, W = this.frame.width, H = this.frame.height;
        const g = this.lbCanvas.getContext("2d", { willReadFrequently: true })!;
        let passes = 0;
        /** Detector on a region of the frame (letterboxed to 384x384), boxes back in frame coordinates. */
        const detectRegion = async (x: number, y: number, w: number, h: number) => {
            passes++;
            const lb = letterboxParams(w, h);
            g.fillStyle = "rgb(114,114,114)"; g.fillRect(0, 0, DET_SIZE, DET_SIZE);
            g.drawImage(this.frame, x, y, w, h, lb.padX, lb.padY, Math.round(w * lb.scale), Math.round(h * lb.scale));
            const found = await engine.detect(g.getImageData(0, 0, DET_SIZE, DET_SIZE), lb);
            return found.map((b) => ({ ...b, x1: b.x1 + x, x2: b.x2 + x, y1: b.y1 + y, y2: b.y2 + y }));
        };
        const t0 = performance.now();
        const boxes = await findPlates(detectRegion, W, H);
        log(`frame ${W}x${H}, ${boxes.length} box(es) in ${passes} pass(es), ${Math.round(performance.now() - t0)} ms`, boxes.map((b) => `${b.score.toFixed(2)} ${Math.round(b.x2 - b.x1)}px`));
        const reads: PlateRead[] = [];
        const cg = this.cropCanvas.getContext("2d", { willReadFrequently: true })!;
        for (const b of boxes.slice(0, 3)) {
            cg.drawImage(this.frame, b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1, 0, 0, OCR_W, OCR_H);
            const r = await engine.read(cg.getImageData(0, 0, OCR_W, OCR_H), b);
            log(`ocr "${r.raw}" conf ${r.confidence.toFixed(2)} ${r.region}`);
            reads.push(r);
        }
        return reads;
    }

    /** Tap while loading: shake the loading card so the user sees why nothing is captured. */
    private nudgeLoader() {
        this.root.classList.remove("pr-nudge");
        void this.root.offsetWidth;
        this.root.classList.add("pr-nudge");
    }

    private flash() {
        this.root.classList.remove("pr-flash");
        void this.root.offsetWidth; // restart the CSS animation
        this.root.classList.add("pr-flash");
    }

    // ---------- result ----------
    private showResult(r: PlateRead) {
        this.frozen = true;
        const plateImage = this.cropToDataUrl(r);
        const photo = this.photoDataUrl();
        this.still.src = photo;
        this.root.classList.add("pr-frozen");

        this.resultEl.replaceChildren();
        const t = document.createElement("div"); t.className = "pr-plate"; t.textContent = r.text || "(trống)";
        const img = document.createElement("img"); img.className = "pr-crop"; img.src = plateImage;
        const meta = document.createElement("div"); meta.className = "pr-meta";
        meta.textContent = `Độ tin cậy ${(r.confidence * 100).toFixed(1)}% · ${r.region || "?"}${isVNPlate(r.raw) ? "" : " · không đúng định dạng biển VN"}`;
        const again = document.createElement("button"); again.className = "pr-again"; again.type = "button"; again.textContent = "Chụp lại";
        onTap(again, () => this.resume());
        this.resultEl.append(t, img, meta, again);

        this.out = {
            PlateText: r.text, PlateRaw: r.raw, Confidence: Math.round(r.confidence * 1000) / 1000, Region: r.region,
            PlateImage: plateImage, PhotoImage: photo, ScanId: (this.out.ScanId ?? 0) + 1, Status: "done",
        };
        this.statusEl.textContent = "";
        this.notify();
    }

    private resume() {
        this.frozen = false;
        this.root.classList.remove("pr-frozen");
        this.setStatus(READY_TEXT, "ready");
    }

    private cropToDataUrl(r: PlateRead): string {
        const c = document.createElement("canvas"), b = r.box;
        c.width = Math.max(1, Math.round(b.x2 - b.x1)); c.height = Math.max(1, Math.round(b.y2 - b.y1));
        c.getContext("2d")!.drawImage(this.frame, b.x1, b.y1, c.width, c.height, 0, 0, c.width, c.height);
        return c.toDataURL("image/png");
    }

    private photoDataUrl(): string {
        const s = Math.min(1, PHOTO_MAX_SIDE / Math.max(this.frame.width, this.frame.height));
        const c = document.createElement("canvas");
        c.width = Math.round(this.frame.width * s); c.height = Math.round(this.frame.height * s);
        c.getContext("2d")!.drawImage(this.frame, 0, 0, c.width, c.height);
        return c.toDataURL("image/jpeg", 0.85);
    }
}
