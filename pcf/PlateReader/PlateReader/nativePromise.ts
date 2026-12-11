// The Power Apps iOS player can replace window.Promise with a non-standard implementation: awaiting our
// load chain then resolved immediately with `undefined`. Promises returned by Web APIs always use the
// realm's intrinsic (native) Promise, so take the constructor from one of those.
// webpack.config.js maps every free `Promise` identifier in the bundle (our code, TS/Babel helpers,
// onnxruntime-web) to this export via ProvidePlugin. Do NOT use the bare identifier in this file.

type Ctor = PromiseConstructor;

function pick(): { ctor: Ctor; source: string } {
    try {
        const p = (document as unknown as { fonts?: { ready?: object } }).fonts?.ready;
        if (p && typeof (p as { then?: unknown }).then === "function") return { ctor: p.constructor as Ctor, source: "document.fonts.ready" };
    } catch { /* ignore */ }
    try {
        const p = new Response("").text();
        return { ctor: p.constructor as unknown as Ctor, source: "Response.text()" };
    } catch { /* ignore */ }
    return { ctor: window.Promise, source: "window.Promise" };
}

const picked = pick();
export const NativePromise: Ctor = picked.ctor;
export const nativePromiseSource = picked.source;
/** true when window.Promise is the browser's own implementation */
export const windowPromiseIsNative = window.Promise === picked.ctor;
