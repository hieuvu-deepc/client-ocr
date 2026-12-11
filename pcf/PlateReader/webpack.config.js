// Merged into pcf-scripts' webpack config (featureconfig.json: pcfAllowCustomWebpack).
const path = require("path");
const webpack = require("webpack");

module.exports = {
  // We build in development mode (production refuses bundles > 5 MB, see PlateReader.pcfproj).
  // No "eval" devtool: plain code instead of every module wrapped in an eval() string.
  devtool: false,
  // onnxruntime-web references its .wasm / worker .mjs via `new URL(..., import.meta.url)`.
  // We hand ORT the wasm bytes directly (env.wasm.wasmBinary) and run single-threaded, so those
  // files are never fetched: stop webpack from emitting them as extra (14 MB) assets.
  module: { parser: { javascript: { url: false } } },
  performance: { hints: false },
  plugins: [
    // Power Apps iOS may replace window.Promise with a broken implementation. Make every free `Promise`
    // in the bundle (our code, TS/Babel async helpers, onnxruntime-web) use the native one.
    new webpack.ProvidePlugin({
      Promise: [path.resolve(__dirname, "PlateReader/nativePromise.ts"), "NativePromise"],
    }),
  ],
};
