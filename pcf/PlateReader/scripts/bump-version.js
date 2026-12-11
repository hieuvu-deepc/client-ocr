// Increments the patch version of the control (ControlManifest.Input.xml) and the VERSION constant
// shown on screen (PlateReader/index.ts), keeping both in sync. Canvas apps only pick up a new build
// of a code component when its version goes up. Used by `npm run upload`.
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const MANIFEST = path.join(ROOT, 'PlateReader', 'ControlManifest.Input.xml');
const INDEX = path.join(ROOT, 'PlateReader', 'index.ts');

const manifest = fs.readFileSync(MANIFEST, 'utf8');
const m = manifest.match(/(<control\b[^>]*\bversion=")(\d+)\.(\d+)\.(\d+)(")/);
if (!m) throw new Error('version="x.y.z" not found on <control> in ControlManifest.Input.xml');
const from = `${m[2]}.${m[3]}.${m[4]}`;
const to = `${m[2]}.${m[3]}.${Number(m[4]) + 1}`;

const index = fs.readFileSync(INDEX, 'utf8');
const versionLine = /const VERSION = "[^"]*";/;
if (!versionLine.test(index)) throw new Error('const VERSION = "..." not found in index.ts');

fs.writeFileSync(MANIFEST, manifest.replace(m[0], `${m[1]}${to}${m[5]}`));
fs.writeFileSync(INDEX, index.replace(versionLine, `const VERSION = "${to}";`));
console.log(`version ${from} -> ${to}`);
