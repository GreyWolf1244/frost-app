// Builds the browser version (web/index.html) from the shared UI in ui/index.html.
// The desktop app bundles PeerJS and the Inter font; the web copy loads them from CDNs.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";

let html = readFileSync(new URL("../ui/index.html", import.meta.url), "utf8");
const fonts = /<!--@fonts-->[\s\S]*?<!--\/@fonts-->/;
if (!fonts.test(html)) throw new Error("fonts marker missing");
html = html.replace(fonts,
  '<link rel="preconnect" href="https://fonts.googleapis.com" />\n' +
  '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />\n' +
  '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap" />');
const peer = '<script src="vendor/peerjs.min.js"></script>';
if (!html.includes(peer)) throw new Error("peerjs tag missing");
html = html.replace(peer, '<script src="https://unpkg.com/peerjs@1.5.4/dist/peerjs.min.js"></script>');
mkdirSync(new URL("../web/", import.meta.url), { recursive: true });
writeFileSync(new URL("../web/index.html", import.meta.url), html);
console.log("wrote web/index.html");
