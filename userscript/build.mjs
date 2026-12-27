import { build } from 'esbuild';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
const header = `// ==UserScript==
// @name         Amberwing 2.0 — PetCreator GLB Preview
// @namespace    petcreator.local
// @version      2.0.0-beta.1
// @description  Local GLB viewer with real skeletal animation clips and optional YouTube clock synchronization.
// @match        https://*/*
// @match        http://localhost/*
// @match        http://127.0.0.1/*
// @run-at       document-idle
// @inject-into  content
// @noframes
// @grant        GM_getValue
// @grant        GM_setValue
// @grant        GM_addValueChangeListener
// @grant        GM_registerMenuCommand
// ==/UserScript==`;
await mkdir('dist',{recursive:true});
await build({entryPoints:['userscript/main.mjs'],bundle:true,format:'iife',platform:'browser',target:'chrome120',minify:true,legalComments:'inline',outfile:'dist/Amberwing-2.0.user.js',banner:{js:header}});
const file=await readFile('dist/Amberwing-2.0.user.js','utf8');
if(!file.startsWith('// ==UserScript==')||!file.includes('==/UserScript=='))throw new Error('Missing userscript metadata');
await writeFile('dist/BUILD-NOTES.txt','Local GLB viewer beta. Disable older Amberwing scripts before use. No bundled model, SVG fallback, or legacy agent integration. Rigged GLB with Idle/Dance clips required for skeletal playback.\n');
