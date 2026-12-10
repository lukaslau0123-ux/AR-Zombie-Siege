/**
 * serve.js — 零依賴的本地靜態伺服器（讓鏡頭與 ES module 可運作）
 *
 * 為什麼需要它：
 *   1. ES module（`type="module"`）在 file:// 下會被 CORS 封鎖。
 *   2. getUserMedia 只允許「安全來源」：https 或 http://localhost。
 * 因此本專案必須以 HTTP 開啟，不能雙擊 index.html。
 *
 * 用法：node serve.js [port]
 */
const http = require('http');
const fs = require('fs');
const path = require('path');
const url = require('url');

const ROOT = __dirname;
const PORT = Number(process.argv[2] || process.env.PORT || 8080);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.task': 'application/octet-stream',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  '.csv': 'text/csv; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
};

const server = http.createServer((req, res) => {
  let pathname = decodeURIComponent(url.parse(req.url).pathname);
  if (pathname === '/') pathname = '/index.html';

  // 防目錄穿越
  const full = path.join(ROOT, path.normalize(pathname).replace(/^(\.\.[/\\])+/, ''));
  if (!full.startsWith(ROOT)) {
    res.writeHead(403).end('Forbidden');
    return;
  }

  fs.stat(full, (err, st) => {
    if (err || !st.isFile()) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('404 Not Found: ' + pathname);
      return;
    }
    const ext = path.extname(full).toLowerCase();
    const type = MIME[ext] || 'application/octet-stream';

    // wasm / task 檔案較大，支援 Range 與長快取
    res.writeHead(200, {
      'Content-Type': type,
      'Content-Length': st.size,
      'Cache-Control': ext === '.wasm' || ext === '.task' ? 'public, max-age=86400' : 'no-cache',
      // 保留跨源隔離的可能性（MediaPipe 部分情境需要）
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    });

    if (req.method === 'HEAD') { res.end(); return; }
    fs.createReadStream(full).pipe(res);
  });
});

server.listen(PORT, '127.0.0.1', () => {
  const msg = `
  ╔══════════════════════════════════════════════════╗
  ║   AR 喪屍圍城 — 本地伺服器已啟動                  ║
  ╚══════════════════════════════════════════════════╝

  請在瀏覽器開啟：  http://localhost:${PORT}/

  · 需要鏡頭權限（Chrome / Edge 皆可）
  · 換 port：      node serve.js 9000
  · 停止：         Ctrl + C

`;
  console.log(msg);
});

server.on('error', (e) => {
  if (e.code === 'EADDRINUSE') {
    console.error(`\n  ✗ Port ${PORT} 已被占用，請改用：node serve.js ${PORT + 1}\n`);
  } else {
    console.error('\n  ✗ 伺服器錯誤：', e.message, '\n');
  }
  process.exit(1);
});
