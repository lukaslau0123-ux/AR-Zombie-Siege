/**
 * main.js — 啟動裝配（UI 綁定、鏡頭授權、模型載入、模擬模式切換、匯出）
 *
 * 這裡刻意保持「薄」：所有遊戲邏輯在 game.js，所有視覺在 render.js。
 * main.js 只做三件事：
 *   1. 把 DOM 事件接上 Game
 *   2. 處理鏡頭/模型的失敗路徑（授權被拒 → 模擬模式，仍然可玩可展示）
 *   3. 匯出 CSV / JSON
 */
import { CONFIG } from './config.js';
import { Game, GS } from './game.js';
import { Tracker, MockTracker, startCamera } from './tracker.js';
import { downloadBlob, nowMs } from './util.js';

const $ = (id) => document.getElementById(id);

const els = {
  canvas: $('game'),
  video: $('cam'),
  overlay: $('overlay'),
  status: $('status'),
  btnStart: $('btn-start'),
  btnSim: $('btn-sim'),
  btnPause: $('btn-pause'),
  btnRestart: $('btn-restart'),
  btnExport: $('btn-export'),
  btnJson: $('btn-json'),
  btnCam: $('btn-cam'),
  progressBar: $('progress-bar'),
  progressText: $('progress-text'),
  hudSummary: $('hud-summary'),
  statsHint: $('stats-hint'),
  chkDebug: $('chk-debug'),
  chkAudio: $('chk-audio'),
  chkTelemetry: $('chk-telemetry'),
  summaryBox: $('summary-box'),
};

let game = null;
let tracker = null;
let cameraStream = null;
let usingSim = false;
let lastError = null;

/* ═══════════ 狀態顯示 ═══════════ */

function setStatus(html, kind = 'info') {
  if (!els.status) return;
  els.status.innerHTML = html;
  els.status.dataset.kind = kind;
}

function setProgress(pct, text) {
  if (els.progressBar) els.progressBar.style.width = `${Math.round(pct * 100)}%`;
  if (els.progressText) els.progressText.textContent = text || '';
}

function showOverlay(show) {
  if (els.overlay) els.overlay.hidden = !show;
}

/* ═══════════ 狀態徽章（頂欄） ═══════════ */

const STATE_LABEL = {
  [GS.BOOT]: ['待機', 'idle'],
  [GS.MENU]: ['待機', 'idle'],
  [GS.CALIBRATE]: ['校準中', 'calibrate'],
  [GS.PLAYING]: ['進行中', 'playing'],
  [GS.INTERMISSION]: ['波次間', 'intermission'],
  [GS.PAUSED]: ['已暫停', 'paused'],
  [GS.GAME_OVER]: ['已結束', 'over'],
};

function updateStateChip(state) {
  const el = $('state-chip');
  const txt = $('state-text');
  if (!el || !txt) return;
  const [label, kind] = STATE_LABEL[state] || ['待機', 'idle'];
  txt.textContent = label;
  el.dataset.state = kind;
}

function onGameState({ state }) {
  if (els.btnPause) {
    els.btnPause.disabled = !(state === GS.PLAYING || state === GS.INTERMISSION || state === GS.PAUSED);
    els.btnPause.textContent = state === GS.PAUSED ? '繼續' : '暫停';
  }
  updateStateChip(state);
  if (state === GS.GAME_OVER) renderSummary();
}

/* ═══════════ 主流程 ═══════════ */

const PARAMS = new URLSearchParams(location.search);
const AUTO_SIM = PARAMS.get('sim') === '1';
const AUTO_PLAY = AUTO_SIM && PARAMS.get('auto') === '1';

async function init() {
  tracker = new Tracker();
  game = new Game({
    canvas: els.canvas,
    video: els.video,
    tracker,
    onState: onGameState,
  });
  window.__game = game;   // 供 console 除錯與自動化測試

  game.boot();
  game.start();

  bindUI();

  // ?sim=1 直接進模擬模式（無鏡頭展示 / 自動化截圖）
  if (AUTO_SIM) { await enableSimMode(); return; }

  await loadModelsWithCamera();
}

/* ── 鏡頭 + 模型 ── */

async function loadModelsWithCamera() {
  setStatus('正在請求鏡頭權限…');
  setProgress(0.02, '鏡頭');

  try {
    cameraStream = await startCamera(els.video);
    els.video.classList.add('ready');
    // 注意：不要在鏡頭就緒時就關閉遮罩。此時模型仍在載入、btnStart 仍為 disabled，
    // 關掉遮罩會讓使用者看到一片空畫面且無處可按。遮罩統一在模型載入完成後關閉。
    setStatus('鏡頭就緒，正在載入 MediaPipe 模型…');
  } catch (e) {
    lastError = e;
    setStatus(
      `<b>鏡頭不可用</b>：${escapeHtml(e.message || String(e))}<br>
       你仍然可以：(1) 以「模擬模式」體驗完整遊戲與情緒遙測流程；
       (2) 用滑鼠鍵盤操作；(3) 在 <code>localhost</code> 或 <code>https</code> 下重試。
       <br><span class="dim">提示：Chrome 要求安全來源（https: 或 http://localhost）。直接雙擊 index.html（file://）會取不到鏡頭。</span>`,
      'warn'
    );
  }

  try {
    await tracker.load((text, pct) => {
      setStatus(`正在載入模型… ${text}`);
      setProgress(0.1 + pct * 0.85, text);
    });
    setProgress(1, `就緒（${tracker.delegate}）`);
    setStatus(
      `模型載入完成 · 推論後端 <b>${tracker.delegate}</b> · 版本 ${CONFIG.version}<br>
       <span class="dim">手部 21 點 / 姿態 33 點 / 人臉 478 點 + 52 blendshapes 全部在本機執行，影像不會上傳。</span>`,
      'ok'
    );
    els.btnStart.disabled = false;
    els.btnStart.focus();
    // 模型就緒才關閉遮罩（此時 btnStart 可用，使用者能直接開始）
    if (!usingSim) showOverlay(false);
  } catch (e) {
    lastError = e;
    console.error('[models]', e);
    setStatus(
      `<b>模型載入失敗</b>：${escapeHtml(e.message || String(e))}<br>
       請確認 <code>vendor/tasks-vision</code> 與 <code>assets/models</code> 目錄完整，
       並以 HTTP 伺服器開啟（不要用 file://）。<br>
       現在可改用「模擬模式」完整體驗遊戲流程。`,
      'error'
    );
    setProgress(0, '失敗');
  }
}

/* ── 模擬模式：完全不載入 MediaPipe，用合成資料驅動 ── */

async function enableSimMode() {
  usingSim = true;
  if (cameraStream) {
    cameraStream.getTracks().forEach((t) => t.stop());
    cameraStream = null;
    els.video.srcObject = null;
    els.video.classList.remove('ready');
  }
  showOverlay(false);

  const mock = new MockTracker();
  await mock.load();
  tracker = mock;

  if (game) game.stop();
  game = new Game({
    canvas: els.canvas,
    video: els.video,
    tracker: mock,
    onState: onGameState,
  });
  window.__game = game;
  game.boot();
  game.start();

  // 模擬模式的自動瞄準：讓畫面自己打得漂亮，方便無鏡頭展示與截圖
  mock.onAimRequest = () => {};
  attachSimDriver(mock);

  setStatus(
    `<b>模擬模式已啟用</b> · 不使用鏡頭與 MediaPipe，資料為合成訊號。<br>
     <span class="dim">用途：無鏡頭環境展示、自動化測試、CI 截圖驗證。滑鼠仍可自由瞄準。</span>`,
    'warn'
  );
  els.btnStart.disabled = false;
  els.btnStart.textContent = '開始遊戲（模擬）';

  if (AUTO_PLAY) setTimeout(() => autoStart(), 350);
}

function autoStart() {
  if (!game) return;
  game.startGame({ calibrate: false });
}

/** 模擬模式的自動玩家：把準星推向最近的喪屍頭部 */
function attachSimDriver(mock) {
  const timer = setInterval(() => {
    if (!game || game.state !== GS.PLAYING) return;
    if (game.reloading) return;
    const alive = game.zombies.list.filter((z) => z.alive && z.lastScreen);
    if (!alive.length) return;
    // 優先打最近的，其次打最接近準星的（模擬人類取捨）
    const target = alive.sort((a, b) => a.z - b.z)[0];
    const hx = target.lastScreen.head.x;
    const hy = target.lastScreen.head.y;
    mock.setTarget(hx / CONFIG.view.width, hy / CONFIG.view.height);

    // triggerMinHoldMs 是 90ms，必須按超過才會擊發
    mock.setTrigger(true);
    setTimeout(() => mock.setTrigger(false), 130);
  }, 260);
  window.__simDriver = { stop: () => clearInterval(timer) };
}

/* ── UI 綁定 ── */

function bindUI() {
  els.btnStart?.addEventListener('click', () => {
    game.startGame({ calibrate: !usingSim });
    els.btnStart.blur();
  });

  els.btnSim?.addEventListener('click', () => enableSimMode());

  els.btnPause?.addEventListener('click', () => game.togglePause());

  els.btnRestart?.addEventListener('click', () => {
    game.startGame({ calibrate: false });
    renderSummary();
  });

  els.btnExport?.addEventListener('click', () => {
    const sid = game.telemetry.sessionId;
    game.telemetry.flush();
    // 1) 事件窗逐樣本（提案 6.4 節規格：每事件 ~38 行）
    downloadBlob(`telemetry_window_${sid}.csv`, game.telemetry.toWindowCSV());
    // 2) 事件級長格式（一事件一列，含峰值與延遲）
    downloadBlob(`telemetry_events_${sid}.csv`, game.telemetry.toEventsCSV());
    // 3) 逐幀原始序列（環形緩衝內最近 3 秒，供檢查波形）
    downloadBlob(`telemetry_raw_${sid}.csv`, game.telemetry.toRawCSV());
  });

  els.btnJson?.addEventListener('click', () => {
    const json = JSON.stringify(game.exportReport(), null, 2);
    downloadBlob(`session_report_${game.telemetry.sessionId}.json`, json, 'application/json;charset=utf-8');
  });

  els.btnCam?.addEventListener('click', async () => {
    if (usingSim) { location.reload(); return; }
    if (cameraStream) {
      cameraStream.getTracks().forEach((t) => t.stop());
      cameraStream = null;
      els.video.srcObject = null;
      els.video.classList.remove('ready');
      setStatus('鏡頭已停止。', 'warn');
    }
  });

  els.chkDebug?.addEventListener('change', (e) => {
    CONFIG.feel.showDebug = e.target.checked;
  });
  els.chkAudio?.addEventListener('change', (e) => {
    game.audio.setEnabled(e.target.checked);
  });
  els.chkTelemetry?.addEventListener('change', (e) => {
    game.telemetry.enabled = e.target.checked;
    CONFIG.telemetry.enabled = e.target.checked;
  });

  window.addEventListener('keydown', (e) => {
    if (e.code === 'KeyP' || e.code === 'Escape') { game.togglePause(); e.preventDefault(); }
    if (e.code === 'KeyR' && game.state === GS.GAME_OVER) { game.startGame({ calibrate: false }); renderSummary(); }
    if (e.code === 'Enter' && (game.state === GS.MENU || game.state === GS.BOOT)) {
      game.startGame({ calibrate: !usingSim });
    }
    if (e.code === 'KeyH') {
      document.body.classList.toggle('hide-ui');
    }
  });

  // 首次點擊解鎖 WebAudio
  window.addEventListener('pointerdown', () => game.audio.unlock(), { once: true });
  window.addEventListener('keydown', () => game.audio.unlock(), { once: true });

  // 暫停時暫停影片解碼，省電
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) game.pause();
  });

  setInterval(updateStats, 500);
}

/**
 * 側欄「本局數據」——每 500ms 更新。
 * 只更新已存在的節點的文字，不重建整個 DOM：
 * innerHTML 重建會讓 60fps 的版面反覆 reflow，也會讓選字/無障礙焦點斷掉。
 */
function updateStats() {
  if (!game) return;

  const r = game.exportReport();
  const stats = game.stats;
  const vals = [
    `${(r.accuracy * 100).toFixed(0)}%`,  // 命中率
    String(stats.headshots),              // 爆頭
    String(stats.dodges),                 // 閃避
    String(stats.kills),                  // 擊殺
    String(game.telemetry.events.length), // 事件
    String(r.bestCombo),                  // 最高連擊
  ];

  const cells = els.hudSummary?.querySelectorAll('.stat-v');
  if (cells && cells.length === vals.length) {
    for (let i = 0; i < vals.length; i++) {
      if (cells[i].textContent !== vals[i]) cells[i].textContent = vals[i];
    }
  }

  // 模擬模式標記：寫在區塊標題右側，不佔版面
  if (els.statsHint) {
    const txt = usingSim ? 'SIM · 合成訊號' : '即時';
    if (els.statsHint.textContent !== txt) els.statsHint.textContent = txt;
  }
}

function renderSummary() {
  if (!game || !els.summaryBox) return;
  const r = game.exportReport();
  const t = r.telemetry;
  const row = (label, v, sub = '') =>
    `<tr><th>${label}</th><td>${v}${sub ? `<span class="sub">${sub}</span>` : ''}</td></tr>`;
  els.summaryBox.innerHTML = `
    <table class="summary-table">
      ${row('生存波次', r.wave)}
      ${row('總分', r.score)}
      ${row('最高連擊', r.bestCombo)}
      ${row('命中率', `${(r.accuracy * 100).toFixed(1)}%`, `${game.stats.hits}/${game.stats.shots}`)}
      ${row('爆頭率', `${(r.headshotRate * 100).toFixed(1)}%`, `${game.stats.headshots} 次`)}
      ${row('閃避成功率', `${(r.dodgeRate * 100).toFixed(1)}%`, `${game.stats.dodges} 成功 / ${game.stats.hitsTaken} 受擊`)}
      ${row('驚嚇指數', t.startle.mean.toFixed(3), `峰值 ${t.startle.peak.toFixed(3)} · 延遲 ${t.startle.latency}ms · n=${t.startle.n}`)}
      ${row('緊張指數', t.stress.mean.toFixed(3), `峰值 ${t.stress.peak.toFixed(3)} · 延遲 ${t.stress.latency}ms · n=${t.stress.n}`)}
      ${row('愉悅指數', t.joy.mean.toFixed(3), `峰值 ${t.joy.peak.toFixed(3)} · 延遲 ${t.joy.latency}ms · n=${t.joy.n}`)}
      ${row('推論後端', r.delegate, `偵測耗時 ${r.detectCostMs}ms`)}
      ${row('時長', `${(r.durationMs / 1000).toFixed(1)}s`)}
    </table>
    <p class="disclaimer">
      注意：以上「情緒指數」為面部動作單元（blendshape）強度的估計，
      並非情緒的真實量測；情緒命名僅為操作性定義，供比較與趨勢分析使用。
    </p>
  `;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

/* ── 啟動 ── */

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}
