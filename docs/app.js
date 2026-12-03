import { phonemize } from './frontend.js';
import { loadModels, synthesize, pcmToWavBlob } from './pivo.js';

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

const els = {
  text: $('#text'),
  voice: $('#voice'),
  deemph: $('#deemph'),
  normPeak: $('#norm-peak'),
  generate: $('#generate'),
  generateLabel: $('#generate-label'),
  status: $('#status'),
  bar: $('#bar'),
  barFill: $('#bar-fill'),
  stageEmpty: $('#stage-empty'),
  stageLoading: $('#stage-loading'),
  stageError: $('#stage-error'),
  stageReady: $('#stage-ready'),
  waveform: $('#waveform'),
  audio: $('#audio-player'),
  download: $('#download-wav'),
  metricTokens: $('#metric-tokens'),
  metricFrames: $('#metric-frames'),
  metricSeconds: $('#metric-seconds'),
  metricRatio: $('#metric-ratio'),
  auditNorm: $('#audit-norm'),
  normalized: $('#normalized'),
  themeToggle: $('#theme-toggle'),
  themeToggleLabel: $('#theme-toggle-label'),
  sampleList: $('#sample-list'),
  copyCli: $('#copy-cli'),
  cliCode: $('#cli-code'),
  copyStatus: $('#copy-status'),
};

const state = {
  modelReady: false,
  busy: false,
  lastPcm: null,
  lastObjectUrl: null,
};

function setStage(stage, errorMessage = '') {
  els.stageEmpty.hidden = stage !== 'empty';
  els.stageLoading.hidden = stage !== 'loading';
  els.stageError.hidden = stage !== 'error';
  els.stageReady.hidden = stage !== 'ready';
  if (stage === 'error') {
    els.stageError.textContent = errorMessage;
  }
}

function showProgress(frac, label) {
  const pct = Math.round(Math.min(1, Math.max(0, frac)) * 100);
  els.bar.hidden = false;
  els.barFill.style.width = `${pct}%`;
  if (label) els.status.textContent = label;
}

function drawWaveform(pcm) {
  const canvas = els.waveform;
  if (!canvas || !pcm || pcm.length === 0) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssWidth = canvas.clientWidth || 600;
  const cssHeight = canvas.clientHeight || 84;
  canvas.width = Math.round(cssWidth * dpr);
  canvas.height = Math.round(cssHeight * dpr);

  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.scale(dpr, dpr);

  const styles = getComputedStyle(document.documentElement);
  const bg = styles.getPropertyValue('--surface').trim() || '#FFFFFF';
  const axis = styles.getPropertyValue('--border').trim() || '#D2C9B8';
  const wave = styles.getPropertyValue('--accent').trim() || '#A83218';

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssWidth, cssHeight);

  const mid = cssHeight / 2;
  ctx.strokeStyle = axis;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(cssWidth, mid);
  ctx.stroke();

  const barStep = 3;
  const barWidth = 2;
  const numBars = Math.max(1, Math.floor(cssWidth / barStep));
  const samplesPerBar = pcm.length / numBars;
  const ampScale = mid - 6;

  ctx.fillStyle = wave;
  for (let b = 0; b < numBars; b++) {
    const start = Math.floor(b * samplesPerBar);
    const end = Math.min(pcm.length, Math.max(start + 1, Math.floor((b + 1) * samplesPerBar)));
    let minVal = 0;
    let maxVal = 0;
    for (let i = start; i < end; i++) {
      const s = pcm[i];
      if (s < minVal) minVal = s;
      if (s > maxVal) maxVal = s;
    }
    const yTop = mid - maxVal * ampScale;
    const yBot = mid - minVal * ampScale;
    const h = Math.max(2, yBot - yTop);
    ctx.fillRect(b * barStep, yTop, barWidth, h);
  }
}

function updateThemeUi() {
  const isDark = document.documentElement.dataset.theme === 'dark';
  els.themeToggle.setAttribute('aria-pressed', String(isDark));
  els.themeToggleLabel.textContent = isDark ? 'Mode Terang' : 'Mode Gelap';
}

function initThemeToggle() {
  updateThemeUi();
  els.themeToggle.addEventListener('click', () => {
    const nextDark = document.documentElement.dataset.theme !== 'dark';
    if (nextDark) {
      document.documentElement.dataset.theme = 'dark';
    } else {
      delete document.documentElement.dataset.theme;
    }
    try {
      localStorage.setItem('pivo-theme', nextDark ? 'dark' : 'light');
    } catch (_) {}
    updateThemeUi();
    if (state.lastPcm) drawWaveform(state.lastPcm);
  });
}

function initPresets() {
  for (const btn of $$('.preset-btn')) {
    btn.addEventListener('click', () => {
      const preset = btn.dataset.preset;
      if (!preset) return;
      els.text.value = preset;
      els.text.focus();
    });
  }
}

function initSampleTabs() {
  const tabs = $$('[role="tab"][data-filter]');
  const rows = $$('.sample-row[data-group]');

  function activateTab(tab) {
    const filter = tab.dataset.filter;
    for (const t of tabs) {
      const selected = t === tab;
      t.setAttribute('aria-selected', String(selected));
      t.tabIndex = selected ? 0 : -1;
    }
    els.sampleList.setAttribute('aria-labelledby', tab.id);
    for (const row of rows) {
      const match = filter === 'all' || row.dataset.group === filter;
      row.hidden = !match;
    }
  }

  for (const tab of tabs) {
    tab.addEventListener('click', () => activateTab(tab));
    tab.addEventListener('keydown', (e) => {
      const idx = tabs.indexOf(tab);
      if (e.key === 'ArrowRight') {
        e.preventDefault();
        const next = tabs[(idx + 1) % tabs.length];
        activateTab(next);
        next.focus();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
        activateTab(prev);
        prev.focus();
      }
    });
  }
}

function initCopyCli() {
  let resetTimer = null;
  els.copyCli.addEventListener('click', async () => {
    const snippet = els.cliCode.textContent.trim();
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(snippet);
      } else {
        const tmp = document.createElement('textarea');
        tmp.value = snippet;
        tmp.setAttribute('readonly', '');
        tmp.style.position = 'fixed';
        tmp.style.opacity = '0';
        document.body.appendChild(tmp);
        tmp.select();
        document.execCommand('copy');
        document.body.removeChild(tmp);
      }
      els.copyCli.textContent = 'Tersalin';
      els.copyStatus.textContent = 'Perintah CLI berhasil disalin ke papan klip.';
    } catch (err) {
      els.copyStatus.textContent = 'Tidak dapat menyalin otomatis. Silakan salin manual dari kotak kode.';
    }
    if (resetTimer) clearTimeout(resetTimer);
    resetTimer = setTimeout(() => {
      els.copyCli.textContent = 'Salin perintah';
    }, 2400);
  });
}

async function initModels() {
  els.generate.disabled = true;
  els.generateLabel.textContent = 'Memuat model...';
  try {
    await loadModels({ onProgress: showProgress });
    state.modelReady = true;
    els.status.textContent = 'Model v12b INDspeech siap. Pilih contoh kalimat atau ketik teks lalu tekan Sintesis Suara.';
    els.bar.hidden = true;
    els.generate.disabled = false;
    els.generateLabel.textContent = 'Sintesis Suara';
  } catch (err) {
    console.error('[PiVo] gagal memuat model', err);
    els.status.textContent = `Gagal memuat model ONNX: ${err.message}`;
    els.bar.hidden = true;
    els.generateLabel.textContent = 'Muat ulang halaman';
    els.generate.disabled = false;
    els.generate.onclick = () => location.reload();
  }
}

async function onGenerate() {
  if (!state.modelReady || state.busy) return;
  const text = els.text.value.trim();
  if (!text) {
    els.status.textContent = 'Masukkan teks Bahasa Indonesia terlebih dahulu.';
    setStage('error', 'Teks kosong. Ketik kalimat atau pilih salah satu contoh di atas.');
    els.text.focus();
    return;
  }

  state.busy = true;
  els.generate.disabled = true;
  els.generateLabel.textContent = 'Menyintesis...';
  setStage('loading');

  try {
    const parsed = phonemize(text);
    els.auditNorm.textContent = `Normalisasi: "${parsed.normalizedText}"`;
    const logLines = parsed.mappingLog.length
      ? parsed.mappingLog.join('\n')
      : '(tidak ada perubahan normalisasi)';
    els.normalized.textContent = `${logLines}\n\nSimbol (${parsed.symbols.length}): ${parsed.symbols.join(' ')}`;

    const voice = parseInt(els.voice.value, 10);
    const rawDeemph = parseFloat(els.deemph.value);
    const deemphasisCoef = Number.isFinite(rawDeemph) ? Math.min(0.99, Math.max(0, rawDeemph)) : 0.85;
    const normalizePeak = els.normPeak.checked ? 0.85 : 0;

    const { pcm, frames, seconds } = await synthesize(parsed.tokenIds, voice, {
      deemphasisCoef,
      normalizePeak,
      onProgress: showProgress,
    });

    if (state.lastObjectUrl) URL.revokeObjectURL(state.lastObjectUrl);
    const blob = pcmToWavBlob(pcm);
    const url = URL.createObjectURL(blob);
    state.lastObjectUrl = url;
    state.lastPcm = pcm;

    els.audio.src = url;
    els.download.href = url;
    els.metricTokens.textContent = `${parsed.tokenIds.length} token`;
    els.metricFrames.textContent = `${frames} frame`;
    els.metricSeconds.textContent = `${seconds.toFixed(2).replace('.', ',')} detik`;
    els.metricRatio.textContent = `${(frames / parsed.tokenIds.length).toFixed(1).replace('.', ',')} frame/token`;

    setStage('ready');
    drawWaveform(pcm);
    els.status.textContent = 'Sintesis selesai. Putar audio atau unduh berkas WAV.';
    els.bar.hidden = true;
  } catch (err) {
    console.error('[PiVo] gagal sintesis', err);
    setStage('error', `Gagal menyintesis: ${err.message}`);
    els.status.textContent = 'Sintesis gagal. Periksa pesan kesalahan di panel hasil.';
    els.bar.hidden = true;
  } finally {
    state.busy = false;
    els.generate.disabled = false;
    els.generateLabel.textContent = 'Sintesis Suara';
  }
}

window.addEventListener('resize', () => {
  if (state.lastPcm) drawWaveform(state.lastPcm);
});

els.generate.addEventListener('click', onGenerate);

initThemeToggle();
initPresets();
initSampleTabs();
initCopyCli();
setStage('empty');
initModels();
