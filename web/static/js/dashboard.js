const EMOTION_COLORS = {
  neutral: "#64748b",
  calm: "#0ea5e9",
  happy: "#22c55e",
  sad: "#3b82f6",
  angry: "#ef4444",
  fearful: "#a855f7",
  disgust: "#84cc16",
  surprised: "#f59e0b",
  boredom: "#94a3b8",
};

const studioAlert = document.getElementById("studioAlert");
const tabStudio = document.getElementById("tabStudio");
const tabHistory = document.getElementById("tabHistory");
const studioSection = document.getElementById("studioSection");
const historySection = document.getElementById("historySection");

function showError(msg) {
  studioAlert.textContent = msg;
  studioAlert.classList.remove("hidden");
}
function hideError() {
  studioAlert.classList.add("hidden");
}

document.getElementById("logoutBtn").onclick = async () => {
  await fetch("/api/auth/logout", { method: "POST" });
  window.location.href = "/login";
};

tabStudio.onclick = () => {
  tabStudio.classList.add("active");
  tabHistory.classList.remove("active");
  studioSection.classList.remove("hidden");
  historySection.classList.add("hidden");
};

tabHistory.onclick = () => {
  tabHistory.classList.add("active");
  tabStudio.classList.remove("active");
  historySection.classList.remove("hidden");
  studioSection.classList.add("hidden");
  loadHistory();
};

// Mode switching
const modeButtons = document.querySelectorAll("[data-mode]");
const modePanels = {
  sample: document.getElementById("modeSample"),
  upload: document.getElementById("modeUpload"),
  mic: document.getElementById("modeMic"),
};

modeButtons.forEach((btn) => {
  btn.onclick = () => {
    modeButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const m = btn.dataset.mode;
    Object.entries(modePanels).forEach(([k, el]) => el.classList.toggle("hidden", k !== m));
    hideError();
  };
});

// Sample Clips
const sampleSelect = document.getElementById("sampleSelect");
const samplePlayer = document.getElementById("samplePlayer");

async function loadSamples() {
  const res = await fetch("/api/samples");
  if (!res.ok) return;
  const data = await res.json();
  sampleSelect.innerHTML = "";
  data.samples.forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s.name;
    opt.textContent = `${s.label} (${s.name})`;
    sampleSelect.appendChild(opt);
  });
  if (data.samples.length > 0) {
    samplePlayer.src = `/api/samples/${encodeURIComponent(data.samples[0].name)}`;
  }
}

sampleSelect.onchange = () => {
  if (sampleSelect.value) {
    samplePlayer.src = `/api/samples/${encodeURIComponent(sampleSelect.value)}`;
  }
};

document.getElementById("analyzeSampleBtn").onclick = async () => {
  if (!sampleSelect.value) return;
  const fd = new FormData();
  fd.append("sample_name", sampleSelect.value);
  fd.append("source_type", "sample");
  await runPrediction(fd, "analyzeSampleBtn");
};

// File Upload
let uploadedFile = null;
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("audioFileInput");
const uploadPlayer = document.getElementById("uploadPlayer");
const uploadFileInfo = document.getElementById("uploadFileInfo");
const analyzeUploadBtn = document.getElementById("analyzeUploadBtn");

function handleSelectedFile(file) {
  if (!file) return;
  uploadedFile = file;
  uploadFileInfo.textContent = `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  uploadPlayer.src = URL.createObjectURL(file);
  uploadPlayer.classList.remove("hidden");
  analyzeUploadBtn.disabled = false;
}

dropzone.onclick = () => fileInput.click();
fileInput.onchange = (e) => handleSelectedFile(e.target.files[0]);
dropzone.ondragover = (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
};
dropzone.ondragleave = () => dropzone.classList.remove("dragover");
dropzone.ondrop = (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) handleSelectedFile(e.dataTransfer.files[0]);
};

analyzeUploadBtn.onclick = async () => {
  if (!uploadedFile) return;
  const fd = new FormData();
  fd.append("file", uploadedFile);
  fd.append("source_type", "upload");
  await runPrediction(fd, "analyzeUploadBtn");
};

// Pure-JS Browser PCM WAV Microphone Recorder
let audioCtx = null;
let micStream = null;
let scriptNode = null;
let recordedChunks = [];
let recordedWavBlob = null;

const startRecBtn = document.getElementById("startRecBtn");
const stopRecBtn = document.getElementById("stopRecBtn");
const micStatus = document.getElementById("micStatus");
const micPlayer = document.getElementById("micPlayer");
const analyzeMicBtn = document.getElementById("analyzeMicBtn");

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

startRecBtn.onclick = async () => {
  hideError();
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const source = audioCtx.createMediaStreamSource(micStream);
    scriptNode = audioCtx.createScriptProcessor(4096, 1, 1);
    recordedChunks = [];
    scriptNode.onaudioprocess = (e) => {
      recordedChunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    };
    source.connect(scriptNode);
    scriptNode.connect(audioCtx.destination);

    startRecBtn.classList.add("hidden");
    stopRecBtn.classList.remove("hidden");
    micStatus.innerHTML = '<span class="rec-dot"></span> Recording live speech... Click Stop when done.';
    analyzeMicBtn.disabled = true;
  } catch (err) {
    showError("Microphone permission denied or unavailable: " + err.message);
  }
};

stopRecBtn.onclick = () => {
  if (scriptNode) scriptNode.disconnect();
  if (micStream) micStream.getTracks().forEach((t) => t.stop());
  const sampleRate = audioCtx ? audioCtx.sampleRate : 44100;
  if (audioCtx) audioCtx.close();

  const totalLen = recordedChunks.reduce((acc, c) => acc + c.length, 0);
  const merged = new Float32Array(totalLen);
  let offset = 0;
  recordedChunks.forEach((c) => {
    merged.set(c, offset);
    offset += c.length;
  });

  recordedWavBlob = encodeWav(merged, sampleRate);
  micPlayer.src = URL.createObjectURL(recordedWavBlob);
  micPlayer.classList.remove("hidden");
  analyzeMicBtn.disabled = false;
  startRecBtn.classList.remove("hidden");
  stopRecBtn.classList.add("hidden");
  micStatus.textContent = "Recording captured! Play back or click Analyze Microphone Speech.";
};

analyzeMicBtn.onclick = async () => {
  if (!recordedWavBlob) return;
  const fd = new FormData();
  fd.append("file", recordedWavBlob, "mic_recording.wav");
  fd.append("source_type", "mic");
  await runPrediction(fd, "analyzeMicBtn");
};

// Inference & Visualization
async function runPrediction(formData, btnId) {
  hideError();
  const btn = document.getElementById(btnId);
  const prevText = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Analyzing acoustic features...";
  try {
    const res = await fetch("/api/predict", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Inference failed");
    renderResult(data);
    loadHistory();
  } catch (err) {
    showError(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = prevText;
  }
}

function renderResult(data) {
  document.getElementById("resultPlaceholder").classList.add("hidden");
  document.getElementById("resultBody").classList.remove("hidden");

  document.getElementById("resEmotion").textContent = data.emotion;
  document.getElementById("resEmotion").style.color = EMOTION_COLORS[data.emotion] || "#818cf8";
  document.getElementById("resConfidence").textContent = `${(data.confidence * 100).toFixed(2)}%`;
  document.getElementById("resLatency").textContent = `${data.latency_ms} ms · ${data.model_arch.toUpperCase()}`;

  const probBars = document.getElementById("probBars");
  probBars.innerHTML = "";
  Object.entries(data.probabilities)
    .sort((a, b) => b[1] - a[1])
    .forEach(([cls, prob]) => {
      const pct = (prob * 100).toFixed(2);
      const color = EMOTION_COLORS[cls] || "#6366f1";
      probBars.innerHTML += `
        <div class="prob-row">
          <span style="text-transform: capitalize; font-weight: 600;">${cls}</span>
          <div class="prob-track"><div class="prob-fill" style="width: ${pct}%; background: ${color};"></div></div>
          <span style="text-align: right; color: var(--text-muted);">${pct}%</span>
        </div>
      `;
    });

  const tel = data.telemetry || {};
  document.getElementById("telRms").textContent = tel.rms_energy ?? "—";
  document.getElementById("telCentroid").textContent = tel.spectral_centroid_hz ? `${tel.spectral_centroid_hz} Hz` : "—";

  drawWaveform(data.waveform || []);
  drawSpectrogram(data.mel_spectrogram || []);
}

function drawWaveform(samples) {
  const canvas = document.getElementById("waveformCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#090e1a";
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = "#1e293b";
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!samples.length) return;
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  const step = w / Math.max(samples.length - 1, 1);
  samples.forEach((v, i) => {
    const x = i * step;
    const y = h / 2 - v * (h * 0.42);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function drawSpectrogram(matrix) {
  const canvas = document.getElementById("specCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (!matrix.length) return;

  const rows = matrix.length;
  const cols = matrix[0].length;
  const cellW = w / cols;
  const cellH = h / rows;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = matrix[rows - 1 - r][c]; // Low freq at bottom
      const hue = 250 - v * 210; // indigo -> cyan -> amber
      const light = 10 + v * 58;
      ctx.fillStyle = `hsl(${hue}, 88%, ${light}%)`;
      ctx.fillRect(c * cellW, r * cellH, Math.ceil(cellW), Math.ceil(cellH));
    }
  }
}

// History
async function loadHistory() {
  const res = await fetch("/api/history");
  if (!res.ok) return;
  const data = await res.json();
  const preds = data.predictions || [];

  document.getElementById("myTotalCount").textContent = preds.length;
  if (preds.length > 0) {
    document.getElementById("myLastEmotion").textContent = preds[0].predicted_emotion;
    document.getElementById("myLastConf").textContent = `${(preds[0].confidence * 100).toFixed(1)}% · ${preds[0].filename}`;
  }

  const tbody = document.getElementById("historyTableBody");
  tbody.innerHTML = "";
  if (preds.length === 0) {
    tbody.innerHTML = '<tr><td colspan="9" class="muted" style="text-align: center;">No predictions recorded yet.</td></tr>';
    return;
  }

  preds.forEach((p) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>#${p.id}</td>
      <td>${p.filename}</td>
      <td>${p.source_type}</td>
      <td><span class="emotion-chip">${p.predicted_emotion}</span></td>
      <td>${(p.confidence * 100).toFixed(2)}%</td>
      <td>${p.model_arch}</td>
      <td>${p.latency_ms} ms</td>
      <td class="muted">${p.created_at}</td>
      <td><button class="btn btn-sm btn-danger" data-del="${p.id}">Delete</button></td>
    `;
    tbody.appendChild(tr);
  });

  tbody.querySelectorAll("[data-del]").forEach((btn) => {
    btn.onclick = async () => {
      await fetch(`/api/history/${btn.dataset.del}`, { method: "DELETE" });
      loadHistory();
    };
  });
}

document.getElementById("refreshHistoryBtn").onclick = loadHistory;

loadSamples();
loadHistory();
