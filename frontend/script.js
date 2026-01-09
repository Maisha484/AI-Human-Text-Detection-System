const API_BASE = "http://127.0.0.1:5000";

const els = {
  input: document.getElementById("inputText"),
  wordCount: document.getElementById("wordCount"),
  charCount: document.getElementById("charCount"),
  btnAnalyze: document.getElementById("btnAnalyze"),
  btnClear: document.getElementById("btnClear"),
  btnCopy: document.getElementById("btnCopy"),
  btnDownload: document.getElementById("btnDownload"),
  btnHealth: document.getElementById("btnHealth"),
  btnTheme: document.getElementById("btnTheme"),
  btnSampleHuman: document.getElementById("btnSampleHuman"),
  btnSampleAI: document.getElementById("btnSampleAI"),
  fileInput: document.getElementById("fileInput"),
  alert: document.getElementById("alert"),
  labelBadge: document.getElementById("labelBadge"),
  aiProb: document.getElementById("aiProb"),
  humanProb: document.getElementById("humanProb"),
  barFill: document.getElementById("barFill"),
  rWords: document.getElementById("rWords"),
  rChars: document.getElementById("rChars"),
  rSents: document.getElementById("rSents"),
  historyList: document.getElementById("historyList"),
  btnClearHistory: document.getElementById("btnClearHistory"),
  spinner: document.getElementById("spinner"),
};

const SAMPLE_HUMAN = `I wrote this paragraph to explain my weekend. I went to the local market early in the morning, bought vegetables, and talked with a neighbor about our plans for the holidays. Later, I cooked lunch and spent the afternoon reading a book. It wasn’t anything dramatic, but it felt calm and productive.`;

const SAMPLE_AI = `In contemporary discourse, transportation systems are evaluated through multiple dimensions, including efficiency, accessibility, and sustainability. By integrating data-driven planning with community-centered design, cities can reduce congestion while improving the reliability of everyday travel. Such an approach balances environmental goals with practical mobility needs.`;

function setAlert(msg, kind = "error") {
  if (!msg) {
    els.alert.classList.add("hidden");
    els.alert.textContent = "";
    return;
  }
  els.alert.classList.remove("hidden");
  els.alert.textContent = msg;
}

function countStats(text) {
  const clean = (text || "").trim();
  const words = clean ? clean.split(/\s+/).filter(Boolean) : [];
  return { words: words.length, chars: clean.length };
}

function updateCounts() {
  const { words, chars } = countStats(els.input.value);
  els.wordCount.textContent = String(words);
  els.charCount.textContent = String(chars);
}

function setLoading(isLoading) {
  if (isLoading) {
    els.btnAnalyze.classList.add("loading");
    els.btnAnalyze.disabled = true;
  } else {
    els.btnAnalyze.classList.remove("loading");
    els.btnAnalyze.disabled = false;
  }
}

function setResult(payload) {
  const label = payload.label || "—";
  const aiP = typeof payload.ai_probability === "number" ? payload.ai_probability : null;

  els.labelBadge.textContent = label;

  els.labelBadge.classList.remove("ai", "human");
  if (label.toLowerCase().includes("ai")) els.labelBadge.classList.add("ai");
  if (label.toLowerCase().includes("human")) els.labelBadge.classList.add("human");

  if (aiP !== null) {
    const pct = Math.max(0, Math.min(100, Math.round(aiP * 100)));
    els.aiProb.textContent = `${pct}%`;
    els.humanProb.textContent = `${100 - pct}%`;
    els.barFill.style.width = `${pct}%`;
  } else {
    els.aiProb.textContent = "—";
    els.humanProb.textContent = "—";
    els.barFill.style.width = "0%";
  }

  els.rWords.textContent = payload.word_count ?? "—";
  els.rChars.textContent = payload.char_count ?? "—";
  els.rSents.textContent = payload.sentence_hint ?? "—";
}

function saveToHistory(item) {
  const key = "aiHumanHistory";
  const current = JSON.parse(localStorage.getItem(key) || "[]");
  current.unshift(item);
  const trimmed = current.slice(0, 5);
  localStorage.setItem(key, JSON.stringify(trimmed));
  renderHistory();
}

function renderHistory() {
  const key = "aiHumanHistory";
  const items = JSON.parse(localStorage.getItem(key) || "[]");
  if (!items.length) {
    els.historyList.textContent = "No history yet.";
    return;
  }
  els.historyList.innerHTML = "";
  items.forEach((it) => {
    const div = document.createElement("div");
    div.className = "history-item";
    div.innerHTML = `
      <div class="row">
        <div class="label">${it.label}</div>
        <div class="small">${it.aiPct}% AI</div>
      </div>
      <div class="small">${it.preview}</div>
    `;
    div.addEventListener("click", () => {
      els.input.value = it.fullText;
      updateCounts();
      setResult(it.raw);
      setAlert("");
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
    els.historyList.appendChild(div);
  });
}

async function checkHealth() {
  setAlert("");
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error("Server not reachable");
    const data = await res.json();
    const msg = data.model_loaded
      ? "✅ Server is running. Model is ready."
      : "⚠️ Server is running, but model not found. Train it first: python train_model.py";
    setAlert(msg);
  } catch (e) {
    setAlert("❌ Cannot reach backend. Start it: cd backend && python app.py");
  }
}

async function analyze() {
  setAlert("");
  const text = els.input.value || "";
  const { words } = countStats(text);
  if (text.trim().length < 40) {
    setAlert("Please provide more text (at least ~40 characters). Longer is better.");
    return;
  }
  if (words < 30) {
    setAlert("Tip: for better accuracy, use 80+ words. Short text can be unreliable.", "warn");
  }

  setLoading(true);
  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });

    const data = await res.json();
    if (!res.ok) {
      setAlert(data.error || "Prediction failed.");
      return;
    }

    setResult(data);

    const aiPct = Math.round((data.ai_probability ?? 0) * 100);
    const preview = (text.trim().replace(/\s+/g, " ").slice(0, 110)) + (text.trim().length > 110 ? "…" : "");
    saveToHistory({ label: data.label, aiPct, preview, fullText: text, raw: data });
  } catch (e) {
    setAlert("Something went wrong. Make sure backend is running at http://127.0.0.1:5000");
  } finally {
    setLoading(false);
  }
}

function copyResult() {
  const label = els.labelBadge.textContent;
  const ai = els.aiProb.textContent;
  const human = els.humanProb.textContent;
  const text = `Result: ${label}\nAI probability: ${ai}\nHuman probability: ${human}`;
  navigator.clipboard.writeText(text).then(() => setAlert("✅ Result copied to clipboard."));
}

function downloadReport() {
  const report = {
    created_at: new Date().toISOString(),
    input_preview: (els.input.value || "").slice(0, 400),
    result: {
      label: els.labelBadge.textContent,
      ai_probability_display: els.aiProb.textContent,
      human_probability_display: els.humanProb.textContent,
    },
  };
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "analysis_report.json";
  a.click();
  URL.revokeObjectURL(a.href);
}

function toggleTheme() {
  const root = document.documentElement;
  const current = root.getAttribute("data-theme") || "dark";
  const next = current === "light" ? "dark" : "light";
  root.setAttribute("data-theme", next);
  localStorage.setItem("theme", next);
  els.btnTheme.textContent = next === "light" ? "☀️" : "🌙";
}

function initTheme() {
  const theme = localStorage.getItem("theme") || "dark";
  document.documentElement.setAttribute("data-theme", theme);
  els.btnTheme.textContent = theme === "light" ? "☀️" : "🌙";
}

els.input.addEventListener("input", updateCounts);
els.btnAnalyze.addEventListener("click", analyze);
els.btnClear.addEventListener("click", () => {
  els.input.value = "";
  updateCounts();
  setResult({});
  setAlert("");
});
els.btnCopy.addEventListener("click", copyResult);
els.btnDownload.addEventListener("click", downloadReport);
els.btnHealth.addEventListener("click", checkHealth);
els.btnTheme.addEventListener("click", toggleTheme);
els.btnSampleHuman.addEventListener("click", () => { els.input.value = SAMPLE_HUMAN; updateCounts(); });
els.btnSampleAI.addEventListener("click", () => { els.input.value = SAMPLE_AI; updateCounts(); });

els.btnClearHistory.addEventListener("click", () => {
  localStorage.removeItem("aiHumanHistory");
  renderHistory();
});

els.fileInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const text = await file.text();
  els.input.value = text;
  updateCounts();
  setAlert("✅ File loaded. Click Analyze.");
});

initTheme();
updateCounts();
renderHistory();
