/* ══════════════════════════════════════════════
   SpamSense — Frontend Application
══════════════════════════════════════════════ */

const API = 'http://localhost:5000/api';

// ─── State ─────────────────────────────────────────────────────────────────
const state = {
  models: null,
  history: JSON.parse(localStorage.getItem('spamsense_history') || '[]'),
  examples: null,
  chart: null,
};

// ─── DOM Helpers ─────────────────────────────────────────────────────────────
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => [...document.querySelectorAll(sel)];

function show(el) { if (el) el.classList.remove('hidden'); }
function hide(el) { if (el) el.classList.add('hidden'); }

function toast(msg, duration = 3000) {
  const t = $('#toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), duration);
}

// ─── Tab Navigation ──────────────────────────────────────────────────────────
$$('.nav-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    const target = tab.dataset.tab;
    $$('.nav-tab').forEach(t => t.classList.remove('active'));
    $$('.tab-panel').forEach(p => p.classList.remove('active'));
    tab.classList.add('active');
    $(`#tab-${target}`).classList.add('active');

    if (target === 'analytics') loadAnalytics();
  });
});

// ─── Status Check ─────────────────────────────────────────────────────────────
async function checkStatus() {
  try {
    const res = await fetch(`${API}/status`);
    const data = await res.json();
    const dot = $('.status-dot');
    const text = $('.status-text');

    if (data.models_ready) {
      dot.className = 'status-dot ready';
      text.textContent = 'Models Ready';
      state.models = data.results;
    } else {
      dot.className = 'status-dot error';
      text.textContent = 'Not Trained';
    }
  } catch (e) {
    const dot = $('.status-dot');
    const text = $('.status-text');
    dot.className = 'status-dot error';
    text.textContent = 'Offline';
  }
}

// ─── Load Examples ────────────────────────────────────────────────────────────
async function loadExamples() {
  try {
    const res = await fetch(`${API}/examples`);
    state.examples = await res.json();
  } catch (e) {
    state.examples = {
      spam: [
        "WINNER!! As a valued network customer you have been selected to receive a 900 prize reward! To claim call 09061701461.",
        "Urgent! You have won a 1 week FREE membership in our 100000 Prize Jackpot! Txt the word: CLAIM to No: 81010",
      ],
      ham: [
        "Hey, are you free tonight? Want to grab dinner at that new place?",
        "Don't forget we have a meeting at 3pm tomorrow. See you then!",
      ]
    };
  }
}

// ─── Classify Tab ─────────────────────────────────────────────────────────────
const messageInput = $('#messageInput');
const charCount = $('#charCount');
const classifyBtn = $('#classifyBtn');

messageInput.addEventListener('input', () => {
  charCount.textContent = messageInput.value.length;
});

$('#clearBtn').addEventListener('click', () => {
  messageInput.value = '';
  charCount.textContent = '0';
  hide($('#resultContent'));
  show($('#resultPlaceholder'));
});

$('#exampleSpamBtn').addEventListener('click', async () => {
  if (!state.examples) await loadExamples();
  const examples = state.examples.spam;
  messageInput.value = examples[Math.floor(Math.random() * examples.length)];
  charCount.textContent = messageInput.value.length;
});

$('#exampleHamBtn').addEventListener('click', async () => {
  if (!state.examples) await loadExamples();
  const examples = state.examples.ham;
  messageInput.value = examples[Math.floor(Math.random() * examples.length)];
  charCount.textContent = messageInput.value.length;
});

classifyBtn.addEventListener('click', classifyMessage);

messageInput.addEventListener('keydown', (e) => {
  if (e.ctrlKey && e.key === 'Enter') classifyMessage();
});

async function classifyMessage() {
  const msg = messageInput.value.trim();
  if (!msg) { toast('⚠️ Please enter a message first'); return; }

  classifyBtn.disabled = true;
  classifyBtn.textContent = 'Classifying…';

  try {
    const modelKey = $('#modelSelect').value;
    const res = await fetch(`${API}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: msg, model: modelKey })
    });

    if (!res.ok) {
      const err = await res.json();
      toast(`❌ ${err.error || 'Server error'}`);
      return;
    }

    const data = await res.json();
    renderResult(data);
    addToHistory(data);

  } catch (e) {
    toast('❌ Cannot connect to server. Make sure Flask is running.');
  } finally {
    classifyBtn.disabled = false;
    classifyBtn.textContent = 'Classify →';
  }
}

function renderResult(data) {
  hide($('#resultPlaceholder'));
  show($('#resultContent'));

  // Verdict
  const block = $('#verdictBlock');
  block.className = `verdict-block ${data.is_spam ? 'spam-verdict' : 'ham-verdict'}`;
  $('#verdictIcon').textContent = data.is_spam ? '🚨' : '✅';
  $('#verdictLabel').textContent = data.is_spam ? 'SPAM DETECTED' : 'LEGITIMATE';
  $('#verdictConfidence').textContent = `${data.confidence}% confidence`;

  // Probability bar
  const hamW = data.ham_probability;
  $('#probBarFill').style.width = `${hamW}%`;
  $('#hamPct').textContent = `${data.ham_probability}%`;
  $('#spamPct').textContent = `${data.spam_probability}%`;

  // Indicators
  const list = $('#indicatorsList');
  list.innerHTML = '';
  if (data.indicators && data.indicators.length > 0) {
    show($('#indicatorsSection'));
    data.indicators.forEach(ind => {
      const chip = document.createElement('span');
      chip.className = `indicator-chip ${ind.risk}`;
      chip.textContent = ind.label;
      list.appendChild(chip);
    });
  } else {
    hide($('#indicatorsSection'));
  }

  // Stats
  const modelNames = {
    naive_bayes: 'NB',
    logistic_regression: 'LR',
    svm: 'SVM',
    best: 'Best'
  };
  $('#statTime').textContent = data.processing_time_ms;
  $('#statModel').textContent = modelNames[data.model_used] || data.model_used;
  $('#statWords').textContent = data.features?.word_count ?? '—';
}

// ─── History ─────────────────────────────────────────────────────────────────
function addToHistory(data) {
  const entry = {
    message: data.message,
    prediction: data.prediction,
    confidence: data.confidence,
    timestamp: new Date().toLocaleTimeString(),
  };
  state.history.unshift(entry);
  if (state.history.length > 20) state.history.pop();
  localStorage.setItem('spamsense_history', JSON.stringify(state.history));
  renderHistory();
}

function renderHistory() {
  const section = $('#historySection');
  const list = $('#historyList');
  if (state.history.length === 0) { section.style.display = 'none'; return; }
  section.style.display = 'block';
  list.innerHTML = '';
  state.history.forEach((entry, i) => {
    const el = document.createElement('div');
    el.className = 'history-item';
    el.innerHTML = `
      <span class="history-badge ${entry.prediction}">${entry.prediction.toUpperCase()}</span>
      <span class="history-text">${escHtml(entry.message)}</span>
      <span class="history-time">${entry.timestamp}</span>
    `;
    el.addEventListener('click', () => {
      messageInput.value = entry.message;
      charCount.textContent = entry.message.length;
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
    list.appendChild(el);
  });
}

$('#clearHistoryBtn').addEventListener('click', () => {
  state.history = [];
  localStorage.removeItem('spamsense_history');
  renderHistory();
});

// ─── Analytics Tab ─────────────────────────────────────────────────────────────
async function loadAnalytics() {
  if (state.modelsLoaded) return;
  try {
    const res = await fetch(`${API}/models`);
    if (!res.ok) {
      $('#analyticsLoading').innerHTML = '<p style="color:var(--neon-red)">Models not trained yet. Go to the Train tab.</p>';
      return;
    }
    const data = await res.json();
    state.modelsData = data;
    renderAnalytics(data);
    state.modelsLoaded = true;
  } catch (e) {
    $('#analyticsLoading').innerHTML = '<p style="color:var(--neon-red)">Cannot connect to server.</p>';
  }
}

function renderAnalytics(data) {
  hide($('#analyticsLoading'));
  show($('#analyticsData'));

  const models = ['naive_bayes', 'logistic_regression', 'svm'];
  const modelClasses = { naive_bayes: 'nb', logistic_regression: 'lr', svm: 'svm' };
  const grid = $('#modelCardsGrid');
  grid.innerHTML = '';

  models.forEach(key => {
    const m = data[key];
    if (!m) return;
    const isBest = data.best_model === key;
    const card = document.createElement('div');
    card.className = `model-perf-card ${modelClasses[key]}${isBest ? ' best-model' : ''}`;
    card.innerHTML = `
      <div class="model-perf-name">
        ${m.name}
        ${isBest ? '<span class="model-best-badge">BEST</span>' : ''}
      </div>
      <div class="model-perf-metrics">
        <div class="metric-item">
          <div class="metric-name">Accuracy</div>
          <div class="metric-val accent-green">${m.accuracy}%</div>
        </div>
        <div class="metric-item">
          <div class="metric-name">F1 Score</div>
          <div class="metric-val accent-blue">${m.f1_score}%</div>
        </div>
        <div class="metric-item">
          <div class="metric-name">Precision</div>
          <div class="metric-val accent-yellow">${m.precision}%</div>
        </div>
        <div class="metric-item">
          <div class="metric-name">Recall</div>
          <div class="metric-val accent-red">${m.recall}%</div>
        </div>
      </div>
      <div style="margin-top:12px; font-size:0.72rem; color:var(--text-muted)">
        5-Fold CV F1: ${m.cv_mean}% ± ${m.cv_std}%
      </div>
    `;
    grid.appendChild(card);
  });

  // Metrics Bar Chart
  if (state.chart) state.chart.destroy();
  const ctx = $('#metricsChart').getContext('2d');
  const labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score'];
  state.chart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: models.filter(k => data[k]).map((k, i) => ({
        label: data[k].name,
        data: [data[k].accuracy, data[k].precision, data[k].recall, data[k].f1_score],
        backgroundColor: [
          'rgba(108,99,255,0.7)',
          'rgba(255,101,132,0.7)',
          'rgba(67,233,123,0.7)'
        ][i],
        borderColor: [
          'rgb(108,99,255)',
          'rgb(255,101,132)',
          'rgb(67,233,123)'
        ][i],
        borderWidth: 1, borderRadius: 4,
      }))
    },
    options: {
      responsive: true, maintainAspectRatio: true,
      plugins: { legend: { labels: { color: 'rgba(240,240,255,0.6)', font: { family: 'Space Mono', size: 10 } } } },
      scales: {
        x: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: 'rgba(240,240,255,0.5)', font: { family: 'Space Mono', size: 10 } } },
        y: {
          min: 80, max: 100,
          grid: { color: 'rgba(255,255,255,0.05)' },
          ticks: { color: 'rgba(240,240,255,0.5)', font: { family: 'Space Mono', size: 10 }, callback: v => v + '%' }
        }
      }
    }
  });

  // Confusion Matrix
  renderConfusionMatrix('naive_bayes', data);
  $$('.cm-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      $$('.cm-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderConfusionMatrix(btn.dataset.model, data);
    });
  });

  // Dataset stats
  const ds = data.dataset_stats;
  if (ds) {
    const pct = v => ds.total ? ((v / ds.total) * 100).toFixed(1) : '—';
    $('#datasetStats').innerHTML = `
      <div class="ds-stat"><div class="ds-val">${ds.total.toLocaleString()}</div><div class="ds-label">Total Messages</div></div>
      <div class="ds-stat"><div class="ds-val" style="color:var(--neon-red)">${ds.spam.toLocaleString()}</div><div class="ds-label">Spam (${pct(ds.spam)}%)</div></div>
      <div class="ds-stat"><div class="ds-val">${ds.ham.toLocaleString()}</div><div class="ds-label">Legitimate (${pct(ds.ham)}%)</div></div>
      <div class="ds-stat"><div class="ds-val" style="color:var(--neon-blue)">${ds.train_size.toLocaleString()}</div><div class="ds-label">Training Set</div></div>
    `;
  }
}

function renderConfusionMatrix(modelKey, data) {
  const m = data[modelKey];
  if (!m || !m.confusion_matrix) return;
  const cm = m.confusion_matrix;
  // [[TN, FP], [FN, TP]]
  const tn = cm[0][0], fp = cm[0][1], fn = cm[1][0], tp = cm[1][1];

  $('#confusionMatrix').innerHTML = `
    <div></div>
    <div class="cm-label">Pred: Ham</div>
    <div class="cm-label">Pred: Spam</div>
    <div class="cm-label">Act: Ham</div>
    <div class="cm-cell cm-tn">${tn}<div class="cm-sublabel">True Neg</div></div>
    <div class="cm-cell cm-fp">${fp}<div class="cm-sublabel">False Pos</div></div>
    <div class="cm-label">Act: Spam</div>
    <div class="cm-cell cm-fn">${fn}<div class="cm-sublabel">False Neg</div></div>
    <div class="cm-cell cm-tp">${tp}<div class="cm-sublabel">True Pos</div></div>
  `;
}

// ─── Batch Tab ────────────────────────────────────────────────────────────────
const batchInput = $('#batchInput');
const batchLineCount = $('#batchLineCount');

batchInput.addEventListener('input', () => {
  const lines = batchInput.value.split('\n').filter(l => l.trim()).length;
  batchLineCount.textContent = `${lines} message${lines !== 1 ? 's' : ''}`;
});

$('#batchExampleBtn').addEventListener('click', async () => {
  if (!state.examples) await loadExamples();
  const all = [...state.examples.spam.slice(0, 3), ...state.examples.ham.slice(0, 3)];
  batchInput.value = all.join('\n');
  batchInput.dispatchEvent(new Event('input'));
});

$('#batchClassifyBtn').addEventListener('click', async () => {
  const lines = batchInput.value.split('\n').filter(l => l.trim());
  if (!lines.length) { toast('⚠️ No messages to classify'); return; }

  const btn = $('#batchClassifyBtn');
  btn.disabled = true; btn.textContent = 'Classifying…';

  try {
    const res = await fetch(`${API}/predict/batch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: lines })
    });

    if (!res.ok) {
      const err = await res.json();
      toast(`❌ ${err.error}`);
      return;
    }

    const data = await res.json();
    renderBatchResults(data);
  } catch (e) {
    toast('❌ Cannot connect to server.');
  } finally {
    btn.disabled = false; btn.textContent = 'Classify All →';
  }
});

function renderBatchResults(data) {
  const card = $('#batchResultCard');
  card.style.display = 'block';

  const s = data.summary;
  $('#batchSummary').innerHTML = `
    Total: ${s.total} |
    <span class="spam-count">Spam: ${s.spam}</span> |
    <span class="ham-count">Ham: ${s.ham}</span>
  `;

  const list = $('#batchResultsList');
  list.innerHTML = '';
  data.results.forEach(r => {
    const el = document.createElement('div');
    el.className = `batch-result-item ${r.is_spam ? 'is-spam' : 'is-ham'}`;
    el.innerHTML = `
      <span class="history-badge ${r.prediction}">${r.prediction.toUpperCase()}</span>
      <span class="batch-result-text">${escHtml(r.message)}</span>
    `;
    list.appendChild(el);
  });
}

// ─── Train Tab ────────────────────────────────────────────────────────────────
$('#trainBtn').addEventListener('click', async () => {
  const btn = $('#trainBtn');
  const logEl = $('#trainLog');
  const logBody = $('#logBody');

  btn.disabled = true;
  btn.textContent = '⏳ Training in progress…';
  logEl.style.display = 'block';
  logBody.innerHTML = '';

  const lines = [
    { t: 0, msg: '> Initializing training pipeline…', cls: 'info' },
    { t: 500, msg: '> Loading SMS Spam Collection dataset…', cls: 'info' },
    { t: 1200, msg: '> Preprocessing: stemming & stop-word removal…', cls: 'info' },
    { t: 2000, msg: '> Building TF-IDF vectorizer (8,000 features, bigrams)…', cls: 'info' },
    { t: 2800, msg: '> Training Naive Bayes classifier…', cls: 'info' },
    { t: 3400, msg: '> Training Logistic Regression classifier…', cls: 'info' },
    { t: 4200, msg: '> Training Linear SVM classifier…', cls: 'info' },
    { t: 5000, msg: '> Running 5-fold cross-validation…', cls: 'info' },
  ];

  lines.forEach(({ t, msg, cls }) => {
    setTimeout(() => {
      const line = document.createElement('div');
      line.className = `log-line ${cls}`;
      line.textContent = msg;
      logBody.appendChild(line);
      logBody.scrollTop = logBody.scrollHeight;
    }, t);
  });

  try {
    const res = await fetch(`${API}/train`, { method: 'POST' });
    const data = await res.json();

    if (data.success) {
      const line = document.createElement('div');
      line.className = 'log-line success';
      line.textContent = '✅ Training complete! Models saved to /models/';
      logBody.appendChild(line);

      // Print metrics
      const modelKeys = ['naive_bayes', 'logistic_regression', 'svm'];
      modelKeys.forEach(k => {
        if (data.results[k]) {
          const m = data.results[k];
          const l = document.createElement('div');
          l.className = 'log-line success';
          l.textContent = `  ${m.name}: Acc=${m.accuracy}% | F1=${m.f1_score}%`;
          logBody.appendChild(l);
        }
      });

      logBody.scrollTop = logBody.scrollHeight;
      toast('🎉 Training complete!');
      await checkStatus();
      state.modelsLoaded = false; // force analytics reload
    } else {
      const line = document.createElement('div');
      line.className = 'log-line error';
      line.textContent = `❌ Error: ${data.error}`;
      logBody.appendChild(line);
      toast('❌ Training failed. Check log.');
    }
  } catch (e) {
    const line = document.createElement('div');
    line.className = 'log-line error';
    line.textContent = '❌ Cannot connect to server. Is Flask running?';
    logBody.appendChild(line);
    toast('❌ Server not reachable.');
  } finally {
    btn.disabled = false;
    btn.textContent = '🚀 Start Training';
  }
});

// ─── Utilities ────────────────────────────────────────────────────────────────
function escHtml(text) {
  return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

// ─── Init ─────────────────────────────────────────────────────────────────────
(async function init() {
  await checkStatus();
  await loadExamples();
  renderHistory();
  // Refresh status every 30s
  setInterval(checkStatus, 30000);
})();
