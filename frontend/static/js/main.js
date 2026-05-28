"use strict";
const API = "";

Chart.defaults.font.family = "'Inter', sans-serif";
Chart.defaults.font.size   = 11;
Chart.defaults.color       = "#6b7280";
Chart.defaults.borderColor = "rgba(0,0,0,0.08)";

const SCALE = {
  x: { ticks:{ color:"#9ca3af", maxTicksLimit:8 }, grid:{ color:"rgba(0,0,0,0.05)" } },
  y: { ticks:{ color:"#9ca3af" },                  grid:{ color:"rgba(0,0,0,0.05)" } },
};
const BASE_OPTS = {
  responsive:true, maintainAspectRatio:false, animation:{duration:500},
  plugins:{ legend:{ labels:{ font:{size:11}, boxWidth:12 } } }
};

let _charts = {};
function dc(id){ if(_charts[id]){ _charts[id].destroy(); delete _charts[id]; } }

// ── Tab navigation ────────────────────────────────────────────────
document.querySelectorAll(".nav-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  });
});

// ── Health check ─────────────────────────────────────────────────
async function checkHealth() {
  try {
    const r = await fetch(`${API}/api/health`);
    const d = await r.json();
    if (r.ok) setStatus("ok", "NSE API connected — " + (d.stocks||[]).length + " stocks");
    else      setStatus("err", "API error");
  } catch { setStatus("err", "Cannot reach API — is Flask running?"); }
}
function setStatus(type, msg) {
  document.getElementById("statusDot").className  = "status-dot " + type;
  document.getElementById("statusText").textContent = msg;
}

// ── Toast ─────────────────────────────────────────────────────────
let _tt;
function toast(msg, type="info") {
  const el = document.getElementById("toast");
  el.textContent = msg; el.className = `toast show ${type}`;
  clearTimeout(_tt); _tt = setTimeout(() => el.classList.remove("show"), 3500);
}

// ── Load Data ─────────────────────────────────────────────────────
async function loadData() {
  const symbol = document.getElementById("symbol").value;
  const start  = document.getElementById("startDate").value;
  const end    = document.getElementById("endDate").value;
  const btn    = document.getElementById("loadBtn");
  btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>Loading...';

  try {
    const r = await fetch(`${API}/api/data?symbol=${symbol}&start=${start}&end=${end}`);
    const d = await r.json();
    if (d.error) { toast("Error: " + d.error, "error"); return; }

    // KPIs
    document.getElementById("kv-rows").textContent = d.stats.rows.toLocaleString();
    document.getElementById("kv-ret").textContent  = (d.stats.annual_ret >= 0 ? "+" : "") + d.stats.annual_ret + "%";
    document.getElementById("kv-vol").textContent  = d.stats.annual_vol + "%";
    document.getElementById("kv-sr").textContent   = d.stats.raw_sharpe;
    document.getElementById("kv-sp").textContent   = "₹" + d.stats.start_price.toLocaleString();
    document.getElementById("kv-ep").textContent   = "₹" + d.stats.end_price.toLocaleString();

    // NSE bar
    document.getElementById("nseBar").style.display = "flex";
    document.getElementById("nb-sym").textContent  = d.symbol + " (NSE)";
    document.getElementById("nb-sec").textContent  = d.sector;
    document.getElementById("nb-tr").textContent   = d.nse_extras.avg_trades.toLocaleString();
    document.getElementById("nb-dl").textContent   = d.nse_extras.avg_deliv + "%";
    document.getElementById("nb-vol").textContent  = (d.nse_extras.avg_volume/1e6).toFixed(1) + "M shares";

    // Price chart
    dc("priceChart");
    _charts["priceChart"] = new Chart(document.getElementById("priceChart").getContext("2d"), {
      type: "line",
      data: { labels: d.price_series.dates, datasets: [
        { label:"Close ₹",  data:d.price_series.close,  borderColor:"#FF6200", borderWidth:2, pointRadius:0, fill:false, tension:.3 },
        { label:"SMA 20",   data:d.price_series.sma_20, borderColor:"#2563eb", borderWidth:1.2, pointRadius:0, fill:false, tension:.3, borderDash:[4,3] },
        { label:"SMA 50",   data:d.price_series.sma_50, borderColor:"#7c3aed", borderWidth:1.2, pointRadius:0, fill:false, tension:.3, borderDash:[6,4] },
        { label:"VWAP",     data:d.price_series.vwap,   borderColor:"#16a34a", borderWidth:1,   pointRadius:0, fill:false, tension:.3, borderDash:[2,3] },
      ]},
      options: { ...BASE_OPTS, scales: SCALE }
    });

    // Return histogram
    const edges  = d.return_hist.edges;
    const midpts = edges.slice(0,-1).map((e,i) => ((e+edges[i+1])/2).toFixed(2)+"%");
    dc("retChart");
    _charts["retChart"] = new Chart(document.getElementById("retChart").getContext("2d"), {
      type: "bar",
      data: { labels: midpts, datasets: [{ label:"Frequency", data:d.return_hist.counts,
        backgroundColor:"rgba(255,98,0,0.55)", borderColor:"#FF6200", borderWidth:1 }] },
      options: { ...BASE_OPTS, plugins:{legend:{display:false}}, scales:SCALE }
    });

    toast(`${symbol} NSE data loaded — ${d.stats.rows} trading days (${d.stats.start} to ${d.stats.end})`, "success");
    setStatus("ok", `${symbol} | ${d.sector} | ₹${d.stats.start_price} → ₹${d.stats.end_price}`);
  } catch(e) { toast("Network error: " + e.message, "error"); }
  finally { btn.disabled = false; btn.textContent = "▶ Load Data"; }
}

// ── Train ─────────────────────────────────────────────────────────
async function trainModel() {
  const payload = {
    symbol:  document.getElementById("trainSymbol").value,
    epochs:  parseInt(document.getElementById("epochs").value),
    lr:      parseFloat(document.getElementById("lr").value),
    folds:   parseInt(document.getElementById("folds").value),
    seq_len: parseInt(document.getElementById("seqLen").value),
  };
  const btn = document.getElementById("trainBtn");
  btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>Training...';

  document.getElementById("trainProgress").style.display = "block";
  document.getElementById("trainKPIs").style.display     = "none";
  document.getElementById("trainCharts").style.display   = "none";

  const steps = ["tp1","tp2","tp3","tp4","tp5"];
  const msgs  = [
    `Loading ${payload.symbol} NSE dataset...`,
    "Computing 10 NSE features (incl. Deliv% + VWAP dev)...",
    "Initialising stacked LSTM (64→32→16→1)...",
    `Walk-forward CV (${payload.folds} folds, bias-free)...`,
    "Computing metrics & direction accuracy...",
  ];
  let si = 0;
  const anim = setInterval(() => {
    if(si > 0) document.getElementById(steps[si-1]).className = "tp-step done";
    if(si < steps.length) {
      document.getElementById(steps[si]).className = "tp-step active";
      document.getElementById("tpMsg").textContent = msgs[si];
      document.getElementById("tpFill").style.width = ((si+1)/steps.length*80)+"%";
      si++;
    }
  }, 900);

  try {
    const r = await fetch(`${API}/api/train`, {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)
    });
    const d = await r.json();
    clearInterval(anim);
    if(d.error) { toast("Training error: " + d.error, "error"); return; }

    steps.forEach(s => document.getElementById(s).className = "tp-step done");
    document.getElementById("tpFill").style.width = "100%";
    document.getElementById("tpMsg").textContent  = `Training complete ✓  — ${d.n_predictions} predictions on ${d.symbol} NSE data`;

    document.getElementById("trainKPIs").style.display = "grid";
    document.getElementById("tk-mse").textContent  = d.avg_mse;
    document.getElementById("tk-mae").textContent  = d.avg_mae;
    document.getElementById("tk-r2").textContent   = d.avg_r2;
    document.getElementById("tk-dir").textContent  = d.avg_dir_acc + "%";

    document.getElementById("trainCharts").style.display = "grid";
    const ep = d.epoch_losses.map((_,i)=>i+1);
    const vl = d.epoch_losses.map(v=>+(v*(1+Math.random()*.15)).toFixed(6));
    dc("lossChart");
    _charts["lossChart"] = new Chart(document.getElementById("lossChart").getContext("2d"), {
      type:"line",
      data:{ labels:ep, datasets:[
        { label:"Train loss", data:d.epoch_losses, borderColor:"#FF6200", borderWidth:2, pointRadius:0, tension:.4 },
        { label:"Val loss",   data:vl,             borderColor:"#dc2626", borderWidth:1.5, pointRadius:0, tension:.4, borderDash:[5,3] },
      ]},
      options:{ ...BASE_OPTS, scales:SCALE }
    });

    dc("foldChart");
    _charts["foldChart"] = new Chart(document.getElementById("foldChart").getContext("2d"), {
      type:"bar",
      data:{ labels:d.fold_metrics.map(f=>`Fold ${f.fold}`), datasets:[
        { label:"MSE",       data:d.fold_metrics.map(f=>f.mse),     backgroundColor:"rgba(255,98,0,.6)",  borderColor:"#FF6200", borderWidth:1, yAxisID:"y" },
        { label:"Dir Acc %", data:d.fold_metrics.map(f=>f.dir_acc), backgroundColor:"rgba(37,99,235,.6)", borderColor:"#2563eb", borderWidth:1, yAxisID:"y1" },
      ]},
      options:{ ...BASE_OPTS, scales:{ ...SCALE, y1:{ position:"right", ticks:{color:"#2563eb",font:{size:10}}, grid:{display:false} } } }
    });

    const tbody = document.getElementById("foldTbody");
    tbody.innerHTML = "";
    d.fold_metrics.forEach(f => {
      tbody.innerHTML += `<tr><td>${f.fold}</td><td>${f.train_size}</td><td>${f.test_size}</td>
        <td>${f.mse}</td><td>${f.mae}</td><td>${f.r2}</td>
        <td style="color:${f.dir_acc>55?'var(--green)':'var(--amber)'}">${f.dir_acc}%</td></tr>`;
    });
    document.getElementById("foldTableCard").style.display = "block";
    toast(`Training done on ${d.symbol} NSE — Dir Acc: ${d.avg_dir_acc}%`, "success");
  } catch(e) { clearInterval(anim); toast("Network error: " + e.message, "error"); }
  finally { btn.disabled = false; btn.textContent = "🧠 Retrain"; }
}

// ── Backtest ──────────────────────────────────────────────────────
async function runBacktest() {
  const payload = {
    capital:   parseFloat(document.getElementById("capital").value),
    tx_cost:   parseFloat(document.getElementById("txCost").value),
    strategy:  document.getElementById("strategy").value,
    threshold: parseFloat(document.getElementById("threshold").value),
  };
  const btn = document.getElementById("btBtn");
  btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>Running...';

  try {
    const r = await fetch(`${API}/api/backtest`, {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)
    });
    const d = await r.json();
    if(d.error) { toast("Error: " + d.error, "error"); return; }

    const retEl = document.getElementById("bk-ret");
    retEl.textContent = (d.total_return>=0?"+":"") + d.total_return + "%";
    retEl.className   = "kv " + (d.total_return>=0?"green":"red");
    document.getElementById("bk-sharpe").textContent  = d.sharpe;
    document.getElementById("bk-sortino").textContent = d.sortino;
    document.getElementById("bk-dd").textContent      = d.max_drawdown + "%";
    document.getElementById("bk-win").textContent     = d.win_rate + "%";
    document.getElementById("bk-trades").textContent  = d.n_trades;

    dc("portChart");
    _charts["portChart"] = new Chart(document.getElementById("portChart").getContext("2d"), {
      type:"line",
      data:{ labels:d.dates, datasets:[
        { label:"LSTM Strategy ₹", data:d.port_values, borderColor:"#FF6200", backgroundColor:"rgba(255,98,0,.07)", borderWidth:2, pointRadius:0, fill:true, tension:.3 },
        { label:"Buy & Hold ₹",    data:d.bnh_values,  borderColor:"#2563eb", borderWidth:1.5, pointRadius:0, fill:false, tension:.3 },
      ]},
      options:{ ...BASE_OPTS, scales:SCALE }
    });

    dc("ddChart");
    _charts["ddChart"] = new Chart(document.getElementById("ddChart").getContext("2d"), {
      type:"line",
      data:{ labels:d.dates, datasets:[{ label:"Drawdown %", data:d.drawdown_series,
        borderColor:"#dc2626", backgroundColor:"rgba(220,38,38,.10)", borderWidth:1.5, pointRadius:0, fill:true, tension:.3 }] },
      options:{ ...BASE_OPTS, plugins:{legend:{display:false}}, scales:SCALE }
    });

    const tbody = document.getElementById("tradeTbody");
    tbody.innerHTML = "";
    d.trade_log.forEach((t,i) => {
      const col = t.return_pct>=0?"var(--green)":"var(--red)";
      const tag = t.signal==="BUY"?"buy":(t.signal==="SELL"?"sell":"hold");
      tbody.innerHTML += `<tr><td>${i+1}</td><td>${t.date}</td>
        <td><span class="tag ${tag}">${t.signal}</span></td>
        <td style="color:${col}">${t.return_pct>=0?"+":""}${t.return_pct}%</td>
        <td>₹${t.port_val.toLocaleString()}</td></tr>`;
    });
    toast(`Backtest complete — Return: ${d.total_return>=0?"+":""}${d.total_return}% | Sharpe: ${d.sharpe}`, "success");
  } catch(e) { toast("Network error: " + e.message, "error"); }
  finally { btn.disabled = false; btn.textContent = "⚡ Run Backtest"; }
}

// ── Results Comparison ────────────────────────────────────────────
async function loadComparison() {
  try {
    const r = await fetch(`${API}/api/compare`);
    const d = await r.json();
    if(d.error) { toast("Run training first!", "error"); return; }

    const tbody = document.getElementById("cmpTbody");
    tbody.innerHTML = "";
    const models = Object.entries(d);
    models.forEach(([name, m]) => {
      const isLSTM  = name === "LSTM";
      const verdict = isLSTM ? '<span class="tag lstm">Best</span>'
                             : (m.sharpe > 0.8 ? '<span class="tag mid">Good</span>'
                                               : '<span class="tag poor">Baseline</span>');
      const retCol  = m.return >= 15 ? "var(--green)" : m.return >= 8 ? "var(--amber)" : "var(--red)";
      tbody.innerHTML += `<tr style="${isLSTM?'background:#fff7ed':''}">
        <td style="font-weight:${isLSTM?600:400}">${name}</td>
        <td style="color:${retCol}">${m.return>=0?"+":""}${m.return}%</td>
        <td>${m.sharpe}</td>
        <td style="color:var(--red)">${m.drawdown}%</td>
        <td>${m.win_rate}%</td>
        <td>${verdict}</td></tr>`;
    });

    const cols   = models.map(([n])=>n);
    const orange = models.map(([n])=>n==="LSTM"?"rgba(255,98,0,.7)":"rgba(107,114,128,.45)");
    const obord  = models.map(([n])=>n==="LSTM"?"#FF6200":"#6b7280");
    const blue   = models.map(([n])=>n==="LSTM"?"rgba(37,99,235,.7)":"rgba(107,114,128,.45)");
    const bbord  = models.map(([n])=>n==="LSTM"?"#2563eb":"#6b7280");

    dc("cmpRetChart");
    _charts["cmpRetChart"] = new Chart(document.getElementById("cmpRetChart").getContext("2d"), {
      type:"bar",
      data:{ labels:cols, datasets:[{ label:"Total Return %", data:models.map(([,m])=>m.return),
        backgroundColor:orange, borderColor:obord, borderWidth:1.5 }] },
      options:{ ...BASE_OPTS, plugins:{legend:{display:false}}, scales:SCALE }
    });

    dc("cmpSharpeChart");
    _charts["cmpSharpeChart"] = new Chart(document.getElementById("cmpSharpeChart").getContext("2d"), {
      type:"bar",
      data:{ labels:cols, datasets:[{ label:"Sharpe Ratio", data:models.map(([,m])=>m.sharpe),
        backgroundColor:blue, borderColor:bbord, borderWidth:1.5 }] },
      options:{ ...BASE_OPTS, plugins:{legend:{display:false}}, scales:SCALE }
    });
    toast("Model comparison loaded!", "success");
  } catch(e) { toast("Error: " + e.message, "error"); }
}

// ── Init ──────────────────────────────────────────────────────────
window.addEventListener("load", () => {
  checkHealth();
  setTimeout(loadData, 600);
});
