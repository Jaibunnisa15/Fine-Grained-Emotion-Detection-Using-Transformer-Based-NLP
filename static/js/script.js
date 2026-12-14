"use strict";

const $ = (selector) => document.querySelector(selector);
const input = $("#emotion-input");
const analyzeButton = $("#analyze-button");
const errorMessage = $("#error-message");
const loadingMessage = $("#loading-message");
const resultsSection = $("#results-section");
const emotionColors = {
  anger: "#ff777e",
  disgust: "#6cdbb1",
  fear: "#b594ff",
  joy: "#e8ba65",
  neutral: "#92a0b7",
  sadness: "#7799ff",
  surprise: "#f49d68",
};
const emotionSymbols = {
  anger: "↗",
  disgust: "◉",
  fear: "⌁",
  joy: "✦",
  neutral: "—",
  sadness: "⌄",
  surprise: "✧",
};
let emotionChart = null;
let batchChart = null;
let lastBatchRows = [];

function updateInputCounts() {
  const text = input.value;
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  $("#word-count").textContent = `${words} ${words === 1 ? "word" : "words"}`;
  $("#char-count").textContent = `${text.length} / 1000 characters`;
}

function setBusy(button, busy, loadingElement) {
  button.disabled = busy;
  loadingElement.hidden = !busy;
}

async function postJson(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || "The request could not be completed.");
  return body;
}

function displayPrediction(result) {
  const emotion = result.dominant_emotion;
  const color = emotionColors[emotion] || "#a78bfa";
  $("#dominant-emotion").textContent = emotion;
  $("#dominant-emotion").style.color = color;
  $("#dominant-symbol").textContent = emotionSymbols[emotion] || "✳";
  $("#dominant-symbol").style.color = color;
  $("#dominant-symbol").style.backgroundColor = `${color}20`;
  $("#dominant-tone").textContent = result.confidence >= 70
    ? "Strongest detected signal"
    : result.confidence >= 45
      ? "Moderate detected signal"
      : "Low-strength detected signal";
  $("#confidence-score").textContent = `${result.confidence.toFixed(2)}%`;
  $("#confidence-fill").style.width = `${result.confidence}%`;
  $("#prediction-note").textContent = result.truncated
    ? "Input was shortened to 1,000 characters before analysis. Scores are estimates and may not reflect the writer’s actual emotional state."
    : "This probability describes the model’s output, not the writer’s actual emotional state.";
  $("#result-word-count").textContent = `${result.word_count} ${result.word_count === 1 ? "word" : "words"}`;
  $("#result-char-count").textContent = `${result.character_count} ${result.character_count === 1 ? "character" : "characters"}`;

  $("#top-three").replaceChildren(...result.top_three.map((item, index) => {
    const row = document.createElement("div");
    row.className = "top-item";
    const rank = document.createElement("span");
    rank.className = "rank-number";
    rank.textContent = `0${index + 1}`;
    const labelWrap = document.createElement("div");
    const label = document.createElement("div");
    label.className = "top-label";
    label.textContent = item.label;
    const track = document.createElement("div");
    track.className = "mini-track";
    const fill = document.createElement("span");
    fill.style.width = `${item.percentage}%`;
    track.append(fill);
    labelWrap.append(label, track);
    const percentage = document.createElement("span");
    percentage.className = "top-score";
    percentage.textContent = `${item.percentage.toFixed(2)}%`;
    row.append(rank, labelWrap, percentage);
    return row;
  }));

  const tableBody = $("#score-table");
  tableBody.replaceChildren(...result.scores.map((item) => {
    const row = document.createElement("tr");
    const name = document.createElement("td");
    name.className = "emotion-name";
    name.textContent = item.label;
    const score = document.createElement("td");
    score.textContent = `${item.percentage.toFixed(2)}%`;
    const barCell = document.createElement("td");
    const track = document.createElement("div");
    track.className = "score-track";
    const fill = document.createElement("span");
    fill.style.width = `${item.percentage}%`;
    fill.style.backgroundColor = emotionColors[item.label] || "#8e7ae6";
    track.append(fill);
    barCell.append(track);
    row.append(name, score, barCell);
    return row;
  }));

  const context = $("#emotion-chart").getContext("2d");
  if (emotionChart) emotionChart.destroy();
  emotionChart = new Chart(context, {
    type: "bar",
    data: {
      labels: result.scores.map((item) => item.label),
      datasets: [{
        data: result.scores.map((item) => item.percentage),
        backgroundColor: result.scores.map((item) => `${emotionColors[item.label] || "#a78bfa"}cc`),
        borderRadius: 5,
        barThickness: 13,
      }],
    },
    options: {
      indexAxis: "y",
      maintainAspectRatio: false,
      responsive: true,
      animation: { duration: 350 },
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (context) => ` ${context.parsed.x.toFixed(2)}%` } },
      },
      scales: {
        x: {
          beginAtZero: true,
          max: 100,
          grid: { color: "rgba(161,174,218,.08)" },
          border: { display: false },
          ticks: { color: "#7d88a5", font: { size: 9 }, callback: (value) => `${value}%`, maxTicksLimit: 5 },
        },
        y: {
          reverse: true,
          grid: { display: false },
          border: { display: false },
          ticks: { color: "#aeb7d0", font: { size: 10 } },
        },
      },
    },
  });
  resultsSection.hidden = false;
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function analyzeText() {
  errorMessage.hidden = true;
  errorMessage.textContent = "";
  if (!input.value.trim()) {
    errorMessage.textContent = "Enter some text or choose an example sentence to analyze.";
    errorMessage.hidden = false;
    input.focus();
    return;
  }
  setBusy(analyzeButton, true, loadingMessage);
  try {
    const result = await postJson("/api/analyze", { text: input.value });
    displayPrediction(result);
  } catch (error) {
    errorMessage.textContent = error.message;
    errorMessage.hidden = false;
  } finally {
    setBusy(analyzeButton, false, loadingMessage);
  }
}

function showBatchResults(result) {
  lastBatchRows = result.rows;
  $("#batch-summary").textContent = `${result.total} ${result.total === 1 ? "text analyzed" : "texts analyzed"}`;
  $("#batch-stats").textContent = `${result.stats.skipped} skipped · ${result.stats.truncated} shortened · ${result.stats.capped} omitted at the 2,000-text limit`;
  const table = $("#batch-table");
  table.replaceChildren(...result.rows.map((item) => {
    const row = document.createElement("tr");
    const values = [item.row, item.text, item.predicted_emotion, `${Number(item.confidence_percent).toFixed(2)}%`];
    values.forEach((value, index) => {
      const cell = document.createElement("td");
      cell.textContent = value;
      if (index === 2) cell.className = "emotion-name";
      row.append(cell);
    });
    return row;
  }));

  const labels = Object.keys(result.distribution);
  if (batchChart) batchChart.destroy();
  batchChart = new Chart($("#batch-chart").getContext("2d"), {
    type: "bar",
    data: {
      labels,
      datasets: [{
        data: labels.map((label) => result.distribution[label]),
        backgroundColor: labels.map((label) => `${emotionColors[label] || "#a78bfa"}cc`),
        borderRadius: 4,
        barThickness: 11,
      }],
    },
    options: {
      indexAxis: "y",
      maintainAspectRatio: false,
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        x: { beginAtZero: true, grid: { color: "rgba(161,174,218,.08)" }, border: { display: false }, ticks: { color: "#7d88a5", precision: 0 } },
        y: { reverse: true, grid: { display: false }, border: { display: false }, ticks: { color: "#aeb7d0", font: { size: 9 } } },
      },
    },
  });
  $("#batch-results").hidden = false;
}

async function analyzeBatch() {
  const button = $("#batch-analyze-button");
  const error = $("#batch-error");
  const loading = $("#batch-loading");
  error.hidden = true;
  error.textContent = "";
  const upload = $("#csv-file").files[0];
  const text = $("#batch-input").value;
  if (!upload && !text.trim()) {
    error.textContent = "Enter one or more sentences, or choose a CSV file.";
    error.hidden = false;
    return;
  }

  setBusy(button, true, loading);
  try {
    let response;
    if (upload) {
      const formData = new FormData();
      formData.append("csv_file", upload);
      response = await fetch("/api/batch", { method: "POST", body: formData });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.error || "The batch request could not be completed.");
      showBatchResults(body);
    } else {
      response = await postJson("/api/batch", {
        texts: text.split(/\r?\n/).filter((line) => line.trim()),
      });
      showBatchResults(response);
    }
  } catch (requestError) {
    error.textContent = requestError.message;
    error.hidden = false;
  } finally {
    setBusy(button, false, loading);
  }
}

input.addEventListener("input", updateInputCounts);
analyzeButton.addEventListener("click", analyzeText);
input.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") analyzeText();
});
$("#clear-button").addEventListener("click", () => {
  input.value = "";
  updateInputCounts();
  errorMessage.hidden = true;
  resultsSection.hidden = true;
  input.focus();
});
$("#example-list").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-text]");
  if (!button) return;
  input.value = button.dataset.text;
  updateInputCounts();
  input.focus();
});
$("#batch-analyze-button").addEventListener("click", analyzeBatch);
$("#csv-file").addEventListener("change", (event) => {
  $("#csv-file-name").textContent = event.target.files[0]?.name || "No file selected";
  if (event.target.files[0]) $("#batch-input").value = "";
});
$("#batch-input").addEventListener("input", () => {
  if ($("#batch-input").value.trim()) $("#csv-file").value = "";
  $("#csv-file-name").textContent = $("#csv-file").files[0]?.name || "No file selected";
});
$("#download-csv").addEventListener("click", () => {
  if (!lastBatchRows.length) return;
  const form = document.createElement("form");
  form.method = "POST";
  form.action = "/api/download/csv";
  form.hidden = true;
  const rows = document.createElement("input");
  rows.type = "hidden";
  rows.name = "rows";
  rows.value = JSON.stringify(lastBatchRows);
  form.append(rows);
  document.body.append(form);
  form.submit();
  form.remove();
});

updateInputCounts();
