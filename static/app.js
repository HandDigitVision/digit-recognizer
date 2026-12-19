const modelSelect = document.querySelector("#model-select");
const resultsElement = document.querySelector("#results");
const inferenceStatus = document.querySelector("#inference-status");
const serviceIndicator = document.querySelector("#service-indicator");
const serviceStatus = document.querySelector("#service-status");
const modelDetails = document.querySelector("#model-details");
const fileInput = document.querySelector("#image-file");
const uploadZone = document.querySelector("#upload-zone");
const imageStatus = document.querySelector("#image-status");
const canvas = document.querySelector("#digit-canvas");
const context = canvas.getContext("2d");
let selectedFile = null;
let drawing = false;
let hasInk = false;
let modelMetadata = [];

function clearCanvas() {
  context.fillStyle = "#ffffff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  hasInk = false;
}

clearCanvas();
context.lineCap = "round";
context.lineJoin = "round";
context.strokeStyle = "#17243b";
context.lineWidth = 40;

function pointFromEvent(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left) * canvas.width / rect.width,
    y: (event.clientY - rect.top) * canvas.height / rect.height,
  };
}

canvas.addEventListener("pointerdown", (event) => {
  selectedFile = null;
  imageStatus.textContent = "";
  drawing = true;
  canvas.setPointerCapture(event.pointerId);
  const point = pointFromEvent(event);
  context.beginPath();
  context.moveTo(point.x, point.y);
  context.lineTo(point.x + 0.1, point.y + 0.1);
  context.stroke();
  hasInk = true;
});

canvas.addEventListener("pointermove", (event) => {
  if (!drawing) return;
  const point = pointFromEvent(event);
  context.lineTo(point.x, point.y);
  context.stroke();
});

canvas.addEventListener("pointerup", () => { drawing = false; });
canvas.addEventListener("pointercancel", () => { drawing = false; });

document.querySelector("#clear-button").addEventListener("click", () => {
  selectedFile = null;
  fileInput.value = "";
  imageStatus.textContent = "";
  clearCanvas();
  resultsElement.innerHTML = '<div class="report-empty"><span class="report-empty-index">READY / 00</span><p>Your prediction report will appear here after inference.</p></div>';
  inferenceStatus.textContent = "Awaiting sample";
});

function useImage(file) {
  if (!file) return;
  if (!["image/png", "image/jpeg"].includes(file.type)) {
    imageStatus.textContent = "Unsupported file. Choose a PNG or JPG image.";
    return;
  }
  selectedFile = file;
  fileInput.value = "";
  imageStatus.textContent = `Loaded sample: ${file.name}`;
  const preview = new Image();
  const previewUrl = URL.createObjectURL(file);
  preview.onload = () => {
    clearCanvas();
    const scale = Math.min(canvas.width / preview.width, canvas.height / preview.height);
    const width = preview.width * scale;
    const height = preview.height * scale;
    context.drawImage(preview, (canvas.width - width) / 2, (canvas.height - height) / 2, width, height);
    hasInk = true;
    URL.revokeObjectURL(previewUrl);
  };
  preview.onerror = () => {
    URL.revokeObjectURL(previewUrl);
    imageStatus.textContent = "Could not preview this image.";
  };
  preview.src = previewUrl;
}

fileInput.addEventListener("change", (event) => useImage(event.target.files[0]));
uploadZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  uploadZone.classList.add("is-dragging");
});
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("is-dragging"));
uploadZone.addEventListener("drop", (event) => {
  event.preventDefault();
  uploadZone.classList.remove("is-dragging");
  useImage(event.dataTransfer.files[0]);
});

function probabilityMarkup(probabilities, predictedClass) {
  return `<div class="distribution-title"><span>Class probability</span><span>0–9 / percent</span></div>
    <div class="probability-list">${probabilities.map((probability, digit) => {
      const percent = probability * 100;
      return `<div class="probability-cell${digit === predictedClass ? " is-predicted" : ""}">
        <div class="probability-meta"><span class="probability-digit">${digit}</span><span class="probability-value">${percent.toFixed(1)}%</span></div>
        <div class="probability-track"><div class="probability-fill" style="width:${percent.toFixed(2)}%"></div></div>
      </div>`;
    }).join("")}</div>`;
}

function renderResults(results) {
  const bestConfidence = Math.max(...results.filter((result) => !result.error).map((result) => result.confidence));
  resultsElement.innerHTML = results.map((result) => {
    if (result.error) {
      return `<article class="inference-report"><div class="inference-model">${result.name}</div><p class="error-message">${result.error}</p></article>`;
    }
    const isBest = result.confidence === bestConfidence;
    return `<article class="inference-report${isBest ? " is-best" : ""}">
      <div class="inference-topline">
        <span class="inference-model">${result.name}</span>
        ${isBest && results.length > 1 ? '<span class="result-badge">Highest confidence</span>' : ""}
      </div>
      <div class="measurement">
        <div class="digit-measure">
          <span class="predicted-digit">${result.prediction}</span>
          <span class="digit-caption">PREDICTED<br>DIGIT</span>
        </div>
        <div class="measurement-data">
          <div>
            <span class="metric-label">Confidence</span>
            <span class="metric-value">${(result.confidence * 100).toFixed(2)}%</span>
            <span class="confidence-track"><span class="confidence-fill" style="display:block;width:${(result.confidence * 100).toFixed(2)}%;height:100%"></span></span>
          </div>
          <div>
            <span class="metric-label">Inference time</span>
            <span class="metric-value">${result.inference_ms.toFixed(2)}<small> ms</small></span>
          </div>
        </div>
      </div>
      ${probabilityMarkup(result.probabilities, result.prediction)}
    </article>`;
  }).join("");
}

document.querySelector("#predict-button").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  if (!selectedFile && !hasInk) {
    inferenceStatus.textContent = "No input sample";
    return;
  }
  const file = selectedFile || await new Promise((resolve) => canvas.toBlob((blob) => {
    if (!blob) {
      resolve(null);
      return;
    }
    resolve(new File([blob], "canvas.png", { type: "image/png" }));
  }, "image/png"));
  if (!file) {
    inferenceStatus.textContent = "Could not read sample";
    return;
  }
  const form = new FormData();
  form.append("image", file);
  form.append("model", modelSelect.value);
  button.disabled = true;
  inferenceStatus.textContent = "Running inference";
  resultsElement.innerHTML = '<div class="report-empty"><span class="report-empty-index">PROCESSING / …</span><p>Evaluating the selected model checkpoint.</p></div>';
  try {
    const response = await fetch("/api/predict", { method: "POST", body: form });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "Inference failed");
    renderResults(payload.results);
    inferenceStatus.textContent = `${payload.results.length} model${payload.results.length === 1 ? "" : "s"} evaluated`;
  } catch (error) {
    resultsElement.innerHTML = `<p class="error-message">${error.message}</p>`;
    inferenceStatus.textContent = "Inference failed";
  } finally {
    button.disabled = false;
  }
});

function formatMetric(value, type) {
  if (value === null || value === undefined) return "—";
  if (type === "percent") return `${(value * 100).toFixed(2)}%`;
  if (type === "seconds") return `${Number(value).toFixed(1)} s`;
  if (type === "megabytes") return `${Number(value).toFixed(2)} MB`;
  if (type === "millions") return `${Number(value).toFixed(3)} M`;
  return `${Number(value).toFixed(2)} ms`;
}

function updateModelDetails() {
  if (modelSelect.value === "all") {
    const availableCount = modelMetadata.filter((model) => model.available).length;
    modelDetails.textContent = `${availableCount} trained checkpoints · 32 × 32 RGB input`;
    return;
  }
  const model = modelMetadata.find((item) => item.id === modelSelect.value);
  if (!model) return;
  const details = [];
  if (model.metrics.params_million !== null) details.push(`${model.metrics.params_million.toFixed(3)} M parameters`);
  if (model.metrics.model_size_mb !== null) details.push(`${model.metrics.model_size_mb.toFixed(2)} MB`);
  details.push(model.available ? "checkpoint ready" : "checkpoint unavailable");
  modelDetails.textContent = details.join(" · ");
}

modelSelect.addEventListener("change", updateModelDetails);

function renderMetrics(models) {
  const cells = [
    ["overall_accuracy", "percent"],
    ["nmnist_accuracy", "percent"],
    ["svhn_accuracy", "percent"],
    ["precision_macro", "percent"],
    ["recall_macro", "percent"],
    ["macro_f1", "percent"],
    ["training_time_sec", "seconds"],
    ["inference_time_ms", "ms"],
    ["model_size_mb", "megabytes"],
    ["params_million", "millions"],
  ];
  document.querySelector("#metrics-body").innerHTML = models.map((model) =>
    `<tr><td>${model.name}</td>${cells.map(([key, type]) =>
      `<td>${formatMetric(model.metrics[key], type)}</td>`).join("")}</tr>`
  ).join("");

  const confusionSelect = document.querySelector("#confusion-select");
  confusionSelect.innerHTML = models.map((model) => `<option value="${model.id}">${model.name}</option>`).join("");
  const firstConfusionModel = models.find((model) => model.confusion_matrix_url || Object.keys(model.confusion_matrices || {}).length > 0);
  if (firstConfusionModel) confusionSelect.value = firstConfusionModel.id;
  confusionSelect.addEventListener("change", () => renderConfusion(models, confusionSelect.value));
  document.querySelector("#confusion-domain").addEventListener("change", (event) =>
    renderConfusion(models, confusionSelect.value, event.currentTarget.value)
  );
  renderConfusion(models, confusionSelect.value);

  const reportSelect = document.querySelector("#report-select");
  reportSelect.innerHTML = models.map((model) => `<option value="${model.id}">${model.name}</option>`).join("");
  const firstReportModel = models.find((model) => model.per_class_metrics && model.per_class_metrics.length > 0);
  if (firstReportModel) reportSelect.value = firstReportModel.id;
  reportSelect.addEventListener("change", () => renderClassReport(models, reportSelect.value));
  renderClassReport(models, reportSelect.value);
  renderTradeoffChart(models);
}

function renderClassReport(models, modelId) {
  const model = models.find((item) => item.id === modelId);
  const container = document.querySelector("#class-report");
  if (!model || !model.per_class_metrics || model.per_class_metrics.length === 0) {
    container.innerHTML = '<p class="empty-state">No per-class classification report was supplied for this model.</p>';
    return;
  }
  const rows = model.per_class_metrics.map((item) =>
    `<tr><td>${item.digit}</td><td>${item.precision.toFixed(4)}</td><td>${item.recall.toFixed(4)}</td><td>${item.f1.toFixed(4)}</td><td>${item.support.toLocaleString()}</td></tr>`
  ).join("");
  container.innerHTML = `<table><thead><tr><th>Digit</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Support</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function renderTradeoffChart(models) {
  const chart = document.querySelector("#tradeoff-chart");
  const points = models.filter((model) =>
    model.metrics.overall_accuracy !== null && model.metrics.inference_time_ms !== null
  );
  if (points.length === 0) {
    chart.innerHTML = '<p class="empty-state">No models include both overall accuracy and inference-time measurements.</p>';
    return;
  }

  const width = 760;
  const height = 265;
  const left = 64;
  const right = 724;
  const top = 23;
  const bottom = 220;
  const maximumTime = Math.max(...points.map((model) => model.metrics.inference_time_ms), 1);
  const timeCeiling = Math.ceil(maximumTime / 3) * 3 || maximumTime;
  const x = (accuracy) => left + ((accuracy - 0.8) / 0.2) * (right - left);
  const y = (time) => bottom - (time / timeCeiling) * (bottom - top);
  const fastest = Math.min(...points.map((model) => model.metrics.inference_time_ms));
  const xTicks = [0.8, 0.85, 0.9, 0.95, 1];
  const yTicks = [0, timeCeiling / 3, 2 * timeCeiling / 3, timeCeiling];
  const grid = xTicks.map((tick) =>
    `<line class="chart-grid" x1="${x(tick)}" y1="${top}" x2="${x(tick)}" y2="${bottom}"/><text class="chart-tick" x="${x(tick)}" y="${bottom + 18}" text-anchor="middle">${(tick * 100).toFixed(0)}%</text>`
  ).join("") + yTicks.map((tick) =>
    `<line class="chart-grid" x1="${left}" y1="${y(tick)}" x2="${right}" y2="${y(tick)}"/><text class="chart-tick" x="${left - 10}" y="${y(tick) + 3}" text-anchor="end">${tick.toFixed(1)}</text>`
  ).join("");
  const marks = points.map((model, index) => {
    const px = x(model.metrics.overall_accuracy);
    const py = y(model.metrics.inference_time_ms);
    const labelY = py < top + 22 ? py + 22 : py - 12 - (index % 2) * 12;
    const fastestClass = model.metrics.inference_time_ms === fastest ? " is-fastest" : "";
    const labelAnchor = px > right - 120 ? "end" : "start";
    const labelX = labelAnchor === "end" ? px - 10 : px + 9;
    return `<circle class="chart-point${fastestClass}" cx="${px}" cy="${py}" r="6"><title>${model.name}: ${(model.metrics.overall_accuracy * 100).toFixed(2)}% accuracy, ${model.metrics.inference_time_ms.toFixed(2)} ms</title></circle>
      <text class="chart-label" x="${labelX}" y="${labelY}" text-anchor="${labelAnchor}">${model.name}</text>`;
  }).join("");
  chart.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Reported overall accuracy plotted against reported inference time">
    ${grid}
    <line class="chart-axis" x1="${left}" y1="${top}" x2="${left}" y2="${bottom}"/>
    <line class="chart-axis" x1="${left}" y1="${bottom}" x2="${right}" y2="${bottom}"/>
    ${marks}
    <text class="chart-label" x="${(left + right) / 2}" y="${height - 5}" text-anchor="middle">OVERALL ACCURACY</text>
    <text class="chart-label" transform="translate(14 ${(top + bottom) / 2}) rotate(-90)" text-anchor="middle">INFERENCE TIME / MS</text>
  </svg>
  <div class="chart-legend"><span><i class="legend-dot"></i>Reported model measurements</span><span><i class="legend-dot is-fastest"></i>Lowest reported inference time</span></div>`;
}

function renderConfusion(models, modelId, requestedDomain) {
  const model = models.find((item) => item.id === modelId);
  const view = document.querySelector("#confusion-view");
  const domainSelect = document.querySelector("#confusion-domain");
  const imageUrls = model?.confusion_matrices || (model?.confusion_matrix_url ? { all: model.confusion_matrix_url } : {});
  const domains = Object.keys(imageUrls);
  const domainNames = { all: "Overall test", nmnist: "N-MNIST", svhn: "SVHN" };
  domainSelect.innerHTML = domains.map((domain) =>
    `<option value="${domain}">${domainNames[domain] || domain}</option>`
  ).join("");
  domainSelect.disabled = domains.length <= 1;
  const selectedDomain = domains.includes(requestedDomain)
    ? requestedDomain
    : domains.includes(domainSelect.value)
      ? domainSelect.value
      : domains[0];
  if (selectedDomain) domainSelect.value = selectedDomain;
  if (!model || !selectedDomain) {
    view.innerHTML = '<p class="empty-state">No confusion matrix was provided for this model.</p>';
    return;
  }
  view.innerHTML = `<img src="${imageUrls[selectedDomain]}" alt="Confusion matrix for ${model.name}, ${domainNames[selectedDomain] || selectedDomain}">`;
}

function setActiveTab(tab) {
  document.querySelectorAll(".tab").forEach((item) => item.classList.toggle("is-active", item === tab));
}

document.querySelectorAll(".tab[data-tab]").forEach((tab) => {
  tab.addEventListener("click", () => {
    setActiveTab(tab);
    const showDemo = tab.dataset.tab === "demo";
    document.body.classList.toggle("demo-view", showDemo);
    document.querySelector("#demo-panel").hidden = !showDemo;
    document.querySelector("#evaluation-panel").hidden = tab.dataset.tab !== "evaluation";
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
});

document.querySelector(".tab-link").addEventListener("click", (event) => {
  event.preventDefault();
  document.body.classList.remove("demo-view");
  setActiveTab(event.currentTarget);
  document.querySelector("#about").scrollIntoView({ behavior: "smooth", block: "start" });
});

fetch("/api/models")
  .then((response) => {
    if (!response.ok) throw new Error("Inference service is unavailable");
    return response.json();
  })
  .then(({ models }) => {
    modelMetadata = models;
    for (const model of models) {
      const option = document.createElement("option");
      option.value = model.id;
      option.textContent = model.name;
      option.disabled = !model.available;
      modelSelect.append(option);
    }
    updateModelDetails();
    renderMetrics(models);
    const availableCount = models.filter((model) => model.available).length;
    serviceIndicator.dataset.state = availableCount > 0 ? "online" : "offline";
    serviceStatus.textContent = availableCount > 0
      ? `INFERENCE SERVICE / ${availableCount} MODELS READY`
      : "INFERENCE SERVICE / NO CHECKPOINTS";
  })
  .catch((error) => {
    serviceIndicator.dataset.state = "offline";
    serviceStatus.textContent = "INFERENCE SERVICE / OFFLINE";
    inferenceStatus.textContent = error.message;
    document.querySelector("#metrics-body").innerHTML = `<tr><td colspan="11">${error.message}</td></tr>`;
    document.querySelector("#class-report").innerHTML = `<p class="error-message">${error.message}</p>`;
    document.querySelector("#tradeoff-chart").innerHTML = `<p class="error-message">${error.message}</p>`;
  });
