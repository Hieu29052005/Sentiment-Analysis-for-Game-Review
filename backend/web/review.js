const form = document.getElementById("review-form");
const review = document.getElementById("review");
const model = document.getElementById("model");
const language = document.getElementById("language");
const translation = document.getElementById("translation");
const translatedText = document.getElementById("translated-text");
const normalization = document.getElementById("normalization");
const normalizedText = document.getElementById("normalized-text");
const originalNote = document.getElementById("original-note");
const gemmaTerms = document.getElementById("gemma-terms");
const tokenHelper = document.getElementById("token-helper");
const resultModel = document.getElementById("result-model");
const analyze = document.getElementById("analyze");
const sample = document.getElementById("sample");
const alert = document.getElementById("review-error");
const emptyResult = document.getElementById("result-empty");
const result = document.getElementById("result-content");
const resultLabel = document.getElementById("result-label");
const announcement = document.getElementById("result-announcement");
const labels = { positive: "Tích cực", mixed: "Trái chiều", negative: "Tiêu cực" };
const formatScore = new Intl.NumberFormat("vi", {
  style: "percent",
  maximumFractionDigits: 2,
});
const example = "I loved the gameplay and would recommend this game.";
const exampleVi = "Tôi rất thích trò chơi này. Đồ họa đẹp và lối chơi rất thú vị.";
const idleMessage = emptyResult.textContent.trim();
const requestTimeoutMs = 40_000;
const maxWaitMs = 180_000;

function resetResult() {
  translation.hidden = true;
  originalNote.hidden = true;
  translatedText.textContent = "";
  normalizedText.textContent = "";
  normalization.hidden = true;
  result.hidden = true;
  emptyResult.hidden = false;
  emptyResult.textContent = idleMessage;
  alert.textContent = "";
  announcement.textContent = "";
  review.removeAttribute("aria-invalid");
}

function showError(message, invalidReview = false) {
  alert.textContent = message;
  if (invalidReview) {
    review.setAttribute("aria-invalid", "true");
    review.focus();
  }
}

function displayPrediction(prediction, requestedModel) {
  const key = prediction?.label;
  const scores = prediction?.scores;
  const sentiments = Object.keys(labels);
  if (prediction?.model !== requestedModel || !Object.hasOwn(labels, key) || !sentiments.every((sentiment) => {
    const score = scores?.[sentiment];
    return Number.isFinite(score) && score >= 0 && score <= 1;
  })) {
    throw new Error("Invalid prediction response");
  }

  const translated = prediction.source_language === "vi";
  const normalized = prediction.normalized_text || "";
  normalizedText.textContent = normalized;
  normalization.hidden = !translated || !normalized ||
    normalized.replace(/\s+/g, " ") === review.value.trim().replace(/\s+/g, " ");
  translatedText.textContent = prediction.translated_text || "";
  translation.hidden = !translated;
  originalNote.hidden = translated || language.value !== "auto";
  resultLabel.textContent = labels[key];
  resultLabel.dataset.sentiment = key;
  for (const sentiment of sentiments) {
    document.getElementById(`score-${sentiment}`).textContent = formatScore.format(scores[sentiment]);
    document.getElementById(`bar-${sentiment}`).value = scores[sentiment];
  }

  emptyResult.hidden = true;
  result.hidden = false;
  announcement.textContent = `Kết quả: ${labels[key]}, điểm ${formatScore.format(scores[key])}.`;
}

function showWaiting(message) {
  if (emptyResult.textContent !== message) {
    emptyResult.textContent = message;
    announcement.textContent = message;
  }
}

async function requestPrediction(text, requestedModel) {
  const body = JSON.stringify({ text, model: requestedModel, language: language.value });
  const deadline = performance.now() + maxWaitMs;
  let backoffMs = 1_000;

  while (performance.now() < deadline) {
    const remainingMs = Math.max(1, Math.ceil(deadline - performance.now()));
    let message = "Đang kết nối lại với máy chủ. Demo sẽ tự thử lại.";
    let retryMs = backoffMs;
    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body,
        signal: AbortSignal.timeout(Math.min(requestTimeoutMs, remainingMs)),
      });
      // A gateway error can contain plain text or HTML instead of JSON.
      const payload = await response.json().catch(() => null);
      const code = payload?.detail?.code;
      if (["model_unavailable", "translation_unavailable"].includes(code) || ![429, 502, 503, 504].includes(response.status)) {
        return { response, payload };
      }
      if (code === "model_loading") {
        message = `Đang nạp ${resultModel.textContent}. Review sẽ được phân tích khi mô hình sẵn sàng.`;
        retryMs = 4_000;
      } else if (response.status === 429 || response.status === 503) {
        message = "Máy chủ đang bận. Demo sẽ tự thử lại.";
      }
      const retryAfter = Number(response.headers.get("Retry-After"));
      if (retryAfter > 0) retryMs = retryAfter * 1_000;
    } catch (error) {
      if (error.name !== "TimeoutError" && error.name !== "TypeError") throw error;
    }

    showWaiting(message);
    const delay = retryMs + Math.random() * 500;
    if (performance.now() + delay >= deadline) break;
    await new Promise((resolve) => setTimeout(resolve, delay));
    backoffMs = Math.min(backoffMs * 2, 8_000);
  }
  throw new Error("Prediction wait limit exceeded");
}

review.addEventListener("input", resetResult);
language.addEventListener("change", () => {
  review.placeholder = "Ví dụ: " + (language.value === "en" ? example : exampleVi);
  resetResult();
});
model.addEventListener("change", () => {
  const option = model.selectedOptions[0];
  tokenHelper.textContent = `Bản tiếng Anh tối đa ${option.dataset.limit} ${option.dataset.unit}`;
  resultModel.textContent = option.label;
  gemmaTerms.hidden = option.value !== "xgboost";
  resetResult();
});
sample.addEventListener("click", () => {
  review.value = language.value === "en" ? example : exampleVi;
  resetResult();
  review.focus();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (analyze.disabled) return;

  resetResult();
  const text = review.value.trim();
  if (!text) {
    showError("Nhập review bằng tiếng Việt hoặc tiếng Anh.", true);
    return;
  }

  analyze.disabled = true;
  sample.disabled = true;
  model.disabled = true;
  language.disabled = true;
  review.readOnly = true;
  form.setAttribute("aria-busy", "true");
  emptyResult.textContent = "Đang phân tích review…";
  announcement.textContent = "Đang phân tích review.";
  const requestedModel = model.value;
  const unit = model.selectedOptions[0].dataset.unit;

  try {
    const { response, payload } = await requestPrediction(text, requestedModel);
    if (response.ok) {
      displayPrediction(payload, requestedModel);
      return;
    }

    resetResult();
    if (response.status === 413 && payload?.detail?.code === "request_too_large") {
      const maxKiB = payload.detail.max_bytes / 1024;
      showError(`Dữ liệu gửi đi vượt giới hạn ${maxKiB} KiB. Hãy rút ngắn review rồi thử lại.`, true);
    } else if (response.status === 422 && payload?.detail?.code === "review_too_long") {
      const { tokens, max_tokens: maxTokens } = payload.detail;
      const source = payload.detail.translated ? "Bản dịch tiếng Anh" : "Review";
      showError(`${source} có ${tokens} ${unit}, vượt giới hạn ${maxTokens}. Hãy rút ngắn review rồi thử lại.`, true);
    } else if (response.status === 422 && payload?.detail?.code === "translation_too_long") {
      showError(`Review tiếng Việt vượt giới hạn ${payload.detail.max_tokens} token của bộ dịch. Hãy rút ngắn rồi thử lại.`, true);
    } else if (response.status === 503 && payload?.detail?.code === "translation_unavailable") {
      showError("Chưa dịch được review. Hãy thử lại hoặc nhập bản tiếng Anh.");
    } else if (response.status === 422 && payload?.detail?.code === "empty_review") {
      showError("Nhập review bằng tiếng Việt hoặc tiếng Anh.", true);
    } else if (response.status === 503 && payload?.detail?.code === "model_unavailable") {
      showError("Mô hình này hiện chưa sẵn sàng. Bạn có thể chọn mô hình khác.");
    } else {
      showError("Chưa nhận được kết quả. Review đã được giữ để bạn thử lại.");
    }
  } catch {
    resetResult();
    showError("Chưa nhận được kết quả. Review đã được giữ để bạn thử lại.");
  } finally {
    form.removeAttribute("aria-busy");
    analyze.disabled = false;
    sample.disabled = false;
    model.disabled = false;
    language.disabled = false;
    review.readOnly = false;
  }
});
