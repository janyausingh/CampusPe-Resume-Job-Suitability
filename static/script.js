(() => {
  "use strict";

  const MAX_PDF_BYTES = 5 * 1024 * 1024;
  const $ = (id) => document.getElementById(id);

  const form = $("eval-form");
  const submitBtn = $("submit-btn");
  const submitLabel = $("submit-label");
  const errorBox = $("form-error");
  const resumeText = $("resume-text");
  const jobText = $("job-description");
  const fileInput = $("resume-pdf");
  const dropzone = $("dropzone");
  const dzTitle = $("dz-title");
  const dzHint = $("dz-hint");
  const tabs = document.querySelectorAll(".tab");

  let mode = "pdf";

  /* ---------- Tabs ---------- */
  function setMode(next) {
    mode = next;
    tabs.forEach((tab) => {
      const active = tab.dataset.mode === next;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
    });
    $("pane-pdf").hidden = next !== "pdf";
    $("pane-text").hidden = next !== "text";
    hideError();
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => setMode(tab.dataset.mode));
    tab.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const target = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      setMode(target.dataset.mode);
      target.focus();
    });
  });

  /* ---------- File selection ---------- */
  function showFile() {
    const file = fileInput.files[0];
    dropzone.classList.toggle("has-file", Boolean(file));
    if (file) {
      dzTitle.textContent = file.name;
      dzHint.textContent = `${Math.max(1, Math.round(file.size / 1024))} KB. Select to choose a different file`;
    } else {
      dzTitle.textContent = "Choose a PDF or drop it here";
      dzHint.textContent = "Text-based PDF, up to 5 MB";
    }
  }
  fileInput.addEventListener("change", () => { showFile(); hideError(); });
  ["dragenter", "dragover"].forEach((ev) =>
    dropzone.addEventListener(ev, () => dropzone.classList.add("is-over")));
  ["dragleave", "drop"].forEach((ev) =>
    dropzone.addEventListener(ev, () => dropzone.classList.remove("is-over")));

  /* ---------- Counters ---------- */
  const fmt = new Intl.NumberFormat();
  resumeText.addEventListener("input", () => { $("resume-count").textContent = fmt.format(resumeText.value.length); });
  jobText.addEventListener("input", () => { $("job-count").textContent = fmt.format(jobText.value.length); });

  /* ---------- Errors / loading ---------- */
  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.hidden = false;
  }
  function hideError() {
    errorBox.hidden = true;
    errorBox.textContent = "";
  }
  function setLoading(on) {
    submitBtn.disabled = on;
    submitBtn.classList.toggle("is-loading", on);
    submitLabel.textContent = on ? "Evaluating…" : "Evaluate Resume";
  }

  /* ---------- Client-side validation (the server validates again) ---------- */
  function validate() {
    if (mode === "pdf") {
      const file = fileInput.files[0];
      if (!file) return "Choose a resume PDF to upload, or switch to Enter text.";
      if (!/\.pdf$/i.test(file.name)) return "The uploaded file must be a PDF (.pdf).";
      if (file.size > MAX_PDF_BYTES) return "The PDF is larger than 5 MB. Upload a smaller file.";
    } else if (!resumeText.value.trim()) {
      return "Enter the resume text, or switch to Upload PDF.";
    }
    if (!jobText.value.trim()) return "Enter the job description.";
    return null;
  }

  /* ---------- Rendering ---------- */
  function isEmpty(v) {
    return v === null || v === undefined || v === "" ||
      (Array.isArray(v) && v.length === 0) ||
      (typeof v === "object" && !Array.isArray(v) && Object.keys(v).length === 0);
  }

  function labelize(key) {
    const s = String(key).replace(/_/g, " ");
    return s.charAt(0).toUpperCase() + s.slice(1);
  }

  // Renders strings, arrays and objects safely using textContent only.
  function fillValue(el, value) {
    el.replaceChildren();
    if (isEmpty(value)) {
      const p = document.createElement("p");
      p.className = "na";
      p.textContent = "Not provided by the prediction function.";
      el.appendChild(p);
    } else if (Array.isArray(value)) {
      const ul = document.createElement("ul");
      value.forEach((item) => {
        const li = document.createElement("li");
        li.textContent = typeof item === "object" ? JSON.stringify(item) : String(item);
        ul.appendChild(li);
      });
      el.appendChild(ul);
    } else if (typeof value === "object") {
      const dl = document.createElement("dl");
      Object.entries(value).forEach(([k, v]) => {
        const dt = document.createElement("dt");
        const dd = document.createElement("dd");
        dt.textContent = labelize(k);
        dd.textContent = typeof v === "object" && v !== null ? JSON.stringify(v) : String(v);
        dl.append(dt, dd);
      });
      el.appendChild(dl);
    } else {
      String(value).split(/\n{2,}/).forEach((para) => {
        const p = document.createElement("p");
        p.textContent = para;
        el.appendChild(p);
      });
    }
  }

  function fillChips(listEl, countEl, skills, emptyText) {
    listEl.replaceChildren();
    countEl.textContent = skills.length;
    if (!skills.length) {
      const li = document.createElement("li");
      li.className = "none";
      li.textContent = emptyText;
      listEl.appendChild(li);
      return;
    }
    skills.forEach((skill) => {
      const li = document.createElement("li");
      li.textContent = String(skill);
      listEl.appendChild(li);
    });
  }

  // Colours the score card from the category text returned by your function.
  function toneFor(category) {
    const c = (category || "").toLowerCase();
    if (c.includes("partial")) return "tone-warn";
    if (c.includes("unsuit") || c.includes("not suit")) return "tone-bad";
    if (c.includes("suit")) return "tone-good";
    return "";
  }

  function render(result) {
    const card = document.querySelector(".score-card");
    card.classList.remove("tone-good", "tone-warn", "tone-bad");
    const tone = toneFor(result.category);
    if (tone) card.classList.add(tone);

    $("score-number").textContent = Number.isInteger(result.score) ? result.score : result.score.toFixed(1);
    $("category").textContent = result.category || "Category not provided";

    const fill = $("dial-fill");
    fill.style.strokeDashoffset = "100";
    requestAnimationFrame(() => requestAnimationFrame(() => {
      fill.style.strokeDashoffset = String(100 - result.score);
    }));

    fillChips($("matched-skills"), $("matched-count"), result.matched_skills, "No matched skills detected");
    fillChips($("missing-skills"), $("missing-count"), result.missing_skills, "No missing skills detected");
    fillValue($("experience"), result.experience);
    fillValue($("qualification"), result.qualification);
    fillValue($("explanation"), result.explanation);

    $("empty-state").hidden = true;
    $("result-body").hidden = false;
    if (window.matchMedia("(max-width: 900px)").matches) {
      $("results-title").scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  /* ---------- Submit ---------- */
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();

    const problem = validate();
    if (problem) { showError(problem); return; }

    const data = new FormData();
    data.append("input_mode", mode);
    data.append("job_description", jobText.value);
    if (mode === "pdf") data.append("resume_pdf", fileInput.files[0]);
    else data.append("resume_text", resumeText.value);

    setLoading(true);
    try {
      const res = await fetch("/api/evaluate", { method: "POST", body: data });
      let payload = null;
      try { payload = await res.json(); } catch (_) { /* non-JSON response */ }
      if (!res.ok || !payload || !payload.ok) {
        showError((payload && payload.error) || `The server returned an error (${res.status}).`);
        return;
      }
      render(payload.result);
    } catch (_) {
      showError("Could not reach the server. Check that the Flask app is still running.");
    } finally {
      setLoading(false);
    }
  });

  /* ---------- Clear ---------- */
  $("clear-btn").addEventListener("click", () => {
    form.reset();
    fileInput.value = "";
    showFile();
    $("resume-count").textContent = "0";
    $("job-count").textContent = "0";
    hideError();
    $("result-body").hidden = true;
    $("empty-state").hidden = false;
    setMode("pdf");
  });

  /* ---------- Setup status banner ---------- */
  fetch("/api/health")
    .then((r) => r.json())
    .then((h) => {
      if (h.ready) return;
      const banner = $("system-status");
      banner.textContent = `Setup incomplete: ${h.message}`;
      banner.classList.add("is-warn");
      banner.hidden = false;
    })
    .catch(() => { /* the evaluate request will report connection problems */ });
})();
