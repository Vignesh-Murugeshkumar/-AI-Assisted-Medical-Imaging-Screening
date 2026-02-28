// ──────────────────────────────────────────────────────────────
//  Medical Imaging Screening — Frontend JS
// ──────────────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", () => {
    const form          = document.getElementById("analysisForm");
    const dropzone      = document.getElementById("dropzone");
    const imageInput    = document.getElementById("imageInput");
    const previewCont   = document.getElementById("previewContainer");
    const imagePreview  = document.getElementById("imagePreview");
    const fileNameEl    = document.getElementById("fileName");
    const removeBtn     = document.getElementById("removeImage");
    const analyzeBtn    = document.getElementById("analyzeBtn");
    const loadingEl     = document.getElementById("loadingSection");
    const loadingStage  = document.getElementById("loadingStage");
    const errorEl       = document.getElementById("errorSection");
    const errorMsg      = document.getElementById("errorMessage");
    const resultsEl     = document.getElementById("resultsSection");
    const summaryGrid   = document.getElementById("summaryGrid");
    const reportContent = document.getElementById("reportContent");
    const downloadBtn   = document.getElementById("downloadBtn");
    const newBtn        = document.getElementById("newAnalysisBtn");

    let selectedFile    = null;
    let fullReport      = "";
    let englishReport   = "";
    let tamilReport     = "";

    // ── Drag & drop ──────────────────────────────────────────────

    dropzone.addEventListener("click", () => imageInput.click());

    dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => {
        dropzone.classList.remove("dragover");
    });
    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        if (e.dataTransfer.files.length) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    imageInput.addEventListener("change", () => {
        if (imageInput.files.length) handleFile(imageInput.files[0]);
    });

    function handleFile(file) {
        const allowed = ["image/png","image/jpeg","image/bmp","image/tiff","image/webp"];
        if (!allowed.includes(file.type) && !file.name.match(/\.(png|jpe?g|bmp|tiff?|webp)$/i)) {
            showError("Invalid file type. Use PNG, JPG, BMP, TIFF, or WEBP.");
            return;
        }
        selectedFile = file;
        const reader = new FileReader();
        reader.onload = (ev) => {
            imagePreview.src = ev.target.result;
            fileNameEl.textContent = file.name + " (" + formatSize(file.size) + ")";
            dropzone.style.display = "none";
            previewCont.style.display = "block";
        };
        reader.readAsDataURL(file);
    }

    removeBtn.addEventListener("click", () => {
        selectedFile = null;
        imageInput.value = "";
        previewCont.style.display = "none";
        dropzone.style.display = "block";
    });

    // ── Form submit ──────────────────────────────────────────────

    form.addEventListener("submit", async (e) => {
        e.preventDefault();

        if (!selectedFile) {
            showError("Please upload an image first.");
            return;
        }

        const domain = document.getElementById("domain").value;
        if (!domain) {
            showError("Please select a scan domain.");
            return;
        }

        // Build form data
        const fd = new FormData();
        fd.append("image", selectedFile);
        fd.append("domain", domain);
        fd.append("patient_id", document.getElementById("patient_id").value);
        fd.append("age", document.getElementById("age").value || "0");
        fd.append("gender", document.getElementById("gender").value);
        fd.append("conf", document.getElementById("conf").value || "0.25");
        fd.append("use_clip", document.getElementById("use_clip").checked ? "true" : "false");

        // Show loading
        hideAll();
        loadingEl.style.display = "block";
        analyzeBtn.disabled = true;

        // Animate loading stages
        const stages = [
            "Loading YOLO model...",
            "Running YOLO detection...",
            "Running CLIP explanation...",
            "Generating report...",
        ];
        let stageIdx = 0;
        const stageTimer = setInterval(() => {
            stageIdx = Math.min(stageIdx + 1, stages.length - 1);
            loadingStage.textContent = stages[stageIdx];
        }, 2000);

        try {
            const resp = await fetch("/analyze", { method: "POST", body: fd });
            const data = await resp.json();
            clearInterval(stageTimer);

            if (!resp.ok || data.error) {
                showError(data.error || "Analysis failed.");
                return;
            }

            // Parse reports
            fullReport = data.report;
            const parts = fullReport.split(/#{70,}/);
            if (parts.length >= 3) {
                englishReport = parts[0].trim();
                tamilReport   = parts[parts.length - 1].trim();
            } else {
                englishReport = fullReport;
                tamilReport   = fullReport;
            }

            // Summary cards
            const s = data.summary;
            let confClass = s.confidence >= 80 ? "high" : s.confidence >= 50 ? "medium" : "low";
            summaryGrid.innerHTML = `
                <div class="summary-card">
                    <div class="label">Domain</div>
                    <div class="value primary">${capitalize(s.domain)}</div>
                </div>
                <div class="summary-card">
                    <div class="label">Finding</div>
                    <div class="value">${s.condition}</div>
                </div>
                <div class="summary-card">
                    <div class="label">Confidence</div>
                    <div class="value ${confClass}">${s.confidence.toFixed(1)}%</div>
                </div>
                <div class="summary-card">
                    <div class="label">Modality</div>
                    <div class="value">${s.modality}</div>
                </div>
                ${s.clip_used && data.clip ? `
                <div class="summary-card">
                    <div class="label">CLIP Verification</div>
                    <div class="value primary">${data.clip.verification.toFixed(1)}%</div>
                </div>
                <div class="summary-card">
                    <div class="label">Abnormality Score</div>
                    <div class="value ${data.clip.abnormal_score >= 60 ? 'high' : 'medium'}">${data.clip.abnormal_score.toFixed(1)}%</div>
                </div>` : ""}
            `;

            // Show report
            reportContent.textContent = fullReport;
            downloadBtn.href = "/download/" + encodeURIComponent(data.report_filename);

            hideAll();
            resultsEl.style.display = "block";

        } catch (err) {
            clearInterval(stageTimer);
            showError("Network error: " + err.message);
        } finally {
            analyzeBtn.disabled = false;
        }
    });

    // ── Tabs ─────────────────────────────────────────────────────

    document.querySelectorAll(".tab").forEach(tab => {
        tab.addEventListener("click", () => {
            document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
            tab.classList.add("active");
            const which = tab.dataset.tab;
            if (which === "english") reportContent.textContent = englishReport;
            else if (which === "tamil") reportContent.textContent = tamilReport;
            else reportContent.textContent = fullReport;
        });
    });

    // ── New analysis ─────────────────────────────────────────────

    newBtn.addEventListener("click", () => {
        hideAll();
        resultsEl.style.display = "none";
        form.reset();
        selectedFile = null;
        imageInput.value = "";
        previewCont.style.display = "none";
        dropzone.style.display = "block";
        window.scrollTo({ top: 0, behavior: "smooth" });
    });

    // ── Helpers ──────────────────────────────────────────────────

    function hideAll() {
        loadingEl.style.display = "none";
        errorEl.style.display   = "none";
        resultsEl.style.display = "none";
    }

    function showError(msg) {
        hideAll();
        errorMsg.textContent = msg;
        errorEl.style.display = "block";
        analyzeBtn.disabled = false;
    }

    function formatSize(bytes) {
        if (bytes < 1024) return bytes + " B";
        if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
        return (bytes / 1048576).toFixed(1) + " MB";
    }

    function capitalize(s) {
        return s.charAt(0).toUpperCase() + s.slice(1);
    }
});
