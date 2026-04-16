/**
 * Spendenbescheinigung Prüftool — Frontend Logic
 * Multi-file upload: all files treated as ONE Bescheinigung.
 */

(function () {
    'use strict';

    const uploadZone     = document.getElementById('upload-zone');
    const fileInput      = document.getElementById('file-input');
    const fileList       = document.getElementById('file-list');
    const analyzeBtn     = document.getElementById('analyze-btn');
    const uploadSection  = document.getElementById('upload-section');
    const loadingSection = document.getElementById('loading-section');
    const loadingInfo    = document.getElementById('loading-info');
    const resultsSection = document.getElementById('results-section');
    const resultsSummary = document.getElementById('results-summary');
    const resultsContainer = document.getElementById('results-container');
    const newAnalysisBtn = document.getElementById('new-analysis-btn');

    let selectedFiles = [];

    // -----------------------------------------------------------------------
    // Upload handling
    // -----------------------------------------------------------------------

    uploadZone.addEventListener('click', () => fileInput.click());

    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('dragover');
    });

    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('dragover');
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('dragover');
        addFiles(e.dataTransfer.files);
    });

    fileInput.addEventListener('change', () => {
        addFiles(fileInput.files);
        fileInput.value = '';
    });

    newAnalysisBtn.addEventListener('click', resetUI);

    analyzeBtn.addEventListener('click', () => {
        if (selectedFiles.length > 0) startAnalysis();
    });

    function addFiles(fileListObj) {
        for (const file of fileListObj) {
            const ext = file.name.split('.').pop().toLowerCase();
            if (!['jpg', 'jpeg', 'png', 'pdf'].includes(ext)) continue;
            if (selectedFiles.some(f => f.name === file.name && f.size === file.size)) continue;
            selectedFiles.push(file);
        }
        renderFileList();
    }

    function removeFile(index) {
        selectedFiles.splice(index, 1);
        renderFileList();
    }

    function renderFileList() {
        fileList.innerHTML = '';
        if (selectedFiles.length === 0) {
            fileList.classList.add('hidden');
            analyzeBtn.classList.add('hidden');
            return;
        }
        fileList.classList.remove('hidden');
        analyzeBtn.classList.remove('hidden');

        selectedFiles.forEach((file, idx) => {
            const item = document.createElement('div');
            item.className = 'file-list-item';
            item.innerHTML = `
                <span class="file-list-name">${escapeHtml(file.name)}</span>
                <span class="file-list-size">${formatSize(file.size)}</span>
                <button class="btn-remove" title="Entfernen">&times;</button>`;
            item.querySelector('.btn-remove').addEventListener('click', () => removeFile(idx));
            fileList.appendChild(item);
        });

        analyzeBtn.textContent = selectedFiles.length === 1
            ? 'Analyse starten'
            : `${selectedFiles.length} Seiten analysieren`;
    }

    function resetUI() {
        selectedFiles = [];
        fileInput.value = '';
        fileList.innerHTML = '';
        fileList.classList.add('hidden');
        analyzeBtn.classList.add('hidden');
        resultsSection.classList.add('hidden');
        loadingSection.classList.add('hidden');
        uploadSection.classList.remove('hidden');
        resultsContainer.innerHTML = '';
        resultsSummary.innerHTML = '';
        document.querySelectorAll('.loading-step').forEach(s => {
            s.classList.remove('active', 'done');
        });
    }

    // -----------------------------------------------------------------------
    // Analysis
    // -----------------------------------------------------------------------

    async function startAnalysis() {
        uploadSection.classList.add('hidden');
        loadingSection.classList.remove('hidden');
        resultsSection.classList.add('hidden');

        loadingInfo.textContent = selectedFiles.length === 1
            ? '1 Seite wird verarbeitet...'
            : `${selectedFiles.length} Seiten werden verarbeitet...`;

        const steps = ['step-ocr', 'step-classify', 'step-extract', 'step-validate'];
        let currentStep = 0;

        function advanceStep() {
            if (currentStep > 0) {
                document.getElementById(steps[currentStep - 1]).classList.remove('active');
                document.getElementById(steps[currentStep - 1]).classList.add('done');
            }
            if (currentStep < steps.length) {
                document.getElementById(steps[currentStep]).classList.add('active');
                currentStep++;
            }
        }

        advanceStep();
        const stepTimer = setInterval(() => {
            if (currentStep < steps.length) advanceStep();
        }, 3000);

        try {
            const formData = new FormData();
            selectedFiles.forEach(f => formData.append('files', f));

            const response = await fetch('/api/upload', {
                method: 'POST',
                body: formData,
            });

            clearInterval(stepTimer);
            steps.forEach(id => {
                document.getElementById(id).classList.remove('active');
                document.getElementById(id).classList.add('done');
            });

            if (!response.ok) {
                const err = await response.json();
                alert(err.error || err.detail || 'Fehler bei der Analyse.');
                resetUI();
                return;
            }

            const data = await response.json();

            setTimeout(() => {
                loadingSection.classList.add('hidden');
                renderResult(data);
                resultsSection.classList.remove('hidden');
            }, 500);

        } catch (err) {
            clearInterval(stepTimer);
            alert('Verbindungsfehler: ' + err.message);
            resetUI();
        }
    }

    // -----------------------------------------------------------------------
    // Render combined result
    // -----------------------------------------------------------------------

    function renderResult(data) {
        resultsContainer.innerHTML = '';
        resultsSummary.innerHTML = '';

        const c = data.classification;
        const pct = Math.round(data.completeness_score * 100);
        const pageCount = data.page_count || 1;
        const statusLabel = data.status === 'green' ? 'Vollständig'
            : data.status === 'yellow' ? 'Teilweise vollständig' : 'Unvollständig';
        const statusClass = data.status;

        // Summary bar
        resultsSummary.innerHTML = `
            <div class="summary-left">
                <span class="summary-count">${pageCount} Seite${pageCount !== 1 ? 'n' : ''} geprüft</span>
                <span class="summary-files">${(data.filenames || []).map(escapeHtml).join(', ')}</span>
            </div>
            <span class="summary-badge ${statusClass}">${statusLabel} (${pct}%)</span>`;

        // Classification + Completeness row
        const circumference = 2 * Math.PI * 52;
        const offset = circumference * (1 - data.completeness_score);
        const gaugeClass = data.status === 'yellow' ? 'yellow' : data.status === 'red' ? 'red' : '';

        let html = `
        <div class="result-row">
            <div class="result-card classification-card">
                <div class="card-header"><h2>Klassifikation</h2>
                    <span class="confidence-badge">Konfidenz: ${Math.round(c.confidence * 100)}%</span></div>
                <div class="classification-body">
                    <div class="anlage-badge">Anlage<br><span style="font-size:2.4rem">${c.anlage_number}</span></div>
                    <div class="classification-details">
                        <p class="form-title">${escapeHtml(c.title)}</p>
                        <p class="entity-type">${escapeHtml(c.entity_type)}</p>
                    </div>
                </div>
            </div>
            <div class="result-card completeness-card">
                <div class="card-header"><h2>Vollständigkeit</h2></div>
                <div class="completeness-body">
                    <div class="completeness-gauge">
                        <div class="gauge-circle">
                            <svg viewBox="0 0 120 120">
                                <circle class="gauge-bg" cx="60" cy="60" r="52" />
                                <circle class="gauge-fill gauge-fill-dynamic ${gaugeClass}" cx="60" cy="60" r="52"
                                    data-offset="${offset}" style="stroke-dashoffset:${circumference}" />
                            </svg>
                            <div class="gauge-text">${pct}%</div>
                        </div>
                    </div>
                    <div class="completeness-stats">
                        <div class="stat">
                            <span class="stat-value">${data.mandatory_found}</span>
                            <span class="stat-label">Gefunden</span>
                        </div>
                        <div class="stat-divider"></div>
                        <div class="stat">
                            <span class="stat-value">${data.mandatory_total}</span>
                            <span class="stat-label">Pflichtfelder</span>
                        </div>
                    </div>
                </div>
            </div>
        </div>`;

        // Warnings
        if (data.warnings && data.warnings.length > 0) {
            html += `<div class="result-card warnings-card"><div class="card-header"><h2>Hinweise</h2></div><div class="warnings-list">`;
            data.warnings.forEach(w => {
                const isError = w.includes('fehlt');
                html += `<div class="warning-item ${isError ? 'error' : 'warn'}">
                    <span class="warning-icon">${isError ? '!' : '?'}</span>
                    <span>${escapeHtml(w)}</span></div>`;
            });
            html += `</div></div>`;
        }

        // Fields table
        const statusOrder = { missing: 0, uncertain: 1, found: 2 };
        const sortedFields = [...data.fields].sort((a, b) =>
            (statusOrder[a.status] || 2) - (statusOrder[b.status] || 2));

        html += `<div class="result-card fields-card">
            <div class="card-header"><h2>Felddetails</h2>
                <span class="ocr-info">${data.ocr_word_count} Wörter erkannt</span></div>
            <div class="fields-table-wrap"><table class="fields-table"><thead><tr>
                <th>Feld</th><th>Extrahierter Wert</th><th>Konfidenz</th><th>Status</th>
            </tr></thead><tbody>`;

        sortedFields.forEach(f => {
            const confPct = Math.round(f.confidence * 100);
            const confColor = f.confidence >= 0.6 ? 'var(--status-green)' :
                              f.confidence >= 0.35 ? 'var(--status-yellow)' : 'var(--status-red)';
            const sLabel = f.status === 'found' ? 'Gefunden' :
                           f.status === 'uncertain' ? 'Unsicher' : 'Fehlt';
            html += `<tr>
                <td class="field-label-cell">${escapeHtml(f.label)}</td>
                <td class="field-value-cell${f.value ? '' : ' empty'}">${escapeHtml(f.value || 'nicht erkannt')}</td>
                <td><div class="confidence-bar">
                    <div class="conf-track"><div class="conf-fill" style="width:${confPct}%;background:${confColor}"></div></div>
                    <span class="conf-value">${confPct}%</span></div></td>
                <td><span class="status-dot ${f.status}">${sLabel}</span></td>
            </tr>`;
        });
        html += `</tbody></table></div></div>`;

        // Page previews
        const pages = data.pages || [];
        if (pages.length > 0) {
            html += `<div class="result-card preview-card">
                <div class="card-header"><h2>Dokument-Vorschau</h2>
                    <span class="filename-display">${pages.length} Seite${pages.length !== 1 ? 'n' : ''}</span></div>
                <div class="preview-body preview-grid">`;

            pages.forEach((pg, idx) => {
                html += `<div class="preview-page">
                    <img class="preview-image" src="data:${pg.image_mime};base64,${pg.image_base64}" alt="Seite ${idx + 1}">
                    <div class="preview-label">${escapeHtml(pg.filename)} &middot; ${pg.ocr_word_count} Wörter</div>
                </div>`;
            });

            html += `</div></div>`;
        }

        resultsContainer.innerHTML = html;

        // Animate gauges
        requestAnimationFrame(() => {
            document.querySelectorAll('.gauge-fill-dynamic').forEach(el => {
                el.style.strokeDashoffset = el.getAttribute('data-offset');
            });
        });
    }

    // -----------------------------------------------------------------------
    // Utility
    // -----------------------------------------------------------------------

    function escapeHtml(str) {
        const div = document.createElement('div');
        div.textContent = str;
        return div.innerHTML;
    }

    function formatSize(bytes) {
        if (bytes < 1024) return bytes + ' B';
        if (bytes < 1048576) return (bytes / 1024).toFixed(0) + ' KB';
        return (bytes / 1048576).toFixed(1) + ' MB';
    }

})();
