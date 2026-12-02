import { boxBetween, displayBox, fitImage, imagePoint, moveBox, oppositeCorner, validBox } from './box.mjs';

const IDS = ['peritoneum', 'ovar', 'tie'];
const LABELS = { peritoneum: 'Peritoneal', ovar: 'Ovarian', tie: 'DIE' };
const MODELS = [
  ['compare', 'Compare both models', 'Matched A_gpu and C predictions', true],
  ['A_gpu', 'Image-only baseline', 'A_gpu'],
  ['C', 'Pathway-guided experimental model', 'C'],
  ['legacy', 'Legacy full image', 'Binary evidence model, separate from balanced_v1'],
];
const BOX_FIELDS = ['x', 'y', 'w', 'h'];
const number = (value, places = 3) => Number.isFinite(value) ? value.toFixed(places) : '—';
const asPng = (value) => typeof value === 'string' && /^[a-zA-Z0-9+/]+={0,2}$/.test(value) ? `data:image/png;base64,${value}` : '';

export function installAnalysis(root, request, text, reportConnection, icon) {
  root.innerHTML = `
    <form id="analysis-form" novalidate>
      <fieldset id="analysis-controls"><legend class="sr-only">Lesion analysis controls</legend>
        <div class="analysis-layout">
          <article class="card">
            <div class="between"><h2 class="panel-title">${icon('scan')} Image and lesion box</h2><button class="button" id="clear-box" type="button" hidden>Clear box</button></div>
            <div class="drop-zone" id="drop-zone">
              <span class="icon-tile">${icon('upload')}</span>
              <strong>Drop an image here</strong><p>JPEG, PNG or WebP · up to 15 MiB</p>
              <input id="image-upload" class="file-input" type="file" accept="image/jpeg,image/png,image/webp">
              <label for="image-upload" class="button primary">Choose image</label>
            </div>
            <div class="image-stage" id="image-stage" hidden><img id="image-preview" alt="Uploaded image preview" draggable="false"><div id="box-outline" class="box-outline" hidden aria-hidden="true">${['nw', 'ne', 'sw', 'se'].map(c => `<span class="box-handle" data-corner="${c}"></span>`).join('')}</div></div>
            <div id="image-details" class="between section-spacing" hidden><span id="image-meta" class="compact subtext"></span><button class="button" id="replace-image" type="button">Replace image</button></div>
            <div id="box-controls" hidden>
              <p class="compact subtext section-spacing" id="box-hint">Drag to draw a lesion box. Drag inside to move or use the corners to resize. Coordinates are original image pixels.</p>
              <div class="box-fields">${BOX_FIELDS.map((field, idx) => `<label>${['X (left)', 'Y (top)', 'Width', 'Height'][idx]}<input type="number" min="0" step="1" data-box="${field}" aria-describedby="box-hint"></label>`).join('')}</div>
            </div>
          </article>
          <article class="card">
            <h2 class="panel-title">${icon('chip')} Model settings</h2><p>Choose a classifier or compare the balanced research models.</p>
            <div class="model-options">${MODELS.map(([id, name, desc, checked]) => `<label class="model-choice"><input type="radio" name="model" value="${id}" ${checked ? 'checked' : ''}><span><strong>${name}</strong><small>${desc}</small></span></label>`).join('')}</div>
            <div class="option-grid">
              <label class="control-label">Evaluation fold<select id="fold-select"><option value="">All folds</option>${[0, 1, 2, 3, 4].map(f => `<option value="${f}">Fold ${f}</option>`).join('')}</select></label>
              <label class="control-label" id="target-control">Grad-CAM target<select id="target-select"><option value="">Automatic</option>${IDS.map(id => `<option value="${id}">${LABELS[id]}</option>`).join('')}</select></label>
            </div>
            <p class="compact subtext section-spacing">For a benchmark image, select its original held-out fold. All-fold inference can include members trained on that image.</p>
            <div class="actions"><button id="run-analysis" class="button primary" type="submit" disabled>Run analysis</button><button id="reset-analysis" class="button" type="button">Reset</button></div>
          </article>
        </div>
      </fieldset>
      <div id="analysis-status" class="notice section-spacing" role="status" hidden></div>
      <div id="analysis-error" class="notice error section-spacing" role="alert" hidden><span></span><button id="retry-analysis" class="button" type="button" hidden>Retry analysis</button></div>
    </form>
    <div id="prediction-results" class="result-stack" aria-live="polite"></div>
    <section class="card section-spacing" id="pathway-workspace" aria-labelledby="pathway-heading">
      <div class="between"><h2 id="pathway-heading" class="panel-title">${icon('dna')} Biological pathways</h2><label class="control-label">Reference lesion class<select id="pathway-class"><option value="peritoneal">Peritoneal</option><option value="ovarian">Ovarian</option><option value="deep">DIE</option></select></label></div>
      <div class="split-grid section-spacing"><div class="pathway-panel reference"><h3>Class-level transcriptomic reference profile</h3><p class="compact">GSE141549 values from a separate cohort, in the original standardized scale.</p><div id="reference-chart" aria-live="polite"></div></div>
      <div class="pathway-panel"><h3>C auxiliary regression output</h3><p class="compact">Image-derived values on the training-target scale. Patient-level molecular activity has not been validated.</p><div id="aux-chart"><p class="compact section-spacing">Run C or Compare both models to view auxiliary values.</p></div></div></div>
    </section>`;

  const $ = (selector) => root.querySelector(selector);
  const form = $('#analysis-form');
  const controls = $('#analysis-controls');
  const uploader = $('#image-upload');
  const stage = $('#image-stage');
  const imagePreview = $('#image-preview');
  const outline = $('#box-outline');
  const fieldInputs = Array.from(root.querySelectorAll('[data-box]'));
  const errorBox = $('#analysis-error');
  const retry = $('#retry-analysis');
  const results = $('#prediction-results');
  const pathwaySelect = $('#pathway-class');
  const referenceCache = new Map();
  const state = { file: null, image: null, url: null, box: null, busy: false, drag: null,
    fileVersion: 0, referenceVersion: 0, result: null, reference: null, overlay: true, pathwayActive: false };
  const selectedModel = () => form.elements.model.value;

  function showError(message, retryable = false) {
    errorBox.hidden = !message;
    errorBox.querySelector('span').textContent = message || '';
    retry.hidden = !retryable;
  }

  function drawBox(syncInputs = true) {
    if (syncInputs) {
      for (const input of fieldInputs) input.value = state.box?.[input.dataset.box] ?? '';
    }
    outline.hidden = !state.image || !validBox(state.box, state.image.naturalWidth, state.image.naturalHeight, 1) ||
      selectedModel() === 'legacy' || !stage.clientWidth;
    if (outline.hidden) return;
    const fit = fitImage(stage.clientWidth, stage.clientHeight, state.image.naturalWidth, state.image.naturalHeight);
    for (const [key, value] of Object.entries(displayBox(state.box, fit))) outline.style[key] = `${value}px`;
  }

  function updateControls() {
    const legacy = selectedModel() === 'legacy';
    controls.disabled = state.busy;
    $('#run-analysis').disabled = state.busy || !state.file;
    $('#run-analysis').textContent = state.busy ? 'Analyzing…' : 'Run analysis';
    $('#target-control').hidden = legacy;
    $('#box-controls').hidden = !state.image || legacy;
    $('#clear-box').hidden = !state.image || legacy;
    stage.dataset.crop = String(!legacy);
    drawBox();
  }

  function invalidateResult() {
    state.result = null;
    results.replaceChildren();
    renderPathways();
  }

  function resetImage() {
    state.fileVersion++;
    if (state.url) URL.revokeObjectURL(state.url);
    state.file = state.url = state.image = state.box = state.drag = null;
    uploader.value = '';
    imagePreview.removeAttribute('src');
    stage.hidden = true;
    $('#image-details').hidden = true;
    $('#drop-zone').hidden = false;
    showError('');
    invalidateResult();
    updateControls();
  }

  async function receiveImage(file) {
    if (!file || state.busy) return;
    resetImage();
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
      showError('Choose a JPEG, PNG or WebP image.');
      return;
    }
    if (file.size > 15 * 1024 * 1024) {
      showError('The upload exceeds 15 MiB. Choose a smaller image.');
      return;
    }
    const version = state.fileVersion;
    const url = URL.createObjectURL(file);
    const image = new Image();
    image.src = url;
    try {
      await image.decode();
      if (image.naturalWidth * image.naturalHeight > 24_000_000) throw new Error('The decoded image exceeds 24 million pixels.');
    } catch (error) {
      URL.revokeObjectURL(url);
      if (version === state.fileVersion) showError(error instanceof Error && error.message.startsWith('The decoded') ? error.message : 'This file could not be decoded as an image.');
      return;
    }
    if (version !== state.fileVersion) { URL.revokeObjectURL(url); return; }
    Object.assign(state, { file, image, url });
    $('#image-meta').textContent = `${file.name} · ${image.naturalWidth} × ${image.naturalHeight} px`;
    imagePreview.src = url;
    stage.hidden = $('#image-details').hidden = false;
    $('#drop-zone').hidden = true;
    updateControls();
  }

  uploader.addEventListener('change', () => receiveImage(uploader.files[0]));
  $('#replace-image').addEventListener('click', () => uploader.click());
  for (const target of [$('#drop-zone'), stage]) {
    target.addEventListener('dragover', (event) => { event.preventDefault(); target.dataset.dragging = 'true'; });
    target.addEventListener('dragleave', () => delete target.dataset.dragging);
    target.addEventListener('drop', (event) => {
      event.preventDefault();
      delete target.dataset.dragging;
      receiveImage(event.dataTransfer.files[0]);
    });
  }

  function pointerPoint(event) {
    const rect = stage.getBoundingClientRect();
    const { naturalWidth: width, naturalHeight: height } = state.image;
    return imagePoint(event.clientX - rect.left, event.clientY - rect.top, fitImage(rect.width, rect.height, width, height), width, height);
  }

  stage.addEventListener('pointerdown', (event) => {
    if (state.busy || !state.image || selectedModel() === 'legacy' || event.button !== 0 || state.drag) return;
    event.preventDefault();
    const start = pointerPoint(event);
    const corner = event.target.dataset.corner;
    const move = event.target === outline;
    state.drag = { pointer: event.pointerId, start, anchor: corner ? oppositeCorner(state.box, corner) : start,
      move, previous: state.box };
    stage.setPointerCapture(event.pointerId);
    showError('');
    invalidateResult();
    if (!move && !corner) state.box = boxBetween(start, start);
    drawBox();
  });
  stage.addEventListener('pointermove', (event) => {
    if (event.pointerId !== state.drag?.pointer) return;
    const point = pointerPoint(event);
    const { move, previous, start, anchor } = state.drag;
    state.box = move ? moveBox(previous, start, point, state.image.naturalWidth, state.image.naturalHeight) : boxBetween(anchor, point);
    drawBox();
  });
  stage.addEventListener('pointerup', (event) => {
    if (event.pointerId !== state.drag?.pointer) return;
    state.drag = null;
    if (stage.hasPointerCapture(event.pointerId)) stage.releasePointerCapture(event.pointerId);
  });
  stage.addEventListener('pointercancel', (event) => {
    if (event.pointerId !== state.drag?.pointer) return;
    state.box = state.drag.previous;
    state.drag = null;
    drawBox();
  });
  new ResizeObserver(() => drawBox(false)).observe(stage);

  for (const input of fieldInputs) {
    input.addEventListener('input', () => {
      state.box = fieldInputs.every(field => field.value !== '')
        ? Object.fromEntries(fieldInputs.map(field => [field.dataset.box, Number(field.value)])) : null;
      showError('');
      invalidateResult();
      if (state.box && !validBox(state.box, state.image.naturalWidth, state.image.naturalHeight, 1)) outline.hidden = true;
      else drawBox(false);
    });
  }
  form.addEventListener('change', (event) => {
    if (event.target.name === 'model' || ['fold-select', 'target-select'].includes(event.target.id)) {
      showError('');
      invalidateResult();
      updateControls();
    }
  });
  $('#clear-box').addEventListener('click', () => { state.box = null; showError(''); invalidateResult(); drawBox(); });
  $('#reset-analysis').addEventListener('click', () => {
    if (state.busy) return;
    form.reset();
    resetImage();
    pathwaySelect.value = 'peritoneal';
    loadReference();
  });

  function renderBars(profile, limit) {
    if (!profile?.values?.length) return '';
    const rows = profile.values.map((path) => {
      const value = Number(path.value);
      const size = Number.isFinite(value) ? Math.min(50, Math.abs(value) / limit * 50) : 0;
      return `<div class="pathway-row"><span>${text(path.name)}</span><span class="divergence" aria-hidden="true"><span class="${value < 0 ? 'negative' : ''}" style="left:${value < 0 ? 50 - size : 50}%;width:${size}%"></span></span><strong>${value > 0 ? '+' : ''}${number(value)}</strong></div>`;
    }).join('');
    return `${rows}<p class="compact">Shared scale: −${number(limit)} to +${number(limit)} · zero at center</p>`;
  }

  function renderPathways() {
    const aux = state.result?.predictions?.C?.pathway?.auxiliary_prediction;
    const limit = Math.max(.1, ...[state.reference, aux].flatMap(p => (p?.values ?? []).map(v => Math.abs(Number(v.value)) || 0)));
    if (state.reference) $('#reference-chart').innerHTML = renderBars(state.reference, limit);
    $('#aux-chart').innerHTML = aux ? renderBars(aux, limit) : '<p class="compact section-spacing">Run C or Compare both models to view auxiliary values.</p>';
  }

  async function loadReference() {
    const key = pathwaySelect.value;
    const version = ++state.referenceVersion;
    state.reference = referenceCache.get(key) || null;
    if (state.reference) { renderPathways(); return; }
    $('#reference-chart').textContent = 'Loading class reference…';
    renderPathways();
    try {
      const profile = await request(`/api/gene/pathways?lesion_type=${encodeURIComponent(key)}`);
      referenceCache.set(key, profile);
      if (version !== state.referenceVersion) return;
      state.reference = profile;
      renderPathways();
    } catch (error) {
      if (version !== state.referenceVersion) return;
      $('#reference-chart').replaceChildren(document.createTextNode(`${error.message} `));
      const button = document.createElement('button');
      button.type = 'button'; button.className = 'button'; button.textContent = 'Retry class reference';
      button.addEventListener('click', loadReference);
      $('#reference-chart').append(button);
    }
  }
  pathwaySelect.addEventListener('change', loadReference);

  function showMaps() {
    const panel = $('#cam-results');
    if (!panel || !state.result) return;
    const response = state.result;
    const entries = response.predictions ? Object.entries(response.predictions).map(([id, value]) => [id, value.explanation]) : [['Legacy full image', response.explanation]];
    const box = response.input.crop_box;
    panel.innerHTML = `<div class="cam-grid">${box ? '<figure><canvas id="original-crop" role="img" aria-label="Original lesion crop with padding where applicable"></canvas><figcaption>Original lesion crop</figcaption></figure>' : ''}${entries.map(([id, map]) => {
      const src = asPng(state.overlay ? map.overlay_png_base64 : null) || asPng(map.heatmap.data);
      return `<figure><img src="${src}" alt="${text(id)} ${state.overlay ? 'Grad-CAM overlay' : 'Grad-CAM heatmap'}"><figcaption>${text(id)} Grad-CAM</figcaption></figure>`;
    }).join('')}</div>`;
    if (box) {
      const canvas = $('#original-crop');
      const w = box[2] - box[0];
      const h = box[3] - box[1];
      const scale = Math.min(1, 720 / Math.max(w, h));
      canvas.width = Math.max(1, Math.round(w * scale)); canvas.height = Math.max(1, Math.round(h * scale));
      const context = canvas.getContext('2d');
      context.fillStyle = '#000'; context.fillRect(0, 0, canvas.width, canvas.height);
      context.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
      context.drawImage(state.image, -box[0], -box[1]);
    }
  }

  function renderResult(duration) {
    const response = state.result;
    const isBalanced = Boolean(response.predictions);
    const cards = isBalanced ? Object.entries(response.predictions).map(([id, value]) => {
      const p = value.prediction;
      return `<article class="card prediction-card" data-model="${text(id)}"><h2 class="panel-title">${id === 'A_gpu' ? `${icon('scan')} A_gpu · Image-only baseline` : `${icon('molecule')} C · Pathway-guided model`}</h2><p class="compact">${value.model.n_models} members · seed ${value.model.training_seeds.join(', ')}</p><div class="prediction-label">${text(LABELS[p.predicted_class] || p.label)}</div><p class="compact">Predicted lesion class · uncalibrated softmax scores</p>${IDS.map(id => `<div class="score-row"><span>${LABELS[id]}</span><div class="score-track" aria-hidden="true"><span style="width:${Math.min(1, Math.max(0, p.softmax_scores[id])) * 100}%"></span></div><strong>${number(p.softmax_scores[id])}</strong></div>`).join('')}</article>`;
    }).join('') : `<article class="card"><h2>Legacy full-image evidence</h2><div class="prediction-label">${text(response.prediction.label_tr)}</div><p>Uncalibrated evidence score: ${number(response.prediction.evidence_score)}</p><p class="compact">This binary score is separate from balanced_v1 crop classification.</p></article>`;
    const target = isBalanced ? LABELS[response.gradcam_target_class] : 'Legacy evidence logit';
    results.innerHTML = `<div class="between"><h2>Analysis output</h2><span class="compact subtext">Request completed in ${duration.toFixed(2)} s</span></div><div class="${Object.keys(response.predictions || {}).length === 2 ? 'prediction-grid' : ''}">${cards}</div><article class="card"><div class="between"><h2 class="panel-title">${icon('image')} Grad-CAM</h2><button id="overlay-toggle" class="button" type="button" aria-pressed="true">Overlay</button></div><p><strong>${isBalanced ? 'Target class' : 'Target'}</strong> ${text(target)}. These maps show qualitative class-score sensitivity. Quantitative lesion segmentation and molecular interpretation have not been validated.</p><div id="cam-results"></div></article><div class="notice"><strong>Interpretation</strong><ul class="list-tight">${(response.warnings || []).map(w => `<li>${text(w.message)}</li>`).join('')}</ul></div>`;
    state.overlay = true;
    $('#overlay-toggle').addEventListener('click', (event) => {
      state.overlay = !state.overlay;
      event.currentTarget.setAttribute('aria-pressed', String(state.overlay));
      event.currentTarget.textContent = state.overlay ? 'Overlay' : 'Grayscale heatmap';
      showMaps();
    });
    showMaps();
    const reference = (response.predictions?.C || response.predictions?.A_gpu)?.pathway?.class_reference?.lesion_type;
    if (reference) { pathwaySelect.value = reference; loadReference(); } else renderPathways();
  }

  async function submit(event) {
    event?.preventDefault();
    if (state.busy || !state.file) return;
    const model = selectedModel();
    if (model !== 'legacy' && !validBox(state.box, state.image.naturalWidth, state.image.naturalHeight)) {
      showError('Draw a lesion box inside the image with width and height at least 24 pixels.');
      return;
    }
    const data = new FormData();
    data.set('image', state.file);
    data.set('model', model);
    data.set('mode', model === 'legacy' ? 'full' : 'crop');
    data.set('overlay', 'true');
    data.set('apply_exif_orientation', 'true');
    if ($('#fold-select').value) data.set('fold', $('#fold-select').value);
    if (model !== 'legacy') {
      for (const [key, value] of Object.entries(state.box)) data.set(key, value);
      if ($('#target-select').value) data.set('target_class', $('#target-select').value);
    }
    state.busy = true;
    showError('');
    invalidateResult();
    const status = $('#analysis-status');
    status.textContent = 'Analyzing image. First requests can take longer while the checkpoints load.';
    status.hidden = false;
    updateControls();
    const started = performance.now();
    try {
      state.result = await request('/predict', { method: 'POST', body: data });
      renderResult((performance.now() - started) / 1000);
      reportConnection(true);
    } catch (error) {
      showError(error.message, true);
      if (error.connection) reportConnection(false);
    } finally {
      state.busy = false;
      status.hidden = true;
      updateControls();
    }
  }
  form.addEventListener('submit', submit);
  retry.addEventListener('click', submit);
  updateControls();
  return { activate() { if (!state.pathwayActive) { state.pathwayActive = true; loadReference(); } drawBox(); } };
}
