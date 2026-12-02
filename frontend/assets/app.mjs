import { installAnalysis } from './analysis.mjs';

const ROUTES = { overview: 'Overview', 'lesion-analysis': 'Lesion Analysis', 'research-results': 'Research Results', methodology: 'Methodology' };
const MODEL_NAME = { A_gpu: 'A_gpu', C: 'C', D1: 'D1', D2: 'D2', D_random_class: 'Random Class', D_random_membership: 'Random Membership' };
const STATS = [
  ['runs', 'Experimental runs', 'chip'], ['folds', 'Cross-validation folds', 'branch'],
  ['crops', 'Validated crops', 'scan'], ['case_groups', 'Case groups', 'layers'],
];
const FIGURES = {
  'Seed-level results': [
    ['model_performance', 'Out-of-fold performance', 'C has the highest mean macro F1 and balanced accuracy. D2 has the highest mean macro AUROC and macro AP. These comparisons are descriptive.'],
    ['die_performance', 'DIE crop performance', 'C has the highest mean crop-level DIE AP. The paired C versus A_gpu interval includes zero.'],
    ['roc_seed_mean', 'ROC curves · seed averages', 'One-vs-rest curves show class discrimination averaged across seeds on a common grid.'],
    ['precision_recall_seed_mean', 'Precision–recall curves · seed averages', 'Mean curves show the class-wise trade-off across thresholds. Reported AP uses the individual out-of-fold scores.'],
    ['confusion_matrices', 'Confusion matrices', 'Rows are normalized within each true class, so each row shows how predictions distribute for that class.'],
    ['bootstrap_forest', 'Paired bootstrap forest plot', 'The unadjusted 95% case-cluster intervals for C versus A_gpu include zero on both primary outcomes.'],
    ['training_seed_variability', 'Training seed variability', 'Both primary contrasts between C and A_gpu reverse direction at training seed 43.'],
  ],
  'Probability ensembles · exploratory': [
    ['roc_ensemble', 'ROC curves · ensembles', 'The curves are calculated after averaging out-of-fold probabilities. D2 has the highest ensemble macro AUROC.'],
    ['precision_recall_ensemble', 'Precision–recall curves · ensembles', 'These curves use averaged out-of-fold probabilities. D1 has the highest ensemble DIE AP.'],
  ],
  'Exploratory analyses': [
    ['pathway_geometry_comparison', 'Pathway geometry', 'D1 and D2 preserve distances by permuting labels. Random Membership changes both target geometry and scale.'],
    ['pathway_target_heatmap', 'Pathway target matrices', 'Rows are class-level targets. The controls change class assignment, target geometry or pathway membership.'],
    ['comparative_gradcam', 'Comparative Grad-CAM', 'Matched held-out DIE crops illustrate qualitative sensitivity to the DIE score. Quantitative localization was not validated.'],
  ],
};
const main = document.querySelector('#main');
const researchRoot = document.querySelector('#research-workspace');
const status = document.querySelector('#api-status');
let researchData = null;
let researchPending = null;
const researchSelection = { charts: 'model_performance', tables: 'model-comparison' };
let researchTab = 'charts';

const text = (value) => String(value ?? '').replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]));
const format = (value) => Number.isFinite(value) ? value.toFixed(4) : '—';
const signed = (value) => Number.isFinite(value) && value > 0 ? `+${format(value)}` : format(value);
const meanSd = (point) => point ? `${format(point.mean)} ± ${format(point.sd)}` : '—';
const modelName = (value) => MODEL_NAME[value] || value;
const icon = (name) => `<svg class="icon" aria-hidden="true"><use href="/ui/assets/biomedical-icons.svg#${name}"/></svg>`;

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, { ...options, headers: { Accept: 'application/json', ...options?.headers } });
  } catch {
    const error = new Error('Could not connect to the EndoXAI API. Check the server and retry.');
    error.connection = true;
    throw error;
  }
  let data;
  try { data = await response.json(); } catch { throw new Error(`The API returned an unreadable response (HTTP ${response.status}).`); }
  if (!response.ok) {
    const detail = data.error?.message || data.detail?.message || (typeof data.detail === 'string' ? data.detail : '');
    throw new Error(detail || `The API request failed (HTTP ${response.status}).`);
  }
  return data;
}

function reportConnection(online) {
  status.dataset.state = online ? 'online' : 'offline';
  status.querySelector('span').textContent = online ? 'API connected' : 'API offline';
}

async function health() {
  status.dataset.state = 'pending';
  status.querySelector('span').textContent = 'Checking API';
  try { reportConnection((await request('/health')).status === 'ok'); }
  catch { reportConnection(false); }
}

function stats(container, summary, cards = STATS) {
  container.innerHTML = cards.map(([key, label, mark]) => `<div class="stat"><span class="icon-tile teal">${icon(mark)}</span><div><strong>${Number.isFinite(summary?.[key]) ? summary[key].toLocaleString('en-US') : '—'}</strong><span class="stat-caption">${label}</span></div></div>`).join('');
}

function metricColumn(label, read, summary = false) {
  return summary
    ? [label, read, meanSd, [`${label} mean`, `${label} sample SD`], point => [point?.mean, point?.sd]]
    : [label, read, format];
}

const variantColumn = ['Variant', row => modelName(row.model)];
const seedColumns = (seeds) => [variantColumn, ...seeds.map(seed => [
  `Seed ${seed}`, row => row.bySeed.get(seed),
  item => item ? `${format(item.macro_auroc)} / ${format(item.die_ap)}` : '—',
  [`Seed ${seed} Macro AUROC`, `Seed ${seed} DIE AP`],
  item => [item?.macro_auroc, item?.die_ap],
])];

function seedRows(rows, axis) {
  const filtered = rows.filter(row => row.axis === axis);
  return [...new Set(filtered.map(row => row.model))].map(model => ({
    model, bySeed: new Map(filtered.filter(row => row.model === model).map(row => [row.seed, row])),
  }));
}

const classificationMetrics = 'AUROC measures ranking across thresholds. AP summarizes precision–recall. Macro metrics average across classes. F1 balances precision and recall. Balanced accuracy is mean class recall.';

const TABLES = {
  'Seed-level results': [
    ['model-comparison', 'Model comparison', 'Seed-average model comparison',
      'Out-of-fold mean ± sample SD across training seeds. Macro AP is exploratory.', classificationMetrics,
      data => data.model_comparison,
      [variantColumn, ['Runs', row => row.n_runs],
        metricColumn('Macro AUROC', row => row.metrics.macro_auroc, true),
        metricColumn('Macro AP', row => row.exploratory_metrics.macro_ap, true),
        metricColumn('Macro F1', row => row.metrics.macro_f1, true),
        metricColumn('Balanced accuracy', row => row.metrics.balanced_accuracy, true)]],
    ['die-performance', 'DIE performance', 'DIE performance comparison',
      'Crop-level mean ± sample SD. Precision, recall and F1 are exploratory.',
      'DIE is deep infiltrating endometriosis. Precision is the correct fraction of DIE predictions, recall is the fraction of true DIE crops detected, and F1 balances both. AUROC measures ranking and AP summarizes precision–recall.',
      data => data.die_metrics,
      [variantColumn, metricColumn('DIE AUROC', row => row.auroc, true), metricColumn('DIE AP', row => row.ap, true),
        ...['Precision', 'Recall', 'F1'].map(label => metricColumn(label, row => row.exploratory_metrics[label.toLowerCase()], true))]],
    ['training-seeds', 'Training seed variability', 'Primary metrics by training seed',
      'Cells show Macro AUROC / DIE AP. Control seeds are averaged within each random-control family.',
      'Macro AUROC averages class-wise ranking performance. DIE AP summarizes precision–recall for DIE crops.',
      data => seedRows(data.seed_metrics, 'training_seed'), seedColumns([42, 43, 44])],
    ['control-seeds', 'Control seed variability', 'Primary metrics by control seed',
      'Cells show Macro AUROC / DIE AP. Training seeds are averaged within each random-control family.',
      'Macro AUROC averages class-wise ranking performance. DIE AP summarizes precision–recall for DIE crops.',
      data => seedRows(data.seed_metrics, 'control_seed'), seedColumns([11, 22, 33])],
    ['bootstrap', 'Paired bootstrap intervals', 'Paired case-cluster bootstrap confidence intervals',
      'Differences are C minus the comparator. Both primary intervals for C versus A_gpu include zero.',
      'CI is an unadjusted 95% case-cluster confidence interval. Valid draws count successful resamples.',
      data => data.bootstrap.comparisons,
      [['Comparison', row => row.comparison.replace(/^C - (.+)$/, (_all, model) => `C − ${modelName(model)}`)],
        ['Primary outcome', row => row.metric === 'die_ap' ? 'DIE AP' : 'Macro AUROC'],
        ['Estimate', row => row.estimate, signed],
        ['95% CI', row => [row.ci95_low, row.ci95_high], ([low, high]) => `[${signed(low)}, ${signed(high)}]`,
          ['95% CI lower', '95% CI upper'], bounds => bounds],
        ['Valid draws', row => row.n_boot]]],
  ],
  'Probability ensembles · exploratory': [
    ['ensemble-metrics', 'Probability-ensemble results', 'Probability-ensemble results',
      'Exploratory metrics calculated after averaging out-of-fold probabilities. Member runs are the runs pooled for each variant.',
      classificationMetrics + ' DIE AP summarizes precision–recall for DIE crops.',
      data => data.ensemble_results,
      [variantColumn, ['Member runs', row => row.n_runs],
        ...[['Macro AUROC', 'macro_auroc'], ['Macro AP', 'macro_ap'], ['Macro F1', 'macro_f1'],
          ['Balanced accuracy', 'balanced_accuracy'], ['DIE AP', 'die_ap']]
          .map(([label, key]) => metricColumn(label, row => row.metrics[key]))]],
  ],
};

function renderFigure([stem, title, interpretation]) {
  return `<header class="research-result-heading"><h2>${text(title)}</h2></header>
    <figure class="research-figure">
      <img src="/research-figures/${stem}.png" alt="${text(title)}">
      <figcaption>${text(interpretation)}</figcaption>
    </figure>`;
}

function renderTable([, title, caption, interpretation, description, getRows, columns]) {
  const headers = columns.map(([label]) => label);
  const rows = getRows(researchData).map(row => columns.map(([, read, display = String]) => display(read(row))));
  return `<header class="research-result-heading"><h2>${text(title)}</h2><button type="button" class="button" id="download-csv">Download CSV</button></header>
    <p class="research-interpretation">${text(interpretation)}</p>
    <div class="table-wrap" data-numeric="${title !== 'Paired bootstrap intervals'}" tabindex="0" role="region" aria-label="${text(caption)}">
      <table><caption class="sr-only">${text(caption)}</caption><thead><tr>${headers.map(label => `<th scope="col">${text(label)}</th>`).join('')}</tr></thead>
        <tbody>${rows.map(([name, ...cells]) => `<tr><th scope="row">${text(name)}</th>${cells.map(value => `<td>${text(value)}</td>`).join('')}</tr>`).join('')}</tbody></table>
    </div>
    <p class="research-scroll-hint">Scroll sideways to see more columns.</p>
    <details class="metric-guide"><summary>Metric descriptions</summary><p>${text(description)}</p></details>`;
}

function downloadTable([id, , , , , getRows, columns]) {
  const headers = columns.flatMap(([label, , , csvHeaders]) => csvHeaders ?? [label]);
  const rows = getRows(researchData).map(row => columns.flatMap(([, read, , , csvValues = value => [value]]) => csvValues(read(row))));
  const csv = [headers, ...rows].map(row => row.map(value => {
    const string = String(value ?? '');
    return /[",\r\n]/.test(string) ? `"${string.replaceAll('"', '""')}"` : string;
  }).join(',')).join('\r\n') + '\r\n';
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = `balanced_v1-${id}.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function researchCatalog() {
  return researchTab === 'charts' ? FIGURES : TABLES;
}

function selectedResult() {
  return Object.values(researchCatalog()).flat().find(([id]) => id === researchSelection[researchTab]);
}

function updateResearchResult() {
  const item = selectedResult();
  researchRoot.querySelector('#research-results-content').innerHTML = researchTab === 'charts' ? renderFigure(item) : renderTable(item);
}

function updateResearchTab(tab) {
  researchTab = tab;
  const kind = tab === 'charts' ? 'figure' : 'table';
  for (const button of researchRoot.querySelectorAll('[data-result-tab]')) {
    const active = button.dataset.resultTab === tab;
    button.setAttribute('aria-selected', String(active));
    button.tabIndex = active ? 0 : -1;
  }
  researchRoot.querySelector('#research-panel').setAttribute('aria-labelledby', `research-tab-${tab}`);
  researchRoot.querySelector('#research-select-label').textContent = `Select a ${kind}`;
  const select = researchRoot.querySelector('#research-select');
  select.innerHTML = Object.entries(researchCatalog()).map(([group, items]) => `<optgroup label="${text(group)}">
    ${items.map(([id, title]) => `<option value="${id}">${text(title)}</option>`).join('')}</optgroup>`).join('');
  select.value = researchSelection[tab];
  updateResearchResult();
}

function renderResearch() {
  const data = researchData;
  researchRoot.innerHTML = `<div class="stat-grid" id="research-stats" role="group" aria-label="Experiment summary"></div>
    <div class="research-browser">
      <div class="research-tabs" role="tablist" aria-label="Research outputs">
        <button type="button" role="tab" id="research-tab-charts" class="button" data-result-tab="charts" aria-controls="research-panel">${icon('chart')} Charts &amp; Figures</button>
        <button type="button" role="tab" id="research-tab-tables" class="button" data-result-tab="tables" aria-controls="research-panel">${icon('layers')} Data Tables</button>
      </div>
      <div id="research-panel" role="tabpanel">
        <label class="control-label research-picker"><span id="research-select-label"></span><select id="research-select"></select></label>
        <div id="research-results-content" aria-live="polite"></div>
      </div>
    </div>
    <details class="research-limitations"><summary>Scientific limitations</summary><ul class="list-tight">${data.scientific_limitations.map(item => `<li>${text(item)}</li>`).join('')}</ul></details>`;
  stats(researchRoot.querySelector('#research-stats'), data.experiment_summary, [...STATS, ['fold_epochs', 'Fold-epochs', 'chart']]);
  updateResearchTab(researchTab);
}


function loadResearch() {
  if (researchData) return Promise.resolve(researchData);
  if (researchPending) return researchPending;
  const overviewError = document.querySelector('#overview-error');
  if (!researchRoot.textContent.trim()) researchRoot.textContent = 'Loading verified research results…';
  researchPending = request('/api/research/results').then(data => {
    researchData = data;
    overviewError.hidden = true;
    stats(document.querySelector('#overview-stats'), data.experiment_summary);
    renderResearch();
    return data;
  }).catch(error => {
    overviewError.textContent = error.message;
    overviewError.hidden = false;
    researchRoot.innerHTML = `<div class="notice error" role="alert"><p>${text(error.message)}</p><button class="button" type="button" data-retry>Retry results</button></div>`;
    if (error.connection) reportConnection(false);
  }).finally(() => { researchPending = null; });
  return researchPending;
}

researchRoot.addEventListener('click', (event) => {
  const button = event.target.closest('button');
  if (!button) return;
  if (button.hasAttribute('data-retry')) loadResearch();
  if (button.dataset.resultTab && button.dataset.resultTab !== researchTab) updateResearchTab(button.dataset.resultTab);
  if (button.id === 'download-csv') downloadTable(selectedResult());
});

researchRoot.addEventListener('change', (event) => {
  if (event.target.id !== 'research-select') return;
  researchSelection[researchTab] = event.target.value;
  updateResearchResult();
});

researchRoot.addEventListener('keydown', (event) => {
  if (!event.target.dataset.resultTab) return;
  const tabs = { Home: 'charts', End: 'tables', ArrowLeft: researchTab === 'charts' ? 'tables' : 'charts',
    ArrowRight: researchTab === 'charts' ? 'tables' : 'charts' };
  const tab = tabs[event.key];
  if (typeof tab !== 'string') return;
  event.preventDefault();
  updateResearchTab(tab);
  researchRoot.querySelector(`#research-tab-${tab}`).focus();
});

const analysis = installAnalysis(document.querySelector('#analysis-workspace'), request, text, reportConnection, icon);

function navigate(focus = false) {
  const hash = location.hash.slice(1);
  if (hash === 'main') return;
  const route = Object.hasOwn(ROUTES, hash) ? hash : 'overview';
  for (const name of Object.keys(ROUTES)) document.getElementById(name).hidden = name !== route;
  for (const link of document.querySelectorAll('[data-route]')) {
    if (link.dataset.route === route) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  document.title = `EndoXAI | ${ROUTES[route]}`;
  if (route === 'lesion-analysis') analysis.activate();
  if (route === 'research-results') loadResearch();
  if (focus) { window.scrollTo(0, 0); main.focus({ preventScroll: true }); }
}

document.querySelector('.skip-link').addEventListener('click', (event) => { event.preventDefault(); main.focus(); });
window.addEventListener('hashchange', () => navigate(true));
status.addEventListener('click', () => { health(); if (!researchData) loadResearch(); });
stats(document.querySelector('#overview-stats'));
navigate();
health();
loadResearch();
