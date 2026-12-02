import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdir, readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { createServer } from 'node:net';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../../', import.meta.url));
const { ENDOXAI_PYTHON, PLAYWRIGHT_MODULE, CHROME_EXECUTABLE, QA_SCREENSHOTS } = process.env;
if (!ENDOXAI_PYTHON || !PLAYWRIGHT_MODULE || !CHROME_EXECUTABLE) {
  throw new Error('Set ENDOXAI_PYTHON, PLAYWRIGHT_MODULE and CHROME_EXECUTABLE.');
}
const { chromium } = createRequire(import.meta.url)(PLAYWRIGHT_MODULE);
const probe = createServer();
await new Promise((done, fail) => { probe.once('error', fail); probe.listen(0, '127.0.0.1', done); });
const port = probe.address().port;
await new Promise((done) => probe.close(done));
const base = `http://127.0.0.1:${port}`;
const server = spawn(ENDOXAI_PYTHON, ['-B', '-m', 'uvicorn', 'backend.api:app', '--host', '127.0.0.1', '--port', String(port)],
  { cwd: root, windowsHide: true, env: { ...process.env, OMP_NUM_THREADS: '2', MKL_NUM_THREADS: '2' }, stdio: ['ignore', 'pipe', 'pipe'] });
let serverLog = '';
for (const stream of [server.stdout, server.stderr]) stream.on('data', data => { serverLog = (serverLog + data).slice(-6000); });
let browser;

async function capture(page, name) {
  if (!QA_SCREENSHOTS) return;
  const path = resolve(QA_SCREENSHOTS, `${name}.png`);
  await mkdir(dirname(path), { recursive: true });
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path, fullPage: true });
}

async function testFrontend() {
  const deadline = Date.now() + 35000;
  let ready = false;
  while (Date.now() < deadline && server.exitCode === null) {
    try { ready = (await fetch(`${base}/health`, { signal: AbortSignal.timeout(800) })).ok; } catch { }
    if (ready) break;
    await new Promise(done => setTimeout(done, 180));
  }
  assert(ready, `The API did not start. ${serverLog}`);
  browser = await chromium.launch({ executablePath: CHROME_EXECUTABLE, headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(base);
  await page.getByRole('button', { name: 'API connected' }).waitFor();
  await page.keyboard.press('Tab');
  assert.equal(await page.locator(':focus').textContent(), 'Skip to content');
  await page.keyboard.press('Enter');
  assert.equal(await page.locator(':focus').getAttribute('id'), 'main');
  await page.getByRole('heading', { name: 'Understanding Endometriosis Through AI & Genomics', exact: true }).waitFor();
  await page.waitForFunction(() => document.querySelector('.hero-visual img')?.naturalWidth > 0);
  await page.locator('#overview-stats').getByText('150', { exact: true }).waitFor();
  await capture(page, 'overview-desktop');
  console.log('PASS overview, live API status and real experiment statistics');

  await page.getByRole('link', { name: 'View research results' }).click();
  const research = page.locator('#research-results');
  const charts = research.getByRole('tab', { name: 'Charts & Figures' });
  const tables = research.getByRole('tab', { name: 'Data Tables' });
  const figure = research.locator('.research-figure img');
  await charts.waitFor();
  const activePage = page.url();
  await page.evaluate(() => { document.body.dataset.researchSession = 'active'; });
  assert.equal(await research.locator('table').count(), 0);
  const figureSelect = research.getByLabel('Select a figure');
  assert.equal(await figureSelect.locator('option').count(), 12);
  await figureSelect.selectOption('roc_ensemble');
  await page.waitForFunction(() => document.querySelector('.research-figure img')?.naturalWidth > 0);
  assert.equal(await figure.getAttribute('alt'), 'ROC curves · ensembles');
  assert.equal(await figure.count(), 1);
  for (const [extension, signature] of [['png', '89504e470d0a1a0a'], ['pdf', '25504446']]) {
    const artifact = await page.request.get(`${base}/research-figures/roc_ensemble.${extension}`);
    assert.equal(artifact.status(), 200);
    assert((await artifact.body()).toString('hex').startsWith(signature));
  }
  assert.equal(await research.locator('#research-results-content button, #research-results-content a[download]').count(), 0);
  await charts.focus();
  await page.keyboard.press('ArrowRight');
  assert.equal(await tables.getAttribute('aria-selected'), 'true');
  await page.getByRole('heading', { name: 'Model comparison' }).waitFor();
  assert.equal(await figure.count(), 0);
  const tableSelect = research.getByLabel('Select a table');
  assert.equal(await tableSelect.locator('option').count(), 6);
  const api = await (await page.request.get(`${base}/api/research/results`)).json();
  const table = page.getByRole('table', { name: 'Seed-average model comparison' });
  assert.equal(await table.locator('tbody tr').count(), api.model_comparison.length);
  for (let i = 0; i < api.model_comparison.length; i++) {
    const row = api.model_comparison[i];
    const fields = await table.locator('tbody tr').nth(i).locator('td').allTextContents();
    assert.equal(fields[1], `${row.metrics.macro_auroc.mean.toFixed(4)} ± ${row.metrics.macro_auroc.sd.toFixed(4)}`);
    assert.equal(fields[2], `${row.exploratory_metrics.macro_ap.mean.toFixed(4)} ± ${row.exploratory_metrics.macro_ap.sd.toFixed(4)}`);
  }
  const csvReady = page.waitForEvent('download');
  await research.getByRole('button', { name: 'Download CSV' }).click();
  const csv = await csvReady;
  assert.equal(csv.suggestedFilename(), 'balanced_v1-model-comparison.csv');
  const [header, firstRow, ...otherRows] = (await readFile(await csv.path(), 'utf8')).trim().split('\r\n');
  assert.match(header, /Macro AUROC mean,Macro AUROC sample SD/);
  assert.equal(Number(firstRow.split(',')[2]), api.model_comparison[0].metrics.macro_auroc.mean);
  assert.equal(otherRows.length, api.model_comparison.length - 1);
  await tableSelect.selectOption('control-seeds');
  assert.equal(await page.getByRole('table', { name: 'Primary metrics by control seed' }).locator('tbody tr').count(), 2);
  await tableSelect.selectOption('training-seeds');
  assert.equal(await page.getByRole('table', { name: 'Primary metrics by training seed' }).locator('tbody tr').count(), 6);
  await tableSelect.selectOption('die-performance');
  assert.equal(await page.getByRole('table', { name: 'DIE performance comparison' }).locator('tbody tr').count(), api.die_metrics.length);
  await tableSelect.selectOption('ensemble-metrics');
  const ensemble = page.getByRole('table', { name: 'Probability-ensemble results' });
  assert.equal(await ensemble.locator('tbody tr').count(), api.ensemble_results.length);
  assert.equal(await ensemble.locator('tbody tr').first().locator('td').nth(1).textContent(), api.ensemble_results[0].metrics.macro_auroc.toFixed(4));
  assert.equal((await page.request.get(`${base}/research-figures/paired_crop_outcomes.csv`)).status(), 404);
  assert.equal((await page.request.get(`${base}/backend/models/cv_fold0.pt`)).status(), 404);
  await tableSelect.selectOption('bootstrap');
  await page.getByRole('heading', { name: 'Paired bootstrap intervals' }).waitFor();
  assert.equal(await research.locator('table').count(), 1);
  await research.getByText('Metric descriptions', { exact: true }).click();
  await research.getByText(/unadjusted 95% case-cluster confidence interval/).waitFor();
  const limitations = research.locator('.research-limitations');
  assert.equal(await limitations.getAttribute('open'), null);
  await limitations.locator('summary').click();
  assert.deepEqual(await limitations.locator('li').allTextContents(), api.scientific_limitations);
  await limitations.locator('summary').click();
  await charts.click();
  assert.equal(await figureSelect.inputValue(), 'roc_ensemble');
  await tables.click();
  assert.equal(await tableSelect.inputValue(), 'bootstrap');
  assert.equal(page.url(), activePage);
  assert.equal(await page.locator('body').getAttribute('data-research-session'), 'active');
  await charts.click();
  await figureSelect.selectOption('model_performance');
  await page.waitForFunction(() => document.querySelector('.research-figure img')?.naturalWidth > 0);
  await capture(page, 'research-desktop');
  console.log('PASS research selectors, figure assets, source values, keyboard tabs, CSV export and limitations');

  await page.getByRole('link', { name: 'Methodology' }).click();
  await page.getByRole('heading', { name: 'Biological specificity controls' }).waitFor();
  await capture(page, 'methodology-desktop');
  await page.getByRole('link', { name: 'Lesion Analysis' }).click();
  await page.locator('#pathway-class').selectOption('deep');
  const reference = await (await page.request.get(`${base}/api/gene/pathways?lesion_type=deep`)).json();
  await page.locator('#reference-chart .pathway-row').first().waitFor();
  await page.waitForFunction((expected) => Array.from(document.querySelectorAll('#reference-chart .pathway-row strong'))
    .map(node => node.textContent).join('|') === expected, reference.values.map(({ value }) => `${value > 0 ? '+' : ''}${value.toFixed(3)}`).join('|'));
  await page.locator('#image-upload').setInputFiles({ name: 'broken.png', mimeType: 'image/png', buffer: Buffer.from('not a PNG') });
  await page.getByRole('alert').getByText(/could not be decoded/).waitFor();
  assert.equal(await page.locator('#prediction-results > *').count(), 0);

  const ledger = (await readFile(join(root, 'experiments/results/balanced_v1_extended/gradcam_selection.csv'), 'utf8')).trim().split(/\r?\n/);
  const headers = ledger[0].split(',');
  const fixture = ledger[1].split(',');
  const crop = join(root, 'data/crops', fixture[headers.indexOf('yol')].replaceAll('\\', '/'));
  const drop = await page.evaluateHandle(({ bytes, name }) => {
    const transfer = new DataTransfer();
    transfer.items.add(new File([new Uint8Array(bytes)], name, { type: 'image/jpeg' }));
    return transfer;
  }, { bytes: [...await readFile(crop)], name: 'held-out-crop.jpg' });
  await page.locator('#drop-zone').dispatchEvent('drop', { dataTransfer: drop });
  await drop.dispose();
  await page.locator('#image-details').getByText(/held-out-crop/).waitFor();

  async function draw() {
    const { left, top, w, h, scale } = await page.locator('#image-stage').evaluate(stage => {
      const r = stage.getBoundingClientRect(), img = stage.querySelector('img');
      const w = img.naturalWidth, h = img.naturalHeight, scale = Math.min(r.width / w, r.height / h);
      return { left: r.left + (r.width - scale * w) / 2, top: r.top + (r.height - scale * h) / 2, w, h, scale };
    });
    await page.mouse.move(left + .1 * w * scale, top + .1 * h * scale);
    await page.mouse.down();
    await page.mouse.move(left + .8 * w * scale, top + .8 * h * scale, { steps: 8 });
    await page.mouse.up();
    const width = Number(await page.locator('[data-box=w]').inputValue());
    assert(Math.abs(width - .7 * w) <= 2, `Display-to-original conversion mismatch: ${width} for ${w}`);
    return { width };
  }
  await page.locator('#image-stage').scrollIntoViewIfNeeded();
  const { width } = await draw();
  const handle = await page.locator('[data-corner=se]').boundingBox();
  await page.mouse.move(handle.x + handle.width / 2, handle.y + handle.height / 2);
  await page.mouse.down(); await page.mouse.move(handle.x + handle.width / 2 + 12, handle.y + handle.height / 2 + 9, { steps: 5 }); await page.mouse.up();
  assert(Number(await page.locator('[data-box=w]').inputValue()) > width);
  const move = await page.locator('#box-outline').boundingBox();
  const oldX = Number(await page.locator('[data-box=x]').inputValue());
  await page.mouse.move(move.x + move.width / 2, move.y + move.height / 2);
  await page.mouse.down(); await page.mouse.move(move.x + move.width / 2 + 9, move.y + move.height / 2 + 3, { steps: 4 }); await page.mouse.up();
  assert(Number(await page.locator('[data-box=x]').inputValue()) > oldX);
  await page.getByRole('button', { name: 'Clear box' }).click();
  assert.equal(await page.locator('[data-box=w]').inputValue(), '');
  await page.getByRole('button', { name: 'Run analysis' }).click();
  await page.getByRole('alert').getByText(/Draw a lesion box/).waitFor();
  await page.locator('#image-stage').scrollIntoViewIfNeeded();
  await draw();
  console.log('PASS invalid image, drag-and-drop, drawing, resizing, moving, clearing and pixel mapping');

  let requests = 0;
  page.on('request', req => { if (req.method() === 'POST' && req.url().endsWith('/predict')) requests++; });
  async function analyze(double = false) {
    const start = performance.now();
    const finished = page.waitForResponse(r => r.url().endsWith('/predict') && r.request().method() === 'POST', { timeout: 90000 });
    if (double) await page.locator('#run-analysis').evaluate(button => { button.click(); button.click(); });
    else await page.getByRole('button', { name: 'Run analysis' }).click();
    const response = await finished;
    const value = await response.json();
    assert.equal(response.status(), 200, JSON.stringify(value.error));
    await page.getByRole('heading', { name: 'Analysis output' }).waitFor();
    return { value, seconds: (performance.now() - start) / 1000 };
  }
  const cold = await analyze(true);
  assert.equal(requests, 1);
  assert.deepEqual(Object.keys(cold.value.predictions), ['A_gpu', 'C']);
  assert.equal(cold.value.input.models_used, 30);
  const target = cold.value.gradcam_target_class;
  assert(Object.values(cold.value.predictions).every(item => item.explanation.target === target));
  await page.waitForFunction(() => Array.from(document.querySelectorAll('#cam-results img')).length === 2 && Array.from(document.querySelectorAll('#cam-results img')).every(img => img.naturalWidth === 224));
  assert(await page.locator('#original-crop').isVisible());
  await page.locator('#aux-chart .pathway-row').first().waitFor();
  assert.equal(await page.locator('#aux-chart .pathway-row').count(), 5);
  await page.getByRole('button', { name: 'Overlay' }).click();
  await page.getByRole('button', { name: 'Grayscale heatmap' }).waitFor();
  await capture(page, 'analysis-desktop');
  const warm = await analyze();
  assert.deepEqual(warm.value.predictions.C.prediction, cold.value.predictions.C.prediction);
  console.log(`PASS compare (30 models), shared target, heatmaps, auxiliary output and no duplicate request; cold=${cold.seconds.toFixed(2)}s warm=${warm.seconds.toFixed(2)}s`);

  await page.locator('#fold-select').selectOption(fixture[headers.indexOf('fold')]);
  await page.locator('input[value="A_gpu"]').check();
  assert.deepEqual(Object.keys((await analyze()).value.predictions), ['A_gpu']);
  await page.locator('input[value="C"]').check();
  await page.route('**/predict', route => route.abort());
  await page.getByRole('button', { name: 'Run analysis' }).click();
  await page.getByRole('alert').getByText(/Could not connect/).waitFor();
  assert.equal(await page.locator('#prediction-results > *').count(), 0);
  await page.unroute('**/predict');
  const retryResponse = page.waitForResponse(r => r.url().endsWith('/predict') && r.request().method() === 'POST');
  await page.getByRole('button', { name: 'Retry analysis' }).click();
  assert.deepEqual(Object.keys((await (await retryResponse).json()).predictions), ['C']);
  await page.getByRole('heading', { name: 'Analysis output' }).waitFor();
  await page.locator('input[value="legacy"]').check();
  assert.equal((await analyze()).value.input.mode, 'full');
  await page.getByRole('button', { name: 'Reset', exact: true }).click();
  assert.equal(await page.locator('#prediction-results > *').count(), 0);
  console.log('PASS A_gpu, C, retry after connection failure, legacy and reset');

  const phone = await browser.newPage({ viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true });
  phone.on('pageerror', error => errors.push(error.message));
  await phone.goto(base);
  for (const [name, section, screenshot] of [
    ['Overview', '#overview', 'overview-mobile'],
    ['Research Results', '#research-results', 'research-mobile'],
    ['Methodology', '#methodology', 'methodology-mobile'],
    ['Lesion Analysis', '#lesion-analysis', 'analysis-mobile'],
  ]) {
    await phone.getByRole('navigation').getByRole('link', { name, exact: true }).click();
    await phone.locator(section).getByRole('heading', { level: 1 }).waitFor();
    if (name === 'Research Results') {
      await phone.getByRole('heading', { name: 'Out-of-fold performance' }).waitFor();
      await phone.getByLabel('Select a figure').selectOption('comparative_gradcam');
      await phone.waitForFunction(() => {
        const image = document.querySelector('.research-figure img');
        return image?.alt === 'Comparative Grad-CAM' && image.naturalWidth > 0;
      });
      await phone.getByRole('tab', { name: 'Data Tables' }).click();
      await phone.getByLabel('Select a table').selectOption('ensemble-metrics');
      const scroll = phone.getByRole('region', { name: 'Probability-ensemble results' });
      assert(await scroll.evaluate(node => node.scrollWidth > node.clientWidth));
      await scroll.evaluate(node => { node.scrollLeft = node.scrollWidth; });
      assert(await scroll.evaluate(node => node.scrollLeft > 0));
      const label = scroll.getByRole('rowheader').first();
      assert(Math.abs((await label.boundingBox()).x - (await scroll.boundingBox()).x) <= 1);
    }
    assert(await phone.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), `Horizontal overflow on ${name}`);
    await capture(phone, screenshot);
  }
  await phone.locator('#image-upload').setInputFiles(crop);
  await phone.locator('#image-stage').scrollIntoViewIfNeeded();
  const touch = await phone.locator('#image-stage').evaluate(stage => {
    const r = stage.getBoundingClientRect(), img = stage.querySelector('img');
    const w = img.naturalWidth, h = img.naturalHeight, factor = Math.min(r.width / w, r.height / h);
    return { left: r.left + (r.width - factor * w) / 2, top: r.top + (r.height - factor * h) / 2, w, h, factor };
  });
  const session = await phone.context().newCDPSession(phone);
  const touchPoint = (fraction) => ({ x: touch.left + touch.w * touch.factor * fraction, y: touch.top + touch.h * touch.factor * fraction });
  await session.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [touchPoint(.12)] });
  await session.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: [touchPoint(.75)] });
  await session.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
  assert(Math.abs(Number(await phone.locator('[data-box=w]').inputValue()) - .63 * touch.w) <= 2);
  await phone.close();
  assert.deepEqual(errors, []);
  console.log('PASS mobile layout on all pages, mobile touch coordinate mapping and no uncaught browser errors');
}

try { await testFrontend(); }
catch (error) { console.error(serverLog); throw error; }
finally { try { await browser?.close(); } finally { server.kill(); } }
