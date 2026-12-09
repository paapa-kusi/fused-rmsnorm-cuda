const { expect, test } = require('@playwright/test');
const { readFileSync, writeFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { pathToFileURL } = require('node:url');

const file = (path) => pathToFileURL(resolve(path)).href;
const explorer = file('showcase/explorer.html');

async function expectAccessible(page) {
  await page.addScriptTag({ path: require.resolve('axe-core/axe.min.js') });
  const violations = await page.evaluate(async () => {
    const { violations } = await axe.run();
    return violations.filter(({ impact }) => ['serious', 'critical'].includes(impact));
  });
  expect(violations).toEqual([]);
}

test('before: simulation entry', async ({ page }) => {
  await page.goto(file('showcase/index.html'));
  await expect(page).toHaveScreenshot('before.png');
});

test('after: same-run timings, parity, and accessible receipt', async ({ page }) => {
  await page.goto(explorer);
  await expect(page.getByRole('status')).toHaveText(/Measured/);
  await expect(page.locator('#ratio')).toHaveText('1.894×');
  const latency = page.getByRole('table', { name: /latency/i });
  await expect(latency.getByRole('row', { name: /PyTorch 2,226.176 2,246.720/ })).toBeVisible();
  await expect(latency.getByRole('row', { name: /Packed CUDA 1,175.616 1,187.872/ })).toBeVisible();
  const receipt = page.locator('#receipt');
  await expect(receipt).toHaveJSProperty('open', false);
  const parity = page.getByRole('region', { name: 'Output parity · PASS' });
  await expect(parity.getByText(/atol 0.002 · rtol 0.001/)).toBeVisible();
  await expect(parity.getByText(/atol 0 · rtol 0/)).toBeVisible();
  const conditions = page.getByRole('region', { name: 'Run conditions' });
  for (const value of ['Tesla T4 · SM75', '580.82.07', '13.0 / 2.14.1+cu130', '4 MiB / 16 MiB', '120 matched']) {
    await expect(conditions.getByText(value, { exact: true })).toBeVisible();
  }
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(await page.evaluate(() => innerWidth));
  await expect(page).toHaveScreenshot('after.png');

  for (const name of ['Device', 'Shape', 'Precision', 'Execution mode', 'Baseline', /Compare shapes/]) {
    await page.keyboard.press('Tab');
    const active = page.locator(':focus');
    await expect(active).toHaveAccessibleName(name);
    await expect(active).toHaveCSS('outline-style', 'solid');
  }
  await page.keyboard.press('Enter');
  await page.keyboard.press('Tab');
  await page.keyboard.press('Tab');
  await expect(page.locator(':focus')).toHaveAccessibleName('1 × 4096, CUDA graph, 1.665×');
  await page.keyboard.press('Enter');
  await expect(page.getByRole('status')).toHaveText(/1 × 4096 · CUDA graph/);
  await expect(page.locator('#ratio')).toHaveText('1.665×');
  await page.keyboard.press('Tab');
  await expect(page.locator(':focus')).toHaveAccessibleName(/Compare shapes/);
  await page.keyboard.press('Enter');
  await page.keyboard.press('Tab');
  await expect(page.locator(':focus')).toHaveAccessibleName('Evidence and reproduction');
  await page.keyboard.press('Enter');
  await expect(page.getByText(/No matching DRAM capture/)).toBeVisible();
  await page.keyboard.press('Tab');
  await expect(page.locator(':focus')).toHaveAccessibleName('Raw timing CSV');
  await expectAccessible(page);
  const download = page.waitForEvent('download');
  await page.keyboard.press('Enter');
  expect((await download).suggestedFilename()).toBe('timings.csv');
});

test('an unavailable baseline clears measured values and offers recovery', async ({ page }) => {
  await page.goto(explorer);
  await page.getByText('Evidence and reproduction', { exact: true }).click();
  await expect(page.getByText(/^269.00 GB\/s/)).toBeVisible();
  await page.getByLabel('Execution mode').selectOption('graph');
  await expect(page.locator('#ratio')).toHaveText('1.896×');
  await expect(page.getByText(/No matching DRAM capture/)).toBeVisible();
  await expect(page.getByText(/^269.00 GB\/s/)).toBeHidden();
  await page.getByLabel('Shape').selectOption('1×4096');
  await expect(page.locator('#ratio')).toHaveText('1.665×');
  await page.getByLabel('Baseline').selectOption('vllm_cuda');
  await expect(page.getByRole('status')).toHaveText(/Not measured.*vLLM/i);
  await expect(page.getByRole('table', { name: /latency/i })).toBeHidden();
  await expect(page.getByText(/Derived from 20 measured/)).toBeHidden();
  await expectAccessible(page);
  await page.getByLabel('Device').selectOption('rtx2070');
  await expect(page.getByRole('status')).toHaveText(/Not measured.*RTX 2070/i);
  await page.getByLabel('Precision').selectOption('bf16-storage');
  for (const [id, labels] of [['device', ['RTX 2070']], ['precision', ['BF16-storage', 'BF16']], ['baseline', ['vLLM', 'Liger']]]) {
    const group = page.locator(`#${id} optgroup[label="Unmeasured comparison"]`);
    await expect(group.locator('option')).toHaveText(labels);
  }
  await page.getByRole('button', { name: 'Return to measured comparison' }).click();
  await expect(page.getByRole('status')).toHaveText(/Tesla T4 · FP16 · 1 × 4096 · CUDA graph · PyTorch/);
  await expect(page.locator('#ratio')).toHaveText('1.665×');
  await expect(page.getByLabel('Baseline')).toBeFocused();
  await page.getByLabel('Baseline').selectOption('liger_rms');
  await expect(page.getByRole('status')).toHaveText(/Not measured.*Liger/i);
  await page.getByRole('button', { name: 'Return to measured comparison' }).click();
  await page.getByLabel('Precision').selectOption('bf16');
  await expect(page.getByRole('status')).toHaveText(/Not measured.*native BF16/i);
});

test('measured range and keyboard selection resolve to the exact comparison', async ({ page }) => {
  await page.goto(explorer);
  await expect(page.getByText(/Derived from 20 measured T4 FP16 comparisons vs PyTorch · 1.400×–4.061× · Lowest at 128 × 8192, CUDA graph/)).toBeVisible();
  const grid = page.getByRole('table', { name: /Median paired PyTorch \/ packed latency/ });
  await expect(grid).toBeHidden();
  await page.locator('#overview > summary').press('Enter');
  await expect(grid.getByRole('button')).toHaveCount(20);
  await expect(grid.getByRole('button', { name: '4096 × 8192, Eager, 1.894×' })).toHaveAttribute('aria-pressed', 'true');
  const lowest = grid.getByRole('button', { name: '128 × 8192, CUDA graph, 1.400×' });
  await lowest.press('Enter');
  await expect(page.getByRole('status')).toBeFocused();
  await expect(page.getByRole('status')).toBeInViewport();
  await expect(lowest).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('status')).toHaveText(/128 × 8192 · CUDA graph/);
  await expect(page.getByRole('row', { name: /PyTorch 58.048 63.488/ })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(await page.evaluate(() => innerWidth));
  await expectAccessible(page);
  const selected = new URL(page.url());
  expect(selected.searchParams.get('shape')).toBe('128×8192');
  expect(selected.searchParams.get('mode')).toBe('graph');
  await page.reload();
  await expect(page.getByRole('status')).toHaveText(/128 × 8192 · CUDA graph/);
});

test('loading, empty, and failed bundles keep a recovery action', async ({ page }, testInfo) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto(explorer);
  expect(await page.evaluate(() => matchMedia('(prefers-reduced-motion: reduce)').matches)).toBe(true);
  await expect(page.getByLabel('Device')).toHaveCSS('animation-name', 'none');

  const source = readFileSync(new URL(explorer), 'utf8')
    .replace('<head>', `<head><base href="${new URL('.', explorer).href}">`);
  for (const [name, replacement, status] of [
    ['loading', null, /Loading comparison/],
    ['empty', '{"comparisons":[]}', /No comparisons/],
    ['malformed', '{', /could not load/i],
  ]) {
    const html = replacement === null
      ? source.replace('<script defer src="explorer.js"></script>', '')
      : source.replace(/(<script id="evidence" type="application\/json">)[\s\S]*?(<\/script>)/, `$1${replacement}$2`);
    const fixture = testInfo.outputPath(`${name}.html`);
    writeFileSync(fixture, html);
    await page.goto(file(fixture));
    await expect(page.getByRole('status')).toHaveText(status);
    await expect(page.getByRole('link', { name: name === 'loading' ? 'Open measured latency summary' : 'Reload comparison' })).toBeVisible();
  }
});

test('the staged root lands in the same offline workflow', async ({ page }) => {
  test.skip(!process.env.EXPLORER_STAGE, 'Provide the staged tree with EXPLORER_STAGE');
  await page.goto(file(resolve(process.env.EXPLORER_STAGE, 'index.html')));
  await expect(page.locator('#ratio')).toHaveText('1.894×');
  await page.getByText('Evidence and reproduction', { exact: true }).click();
  const raw = page.getByRole('link', { name: 'Raw timing CSV' });
  await expect(raw).toBeVisible();
  expect(require('node:fs').existsSync(new URL(await raw.evaluate((link) => link.href)))).toBe(true);
});
