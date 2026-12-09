import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { chromium } from 'playwright';
import pixelmatch from 'pixelmatch';
import { PNG } from 'pngjs';

import { captureScreenshot } from './screenshot.mjs';

const [, , referenceRoot, output] = process.argv;
if (!referenceRoot || !output) {
  throw new Error('Usage: node .github/ci/check-showcase.mjs REFERENCE_ROOT DIFF_DIRECTORY');
}

const root = process.env.RMSNORM_PAGES_ROOT || fileURLToPath(new URL('../..', import.meta.url));
const axeSource = await readFile(new URL(import.meta.resolve('axe-core/axe.min.js')), 'utf8');
const sizes = [[390, 844], [768, 1024], [1440, 900]];
const modes = ['light', 'dark'];
const cases = [
  ['index', 'overview'],
  ['index', 'reproduction', '.method details'],
  ['measured', 'overview'],
  ['measured', 'capture-2', '.comparison', '2'],
  ['fusion-crossover', 'overview'],
  ['fusion-crossover', 'process-table', '.study details:first-of-type'],
  ['dispatch-holdout', 'overview'],
  ['dispatch-holdout', 'graph-table', '.table-scroll:first-of-type'],
  ['warp-intervention', 'overview'],
  ['warp-intervention', 'graph-table', '.scroll:first-of-type'],
];
// Ignore antialiasing and fail when over 0.1% of the viewport's pixels change.
const allowedPixelRatio = 0.001;
const errors = [];
const additionalPages = ['explorer', 'brand/index'];

async function auditPage(page, label) {
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
  if (overflow > 1) errors.push(`${label}: ${overflow}px document overflow`);
  // axe can use the document's loaded styles without fetching them again under CSP.
  await page.evaluate(axeSource);
  const violations = await page.evaluate(async () => (await window.axe.run({ preload: false })).violations);
  for (const { id, nodes } of violations) {
    errors.push(`${label}: axe ${id}: ${nodes.map(node => node.target.join(' ')).join(', ')}`);
  }
  const blocked = await page.evaluate(() => window.blockedDirectives);
  if (blocked.length) errors.push(`${label}: CSP blocked ${blocked.join(', ')}`);
}

async function capture(context, base, [name, , anchor, captureNumber], label, audit) {
  const page = await context.newPage();
  page.on('pageerror', error => errors.push(`${label}: ${error.message}`));
  if (audit) {
    page.on('console', message => {
      if (message.type() === 'error') errors.push(`${label}: ${message.text()}`);
    });
    await page.addInitScript(() => {
      window.blockedDirectives = [];
      document.addEventListener('securitypolicyviolation', event => {
        window.blockedDirectives.push(event.effectiveDirective);
      });
    });
  }
  try {
    await page.goto(pathToFileURL(path.join(base, 'showcase', `${name}.html`)).href);
    await page.locator('main').waitFor();
    if (captureNumber) {
      await page.locator('#metric').selectOption('median');
      await page.locator('#capture').selectOption(captureNumber);
    }
    if (anchor) {
      const target = page.locator(anchor);
      if (await target.evaluate(element => element.tagName === 'DETAILS')) {
        await target.locator('summary').click();
      }
      await target.evaluate(element => element.scrollIntoView({ block: 'start' }));
      await page.mouse.move(0, 0);
    }
    await page.evaluate(() => document.fonts.ready);
    const screenshot = await captureScreenshot(page, `${label} (${audit ? 'current' : 'reference'})`);
    if (audit) await auditPage(page, label);
    return screenshot;
  } finally {
    await page.close();
  }
}

async function compare(expected, actual, label) {
  const before = PNG.sync.read(expected);
  const after = PNG.sync.read(actual);
  const { width, height } = before;
  const diff = new PNG({ width, height });
  const changed = pixelmatch(before.data, after.data, diff.data, width, height);
  const ratio = changed / (width * height);
  if (ratio <= allowedPixelRatio) return;

  errors.push(`${label}: ${changed} changed pixels (${(100 * ratio).toFixed(2)}%)`);
  await mkdir(output, { recursive: true });
  await Promise.all([
    writeFile(path.join(output, `${label}-reference.png`), expected),
    writeFile(path.join(output, `${label}-current.png`), actual),
    writeFile(path.join(output, `${label}-diff.png`), PNG.sync.write(diff)),
  ]);
}

const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_EXECUTABLE,
  args: ['--disable-background-networking', '--no-default-browser-check'],
});
try {
  for (const [width, height] of sizes) {
    for (const colorScheme of modes) {
      const context = await browser.newContext({
        viewport: { width, height },
        colorScheme,
        reducedMotion: 'reduce',
        hasTouch: width < 1000,
      });
      await context.route(/^https?:/, route => route.abort());
      try {
        for (const entry of cases) {
          const [name, state] = entry;
          const label = `${name}-${state}-${width}x${height}-${colorScheme}`;
          const expected = await capture(context, referenceRoot, entry, label, false);
          const actual = await capture(context, root, entry, label, true);
          await compare(expected, actual, label);
        }
        for (const name of additionalPages) {
          await capture(context, root, [name], `${name}-${width}x${height}-${colorScheme}`, true);
        }
      } finally {
        await context.close();
      }
    }
  }
  if (errors.length) throw new Error(errors.join('\n'));
  console.log(`Chromium ${browser.version()}: ${cases.length * sizes.length * modes.length} screenshot comparisons and ${(cases.length + additionalPages.length) * sizes.length * modes.length} axe scans passed.`);
} finally {
  await browser.close();
}
