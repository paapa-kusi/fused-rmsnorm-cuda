// Run from the checkout after installing the pinned tooling in a temporary npm prefix.
const fs = require('node:fs/promises');
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');

const stage = process.argv[2];
if (stage !== 'before' && stage !== 'after') throw new Error('Use audit.cjs before or after');
const root = path.resolve(__dirname, '../..');
const out = path.join(__dirname, stage);
const supplied = 'audit-supplied-run.html';
const suppliedPath = path.join(root, 'showcase', supplied);
const fixture = 'evidence/rtx2070-2026-12-03';
const screen = [[390, 844], [768, 1024], [1440, 900]];
const modes = ['light', 'dark'];
const comparison = '.comparison';

const states = {
  'index.html': [
    ['overview'], ['traffic', comparison], ['simulated-latency', comparison, 'median'],
    ['reproduction-open', '.method details'], ['scripts-disabled', '.notice'],
  ],
  'measured.html': [
    ['overview'], ['capture-1', comparison, 'median', '1'], ['capture-2', comparison, 'median', '2'],
    ['capture-3', comparison, 'median', '3'], ['estimated-traffic', comparison, 'logicalBytes'],
    ['reproduction-open', '.method details'], ['scripts-disabled', '.notice'],
  ],
  [supplied]: [
    ['overview'], ['estimated-traffic', comparison], ['supplied-latency', comparison, 'median'],
    ['reproduction-open', '.method details'], ['scripts-disabled', '.notice'],
  ],
  'fusion-crossover.html': [
    ['overview'], ['process-table-1', '.study details:nth-of-type(1)'],
    ['process-table-2', '.study details:nth-of-type(2)'],
    ['process-table-3', '.study details:nth-of-type(3)'],
    ['process-table-4', '.study details:nth-of-type(4)'],
    ['resume-open', '.study details:last-of-type'],
  ],
  'dispatch-holdout.html': [
    ['overview'], ['graph-table', '.table-scroll:nth-of-type(1)'],
    ['eager-table', '.table-scroll:nth-of-type(2)'],
  ],
  'warp-intervention.html': [
    ['overview'], ['graph-table', '.scroll:nth-of-type(1)'], ['eager-table', '.scroll:nth-of-type(2)'],
  ],
};

function ensure(condition, message) {
  if (!condition) throw new Error(message);
}

async function checkCombinations(page) {
  return page.evaluate(() => {
    const data = JSON.parse(document.getElementById('benchmark-data').textContent);
    const controls = Object.fromEntries(['rows', 'width', 'metric', 'capture'].map(id => [
      id, document.getElementById(id),
    ]));
    const choose = (control, value) => {
      control.value = value;
      control.dispatchEvent(new Event('change'));
      if (control.value !== value) throw new Error(`Selection failed: ${control.id}=${value}`);
    };
    const valueText = new Intl.NumberFormat('en-US', { maximumSignificantDigits: 4 });
    const intText = new Intl.NumberFormat('en-US');
    let count = 0;
    for (const [key, pair] of Object.entries(data.shapes)) {
      const [rows, width] = key.split('x');
      choose(controls.rows, rows);
      choose(controls.width, width);
      for (const metric of ['logicalBytes', 'median']) {
        choose(controls.metric, metric);
        const captures = data.captures?.[key] ?? [null];
        captures.forEach((capture, index) => {
          if (capture) choose(controls.capture, String(index + 1));
          for (const arm of ['unfused', 'fused']) {
            const actual = document.getElementById(`${arm}-value`).textContent;
            const expected = metric === 'median'
              ? `${valueText.format(capture?.[arm] ?? pair[arm].median)} µs`
              : `${intText.format(pair[arm].logicalBytes)} B`;
            if (actual !== expected) throw new Error(`${key} ${metric} ${arm}: ${actual} != ${expected}`);
          }
          count++;
        });
      }
    }
    return count;
  });
}

async function inspect(page) {
  const layout = await page.evaluate(() => {
    const visible = element => element.getClientRects().length;
    const rectangle = element => element.getBoundingClientRect();
    const name = element => element.id || element.textContent.trim().replace(/\s+/g, ' ').slice(0, 90);
    const controls = Array.from(document.querySelectorAll(
      'select, summary, nav a, footer a, .mark, .page-nav a, .evidence-links a',
    ));
    const smallControls = controls.filter(element => (
      visible(element) && (rectangle(element).height < 24 || rectangle(element).width < 24)
    )).map(element => ({
      name: name(element),
      width: Math.round(rectangle(element).width),
      height: Math.round(rectangle(element).height),
    }));
    const scrollAreas = Array.from(document.querySelectorAll('.table-scroll, .scroll')).filter(visible).map(element => ({
      name: element.getAttribute('aria-label') || element.querySelector('caption').textContent.trim(),
      overflow: element.scrollWidth - element.clientWidth,
      tabIndex: element.tabIndex,
    }));
    const badHorizontalBounds = Array.from(document.querySelectorAll('main *'))
      .filter(element => visible(element) && !element.closest('.table-scroll,.scroll'))
      .filter(element => rectangle(element).left < -1 || rectangle(element).right > innerWidth + 1)
      .map(name).slice(0, 10);
    return {
      viewport: `${innerWidth}x${innerHeight}`,
      dpr: devicePixelRatio,
      colorScheme: getComputedStyle(document.documentElement).colorScheme,
      documentOverflow: document.documentElement.scrollWidth - innerWidth,
      badHorizontalBounds,
      smallControls,
      scrollAreas,
    };
  });
  await page.addScriptTag({ path: require.resolve('axe-core/axe.min.js') });
  const axe = await page.evaluate(async () => {
    const { violations, incomplete } = await window.axe.run();
    const summarize = ({ id, impact, nodes }) => ({ id, impact, targets: nodes.map(node => node.target) });
    return { violations: violations.map(summarize), needsReview: incomplete.map(summarize) };
  });
  return { ...layout, ...axe };
}

async function checkKeyboard(page) {
  const sequence = [];
  const checks = [];
  for (let i = 0; i < 35; i++) {
    await page.keyboard.press('Tab');
    const focus = await page.evaluate(() => {
      const element = document.activeElement;
      const style = getComputedStyle(element);
      return {
        name: element.id || element.textContent.trim().replace(/\s+/g, ' ').slice(0, 85),
        tag: element.tagName,
        outline: style.outlineStyle,
        overflow: element.scrollWidth - element.clientWidth,
      };
    });
    if (focus.tag === 'BODY') break;
    sequence.push({ name: focus.name, tag: focus.tag, outline: focus.outline });
    if (focus.tag === 'SUMMARY') {
      await page.keyboard.press('Enter');
      checks.push({ disclosure: focus.name, opened: await page.locator('details[open]').count() > 0 });
    }
    if (focus.overflow > 0 && focus.tag === 'DIV') {
      await page.keyboard.press('End');
      await page.keyboard.press('ArrowRight');
      checks.push({ scroll: focus.name, moved: await page.evaluate(() => new Promise(resolve => {
        setTimeout(() => resolve(document.activeElement.scrollLeft > 0), 140);
      })) });
    }
  }
  return { sequence, checks };
}

async function main() {
  await fs.mkdir(out, { recursive: true });
  // Refuse to overwrite a file that the caller placed beside the showcase.
  await (await fs.open(suppliedPath, 'wx')).close();
  const generation = spawnSync('python3', [
    '-B', 'showcase/build.py', '--csv', `${fixture}/timings-1.csv`,
    '--metadata', `${fixture}/metadata-1.txt`, '--output', suppliedPath,
  ], { cwd: root, stdio: 'inherit' });
  if (generation.status !== 0) {
    await fs.rm(suppliedPath);
    throw new Error('Could not build a local supplied-input test view');
  }
  const browser = await chromium.launch({
    executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    args: ['--disable-background-networking', '--no-default-browser-check'],
  }).catch(async error => {
    await fs.rm(suppliedPath);
    throw error;
  });
  const records = [];
  const keyboard = [];
  const variants = [];
  const report = { browser: browser.version(), records, keyboard, variants };
  try {
    for (const [width, height] of screen) {
      for (const colorScheme of modes) {
        const contextOptions = {
          viewport: { width, height }, deviceScaleFactor: 2, colorScheme, reducedMotion: 'reduce',
          hasTouch: width < 1000,
        };
        for (const [filename, pageStates] of Object.entries(states)) {
          const url = pathToFileURL(path.join(root, 'showcase', filename)).href;
          for (const [state, anchor, metric, capture] of pageStates) {
            const noScripts = state === 'scripts-disabled';
            const context = await browser.newContext({ ...contextOptions, javaScriptEnabled: !noScripts });
            await context.route(/^https?:/, route => route.abort());
            const page = await context.newPage();
            const errors = [];
            page.on('pageerror', error => errors.push(error.message));
            try {
              await page.goto(url);
              if (metric) await page.locator('#metric').selectOption(metric);
              if (capture) await page.locator('#capture').selectOption(capture);
              if (anchor) {
                const target = page.locator(anchor);
                const isDetails = await target.evaluate(element => element.tagName === 'DETAILS');
                if (isDetails) await target.locator('summary').click();
                await target.evaluate(element => {
                  element.scrollIntoView({ block: 'start' });
                  window.scrollBy(0, -16);
                });
                await page.mouse.move(0, 0);
              }
              await page.evaluate(() => document.fonts.ready);
              const name = filename.replace('.html', '');
              const file = `${name}--${state}--${width}x${height}--${colorScheme}.png`;
              await page.screenshot({ path: path.join(out, file), animations: 'disabled', caret: 'hide' });
              const record = { page: filename, state, width, height, colorScheme, file, errors };
              if (noScripts) {
                record.noScriptCopy = await page.locator('noscript').innerText();
                record.visibleSelects = await page.locator('select:visible').count();
                record.documentOverflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
              } else {
                Object.assign(record, await inspect(page));
              }
              records.push(record);
              ensure(errors.length === 0, `${filename} ${state}: ${errors.join(', ')}`);
              if (state === 'overview' && width === 390 && colorScheme === 'dark') {
                keyboard.push({ page: filename, ...await checkKeyboard(page) });
              }
              if (state === 'overview' && width === 1440 && colorScheme === 'dark' &&
                  await page.locator('#metric').count()) {
                variants.push({ page: filename, combinations: await checkCombinations(page) });
              }
            } finally {
              await context.close();
            }
          }
        }
        console.log(`${stage} ${width}×${height} ${colorScheme}: captured ${records.length} screens cumulatively`);
      }
    }
  } finally {
    await browser.close().finally(() => fs.rm(suppliedPath, { force: true }));
  }
  await fs.writeFile(path.join(out, 'checks.json'), JSON.stringify(report, null, 2) + '\n');
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
