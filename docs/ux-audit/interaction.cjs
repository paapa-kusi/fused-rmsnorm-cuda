const { chromium } = require('playwright');
const { pathToFileURL } = require('node:url');
const path = require('node:path');
const fs = require('node:fs/promises');

async function main() {
  if (!process.argv[2]) throw new Error('Pass the extracted baseline directory');
  const browser = await chromium.launch({
    executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    args: ['--disable-background-networking'],
  });
  const results = {};
  try {
    for (const [stage, repo] of [['before', process.argv[2]], ['after', process.cwd()]]) {
      const profile = await browser.newContext({
        viewport: { width: 390, height: 844 }, deviceScaleFactor: 2,
        hasTouch: true, colorScheme: 'dark', reducedMotion: 'reduce',
      });
      const screen = await profile.newPage();
      const url = (file) => pathToFileURL(path.join(repo, 'showcase', file)).href;
      await screen.goto(url('index.html'));
      await screen.keyboard.press('Tab');
      const skipOutline = await screen.locator('.skip').evaluate(el => getComputedStyle(el).outlineStyle);
      await screen.keyboard.press('Enter');
      const skipFocus = await screen.evaluate(() => ({ hash: location.hash, id: document.activeElement.id }));
      const select = await screen.locator('#metric').evaluate(el => {
        const { borderColor, backgroundColor } = getComputedStyle(el);
        const panelColor = getComputedStyle(el.closest('.comparison')).backgroundColor;
        return { borderColor, backgroundColor, panelColor };
      });
      await Promise.all([
        screen.waitForURL(url('measured.html')),
        screen.locator('.evidence-nav a[href="measured.html"]').tap(),
      ]);
      const measurementNav = screen.url() === url('measured.html');
      await screen.locator('summary').tap();
      const method = await screen.locator('details').getAttribute('open') !== null;
      const rawTargets = await screen.locator('#raw-evidence a').evaluateAll(links => links.map(el => {
        const { width, height } = el.getBoundingClientRect();
        return { text: el.textContent, width, height };
      }));
      await screen.goto(url('warp-intervention.html'));
      const touchNav = await screen.locator('nav a').evaluateAll(links => links.map(el => ({
        text: el.textContent,
        height: el.getBoundingClientRect().height,
      })));
      await Promise.all([
        screen.waitForURL(url('fusion-crossover.html')),
        screen.locator('nav a[href="fusion-crossover.html"]').tap(),
      ]);
      const crossoverNav = screen.url() === url('fusion-crossover.html');
      const detail = screen.locator('details').first();
      await detail.locator('summary').tap();
      const table = detail.locator('.table-scroll');
      await table.scrollIntoViewIfNeeded();
      const rect = await table.boundingBox();
      const cdp = await profile.newCDPSession(screen);
      const x = Math.round(rect.x + rect.width * .8);
      const y = Math.max(30, Math.round(rect.y + 70));
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x, y }] });
      for (let n = 1; n <= 8; n++) {
        await cdp.send('Input.dispatchTouchEvent', {
          type: 'touchMove', touchPoints: [{ x: x - 18 * n, y }],
        });
      }
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
      const swipeScrollLeft = await table.evaluate(el => el.scrollLeft);
      const tableName = await table.getAttribute('aria-label');
      await screen.setViewportSize({ width: 1440, height: 900 });
      await screen.goto(url('index.html'));
      const desktop = await screen.locator('h1').evaluate(el => ({
        height: el.getBoundingClientRect().height,
        lineHeight: parseFloat(getComputedStyle(el).lineHeight),
      }));
      results[stage] = { skipOutline, skipFocus, measurementNav, method, rawTargets, select,
        touchNav, crossoverNav, tableName, swipeScrollLeft, desktop };
      await profile.close();
    }
  } finally {
    await browser.close();
  }
  await fs.writeFile('docs/ux-audit/interaction.json', JSON.stringify(results, null, 2) + '\n');
  console.log(JSON.stringify(results, null, 2));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
