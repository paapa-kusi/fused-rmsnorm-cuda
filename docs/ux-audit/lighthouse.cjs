// Lighthouse navigation uses a Puppeteer page connected to Chrome over a pipe.
const { writeFile } = require('node:fs/promises');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const puppeteer = require('puppeteer-core');

const stage = process.argv[2];
if (stage !== 'before' && stage !== 'after') throw new Error('Use lighthouse.cjs before or after');
const pages = ['index', 'measured', 'fusion-crossover', 'dispatch-holdout', 'warp-intervention'];

async function main() {
  const { navigation, snapshot } = await import(pathToFileURL(require.resolve('lighthouse')).href);
  const browser = await puppeteer.launch({
    executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    pipe: true,
    args: ['--disable-background-networking', '--no-default-browser-check'],
  });
  const report = [];
  try {
    for (const name of pages) {
      const page = await browser.newPage();
      try {
        const url = pathToFileURL(path.join(__dirname, `../../showcase/${name}.html`)).href;
        let navigationError;
        try {
          await navigation(page, url, {
            flags: { onlyCategories: ['accessibility', 'best-practices', 'seo'], logLevel: 'error' },
          });
        } catch (error) {
          navigationError = error.message;
        }
        await page.setViewport({ width: 390, height: 844, deviceScaleFactor: 2, hasTouch: true });
        await page.goto(url);
        const result = await snapshot(page, { flags: { onlyCategories: ['accessibility'] } });
        const { lighthouseVersion, categories, audits, runtimeError, runWarnings } = result.lhr;
        report.push({
          page: name,
          lighthouseVersion,
          navigationError,
          scores: Object.fromEntries(Object.values(categories).map(category => [category.id, category.score])),
          details: Object.values(audits).filter(audit => audit.score === 0 || audit.errorMessage)
            .map(({ id, title, errorMessage, details: auditDetails }) => ({
              id, title, errorMessage, nodes: auditDetails?.items?.map(item => item.node).filter(Boolean),
            })),
          runtimeError,
          runWarnings,
        });
      } catch (error) {
        report.push({ page: name, error: error.message });
      } finally {
        await page.close();
      }
      console.log(`${stage}: Lighthouse ${name}`);
    }
  } finally {
    await browser.close();
  }
  await writeFile(path.join(__dirname, stage, 'lighthouse.json'), JSON.stringify(report, null, 2) + '\n');
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
