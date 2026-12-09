const { defineConfig } = require('@playwright/test');

module.exports = defineConfig({
  testDir: './tests/explorer',
  outputDir: './build/explorer-test-results',
  workers: 1,
  use: { channel: 'chrome', offline: true, trace: 'on', reducedMotion: 'reduce' },
  projects: [
    { name: 'desktop', use: { viewport: { width: 1440, height: 900 } } },
    { name: 'phone', use: { viewport: { width: 390, height: 844 }, hasTouch: true } },
  ],
});
