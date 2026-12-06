const chromiumCaptureFailure = /^(?:page\.screenshot: )?Protocol error \(Page\.captureScreenshot\): Unable to capture screenshot(?:\r?\n|$)/;

export async function captureScreenshot(page, label) {
  const options = { animations: 'disabled', caret: 'hide' };
  try {
    return await page.screenshot(options);
  } catch (error) {
    if (!(error instanceof Error) || !chromiumCaptureFailure.test(error.message)) throw error;
    console.warn(`${label}: Chromium could not capture the screenshot. Retrying once.`);
    return page.screenshot(options);
  }
}
