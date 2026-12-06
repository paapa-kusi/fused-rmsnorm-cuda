import assert from 'node:assert/strict';
import { test } from 'node:test';

import { captureScreenshot } from './screenshot.mjs';

const nativeFailure = () => new Error(
  'page.screenshot: Protocol error (Page.captureScreenshot): Unable to capture screenshot\nCall log:',
);

test('retries the native capture failure once on the same page with the same options', async () => {
  const expected = Buffer.from('screenshot fixture');
  let calls = 0;
  const page = {
    async screenshot(options) {
      assert.equal(this, page);
      assert.deepEqual(options, { animations: 'disabled', caret: 'hide' });
      if (++calls === 1) throw nativeFailure();
      return expected;
    },
  };

  assert.equal(await captureScreenshot(page, 'fixture current'), expected);
  assert.equal(calls, 2);
});

test('propagates the second failure without another retry', async () => {
  const persistentFailure = nativeFailure();
  let calls = 0;
  const page = {
    async screenshot() {
      if (++calls === 1) throw nativeFailure();
      throw persistentFailure;
    },
  };

  await assert.rejects(captureScreenshot(page, 'fixture reference'), error => error === persistentFailure);
  assert.equal(calls, 2);
});

test('propagates other screenshot failures on the first attempt', async () => {
  const failure = new Error('page.screenshot: Protocol error (Page.captureScreenshot): Target closed');
  let calls = 0;
  const page = {
    async screenshot() {
      calls += 1;
      throw failure;
    },
  };

  await assert.rejects(captureScreenshot(page, 'fixture current'), error => error === failure);
  assert.equal(calls, 1);
});
