const { test, expect } = require('@playwright/test');

async function unlock(page) {
  await page.goto('/');
  await expect(page.locator('#keyPanel')).toBeVisible();
  await page.fill('#apiKeyInput', 'test-key');
  await page.click('#saveKeyBtn');
  await page.waitForFunction(
    () => document.querySelectorAll('#voiceSelect option').length > 0,
    null,
    { timeout: 15000 }
  );
  await expect(page.locator('#keyPanel')).toBeHidden();
}

function wavBuffer(seconds = 1.0, freq = 220, sampleRate = 24000, amp = 8000) {
  const n = Math.floor(seconds * sampleRate);
  const dataSize = n * 2;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(dataSize, 40);
  for (let i = 0; i < n; i++) {
    const sample = Math.round(Math.sin((2 * Math.PI * freq * i) / sampleRate) * amp);
    buf.writeInt16LE(sample, 44 + i * 2);
  }
  return buf;
}

function multiSegmentWavBuffer(sampleRate = 24000) {
  // 15s multi-segment WAV: 3s tram (130 Hz quiet), 1s gap, 3s nhan (330 Hz loud), 1s gap, 3s nhanh (400 Hz), 4s ke
  const parts = [
    { sec: 3.0, freq: 130, amp: 3500 },
    { sec: 1.0, freq: 0, amp: 0 },
    { sec: 3.0, freq: 330, amp: 14000 },
    { sec: 1.0, freq: 0, amp: 0 },
    { sec: 3.0, freq: 400, amp: 10000 },
    { sec: 1.0, freq: 0, amp: 0 },
    { sec: 3.0, freq: 210, amp: 7000 },
  ];
  const totalSamples = parts.reduce((acc, p) => acc + Math.floor(p.sec * sampleRate), 0);
  const dataSize = totalSamples * 2;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(dataSize, 40);
  let offset = 0;
  for (const p of parts) {
    const n = Math.floor(p.sec * sampleRate);
    for (let i = 0; i < n; i++) {
      const val = p.amp > 0 ? Math.round(Math.sin((2 * Math.PI * p.freq * i) / sampleRate) * p.amp) : 0;
      buf.writeInt16LE(val, 44 + (offset + i) * 2);
    }
    offset += n;
  }
  return buf;
}

function presetLocator(page) {
  return page
    .locator('#tab-read #presetSelect')
    .or(page.locator('#tab-read').getByLabel(/thể loại|preset/i))
    .first();
}

function intensityLocator(page) {
  return page
    .locator('#tab-read #intensityInput')
    .or(page.locator('#tab-read').getByLabel(/cường độ|intensity/i))
    .first();
}

function intensityValueLocator(page) {
  return page
    .locator('#tab-read #intensityValue, #tab-read label:has(#intensityInput) span, #tab-read [data-intensity-value]')
    .first();
}

function emotionToolbarButtons(page) {
  return page
    .locator('#tab-read #emotionToolbar button, #tab-read button[data-emo-tag], #tab-read button[data-tag]');
}

async function setRangeValue(locator, val) {
  await locator.evaluate((el, v) => {
    el.value = String(v);
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  }, val);
}

function trackPageErrors(page) {
  const errors = [];
  page.on('pageerror', (err) => errors.push(err.message || String(err)));
  return errors;
}

async function ensureCustomVoice(page, name) {
  const resp = await page.request.post('/v1/voices', {
    headers: { Authorization: 'Bearer test-key' },
    multipart: {
      name,
      consent: 'true',
      ref_text: 'Xin chào, đây là giọng thử nghiệm v0.4.',
      gender: 'female',
      region: 'Bắc',
      file: {
        name: `${name}.wav`,
        mimeType: 'audio/wav',
        buffer: wavBuffer(1.2, 240),
      },
    },
  });
  expect([200, 201, 409]).toContain(resp.status());
}

async function openEmotionPanelForVoice(page, voiceName) {
  await page.click('button[data-tab="library"]');
  const row = page.locator('#libraryBody tr', { hasText: voiceName }).first();
  await expect(row).toBeVisible({ timeout: 10000 });
  const emoBtn = row
    .locator('button[data-action="emotions"]')
    .or(row.getByRole('button', { name: /cảm xúc|sắc thái|emotion/i }))
    .first();
  await expect(emoBtn).toBeVisible();
  await emoBtn.click();
  const panel = page.locator('#emotionBankPanel, .emotion-bank-panel').first();
  await expect(panel).toBeVisible();
  return { row, panel };
}

test.describe('TQD-VoiceStudio v0.4 Web UI (Tiers 1–4)', () => {
  test('T1-F9-01 Preset dropdown exposes 5 presets and sends preset in /v1/audio/speech', async ({ page }) => {
    const errors = trackPageErrors(page);
    await unlock(page);

    const preset = presetLocator(page);
    await expect(preset).toBeVisible();

    const optionValues = await preset.locator('option').evaluateAll((opts) =>
      opts.map((o) => o.value)
    );
    for (const expected of ['story', 'youtube', 'podcast', 'news', 'manual']) {
      expect(optionValues).toContain(expected);
    }

    await preset.selectOption('youtube');
    await page.fill('#inputText', 'Đây là đoạn giới thiệu kênh YouTube rất hấp dẫn.');

    const reqPromise = page.waitForRequest(
      (r) => r.url().endsWith('/v1/audio/speech') && r.method() === 'POST'
    );
    const respPromise = page.waitForResponse(
      (r) => r.url().endsWith('/v1/audio/speech') && r.status() === 200
    );
    await page.click('#speakBtn');
    const req = await reqPromise;
    await respPromise;

    expect(req.postDataJSON()).toMatchObject({ preset: 'youtube' });
    await expect(page.locator('#resultPanel')).toBeVisible();
    await page.waitForFunction(() => {
      const a = document.querySelector('#resultAudio');
      return a && a.src.startsWith('blob:') && a.duration > 0;
    });
    expect(errors).toEqual([]);
  });

  test('T1-F9-02 Intensity slider updates label and sends intensity in /v1/audio/speech', async ({ page }) => {
    const errors = trackPageErrors(page);
    await unlock(page);

    const slider = intensityLocator(page);
    await expect(slider).toBeVisible();
    await setRangeValue(slider, 0.85);

    const valEl = intensityValueLocator(page);
    await expect(valEl).toContainText(/0\.85/);

    await page.fill('#inputText', 'Thử nghiệm cường độ biểu cảm ở mức 0.85.');
    const reqPromise = page.waitForRequest(
      (r) => r.url().endsWith('/v1/audio/speech') && r.method() === 'POST'
    );
    const respPromise = page.waitForResponse(
      (r) => r.url().endsWith('/v1/audio/speech') && r.status() === 200
    );
    await page.click('#speakBtn');
    const body = (await reqPromise).postDataJSON();
    await respPromise;

    expect(body.intensity).toBeCloseTo(0.85, 2);
    expect(errors).toEqual([]);
  });

  test('T1-F9-03 Quick emotion toolbar inserts emotion tags at cursor next to [pause:N]', async ({ page }) => {
    const errors = trackPageErrors(page);
    await unlock(page);

    const btns = emotionToolbarButtons(page);
    const count = await btns.count();
    expect(count).toBeGreaterThanOrEqual(5);

    await page.fill('#inputText', 'Xin chào mọi người');
    await page.locator('#inputText').evaluate((el) => el.setSelectionRange(9, 9));

    const tramBtn = page
      .locator('#tab-read button[data-emo-tag*="tram"], #tab-read button[data-emo-tag*="trầm"], #tab-read #emotionToolbar button')
      .filter({ hasText: /trầm|tram/i })
      .first();
    await expect(tramBtn).toBeVisible();
    await tramBtn.click();

    const value = await page.locator('#inputText').inputValue();
    expect(value.slice(0, 9)).toBe('Xin chào ');
    expect(value.slice(9)).toMatch(/^\[(trầm|emo:tram[^\]]*)\]/i);
    expect(value).toContain('mọi người');
    await expect(page.locator('#wordCount')).not.toHaveText('0 từ');
    expect(errors).toEqual([]);
  });

  test('T1-F9-04 Library tab shows emotion count badge and supports Emotion Bank upload & delete', async ({ page }) => {
    const errors = trackPageErrors(page);
    const voiceName = 'vi-e2e-bank-ui';
    await ensureCustomVoice(page, voiceName);
    await unlock(page);

    const { row, panel } = await openEmotionPanelForVoice(page, voiceName);
    await expect(row).toContainText(/0\s*sắc thái/i);

    const emoSelect = panel.locator('#emoSelect, select[name="emotion"]').first();
    const emoFile = panel.locator('#emoFile, input[type="file"]').first();
    const emoTranscript = panel.locator('#emoTranscript, input[name="transcript"], textarea[name="transcript"]').first();
    const uploadBtn = panel
      .locator('#emoUploadBtn')
      .or(panel.getByRole('button', { name: /tải lên|lưu sắc thái|thêm/i }))
      .first();

    await expect(emoSelect).toBeVisible();
    await emoSelect.selectOption('tram');
    await emoFile.setInputFiles({
      name: 'tram_clip.wav',
      mimeType: 'audio/wav',
      buffer: wavBuffer(2.0, 145),
    });
    if ((await emoTranscript.count()) > 0) {
      await emoTranscript.fill('Đoạn đọc giọng trầm ấm.');
    }

    const postResp = page.waitForResponse(
      (r) =>
        r.url().includes(`/v1/voices/${encodeURIComponent(voiceName)}/emotions`) &&
        r.request().method() === 'POST' &&
        (r.status() === 200 || r.status() === 201)
    );
    await uploadBtn.click();
    await postResp;

    await expect(panel).toContainText(/tram/i);
    await expect(row).toContainText(/1\s*sắc thái/i);

    const delBtn = panel
      .locator('button[data-action="delete-emo"][data-emo="tram"], button[data-action="delete-emo"]')
      .first();
    await expect(delBtn).toBeVisible();
    page.once('dialog', (d) => d.accept());
    const delResp = page.waitForResponse(
      (r) =>
        r.url().includes(`/v1/voices/${encodeURIComponent(voiceName)}/emotions/tram`) &&
        r.request().method() === 'DELETE' &&
        r.status() === 200
    );
    await delBtn.click();
    await delResp;

    await expect(row).toContainText(/0\s*sắc thái/i);
    expect(errors).toEqual([]);
  });

  test('T1-F9-05 Library tab Auto-Miner mines candidates from long WAV and saves to bank', async ({ page }) => {
    const errors = trackPageErrors(page);
    const voiceName = 'vi-e2e-miner-ui';
    await ensureCustomVoice(page, voiceName);
    await unlock(page);

    const { row, panel } = await openEmotionPanelForVoice(page, voiceName);
    const mineFile = panel.locator('#mineFile').first();
    const mineBtn = panel
      .locator('#mineBtn')
      .or(panel.getByRole('button', { name: /quét|tìm sắc thái|mine/i }))
      .first();

    await expect(mineFile).toBeVisible();
    await mineFile.setInputFiles({
      name: 'long_sample.wav',
      mimeType: 'audio/wav',
      buffer: multiSegmentWavBuffer(),
    });

    const mineRespPromise = page.waitForResponse(
      (r) =>
        r.url().includes(`/v1/voices/${encodeURIComponent(voiceName)}/emotions/mine`) &&
        r.request().method() === 'POST' &&
        r.status() === 200
    );
    await mineBtn.click();
    const mineResp = await mineRespPromise;
    const mineJson = await mineResp.json();
    expect(Array.isArray(mineJson.candidates)).toBe(true);
    expect(mineJson.candidates.length).toBeGreaterThan(0);

    const resultsBox = panel.locator('#mineResults, .mine-results').first();
    await expect(resultsBox).toBeVisible();
    const saveCandBtn = resultsBox
      .locator('button[data-action="save-candidate"]')
      .or(resultsBox.getByRole('button', { name: /lưu|chọn/i }))
      .first();
    await expect(saveCandBtn).toBeVisible();

    const saveResp = page.waitForResponse(
      (r) =>
        r.url().includes(`/v1/voices/${encodeURIComponent(voiceName)}/emotions`) &&
        !r.url().endsWith('/mine') &&
        r.request().method() === 'POST' &&
        (r.status() === 200 || r.status() === 201)
    );
    await saveCandBtn.click();
    await saveResp;
    await expect(row).toContainText(/1\s*sắc thái/i);
    expect(errors).toEqual([]);
  });

  test('T1-F9-06 Jobs tab "Đọc lại đoạn này" rerenders segment and updates audio', async ({ page }) => {
    const errors = trackPageErrors(page);
    await unlock(page);

    await page.fill('#inputText', '[trầm] Đoạn một của kịch bản.\n\nĐoạn hai của kịch bản.');
    await page.check('#subtitlesInput');
    await page.check('#backgroundJobInput');
    const jobRespPromise = page.waitForResponse(
      (r) => r.url().endsWith('/v1/jobs') && r.request().method() === 'POST'
    );
    await page.click('#speakBtn');
    const createdJob = await (await jobRespPromise).json();

    await expect(page.locator('#tab-jobs')).toHaveClass(/active/);
    const jobItem = page.locator(`.job-item[data-job-id="${createdJob.id}"]`);
    await expect(jobItem.locator('.badge')).toHaveText('done', { timeout: 20000 });

    const segRow = jobItem.locator('.job-segment[data-seg-idx="0"], .job-segment').first();
    await expect(segRow).toBeVisible();
    const retakeBtn = segRow
      .locator('button[data-action="rerender"]')
      .or(segRow.getByRole('button', { name: /đọc lại đoạn này/i }))
      .first();
    await expect(retakeBtn).toBeVisible();

    const emoPicker = segRow.locator('select[data-field="emotion"], select.seg-emotion, select').first();
    await expect(emoPicker).toBeVisible();
    await emoPicker.selectOption('nhanh');

    const rerenderRespPromise = page.waitForResponse(
      (r) => /\/v1\/jobs\/[^/]+\/segments\/\d+\/rerender$/.test(r.url()) && r.status() === 200
    );
    await retakeBtn.click();
    const confirmBtn = jobItem.getByRole('button', { name: /xác nhận|áp dụng|rerender/i });
    if ((await confirmBtn.count()) > 0 && (await confirmBtn.first().isVisible())) {
      await confirmBtn.first().click();
    }
    const rerenderResp = await rerenderRespPromise;
    const updatedJob = await rerenderResp.json();
    expect(updatedJob.segments[0].emotion).toBe('nhanh');

    await expect(segRow).toContainText(/nhanh/i);
    await jobItem.locator('button[data-action="play"]').click();
    await expect.poll(
      () => jobItem.locator('audio').evaluate((a) => Boolean(a && a.src.startsWith('blob:') && a.duration > 0)),
      { timeout: 10000 }
    ).toBe(true);
    expect(errors).toEqual([]);
  });

  test('T2-F9-01 Empty #inputText with preset selected shows #speakError and sends 0 speech requests', async ({ page }) => {
    const errors = trackPageErrors(page);
    await unlock(page);

    await expect(presetLocator(page)).toBeVisible();
    await presetLocator(page).selectOption('podcast');
    await page.fill('#inputText', '   ');

    let requests = 0;
    page.on('request', (r) => {
      if (r.url().includes('/v1/audio/speech')) requests += 1;
    });

    await page.click('#speakBtn');
    await expect(page.locator('#speakError')).not.toHaveText('');
    await page.waitForTimeout(300);
    expect(requests).toBe(0);
    expect(errors).toEqual([]);
  });

  test('T2-F9-02 Intensity slider boundary values 0 and 1 are sent verbatim', async ({ page }) => {
    const errors = trackPageErrors(page);
    await unlock(page);

    const slider = intensityLocator(page);
    await expect(slider).toBeVisible();

    for (const bound of [0, 1]) {
      await setRangeValue(slider, bound);
      await page.fill('#inputText', `Kiểm tra biên cường độ ${bound}.`);
      const reqPromise = page.waitForRequest(
        (r) => r.url().endsWith('/v1/audio/speech') && r.method() === 'POST'
      );
      const respPromise = page.waitForResponse(
        (r) => r.url().endsWith('/v1/audio/speech') && r.status() === 200
      );
      await page.click('#speakBtn');
      const body = (await reqPromise).postDataJSON();
      await respPromise;
      expect(body.intensity).toBe(bound);
    }
    expect(errors).toEqual([]);
  });

  test('T2-F9-03 Corrupt audio upload in Emotion Bank renders error cleanly without crashing', async ({ page }) => {
    const errors = trackPageErrors(page);
    const voiceName = 'vi-e2e-bank-bad';
    await ensureCustomVoice(page, voiceName);
    await unlock(page);

    const { panel } = await openEmotionPanelForVoice(page, voiceName);
    const emoSelect = panel.locator('#emoSelect, select[name="emotion"]').first();
    const emoFile = panel.locator('#emoFile, input[type="file"]').first();
    const uploadBtn = panel
      .locator('#emoUploadBtn')
      .or(panel.getByRole('button', { name: /tải lên|lưu sắc thái|thêm/i }))
      .first();

    await expect(emoSelect).toBeVisible();
    await emoSelect.selectOption('tram');
    await emoFile.setInputFiles({
      name: 'corrupt.wav',
      mimeType: 'audio/wav',
      buffer: Buffer.from('not-a-valid-wav-file', 'utf8'),
    });

    const respPromise = page.waitForResponse(
      (r) =>
        r.url().includes(`/v1/voices/${encodeURIComponent(voiceName)}/emotions`) &&
        r.request().method() === 'POST'
    );
    await uploadBtn.click();
    const resp = await respPromise;
    expect(resp.status()).toBe(400);
    await expect(panel.locator('#emoStatus.error-text')).not.toHaveText('');
    expect(errors).toEqual([]);
  });

  test('T2-F9-04 Rerender 409 server error surfaces error message without breaking Jobs UI', async ({ page }) => {
    const errors = trackPageErrors(page);
    await unlock(page);

    await page.fill('#inputText', 'Đoạn một kiểm tra lỗi retake.\n\nĐoạn hai kiểm tra lỗi retake.');
    await page.check('#backgroundJobInput');
    const jobRespPromise = page.waitForResponse(
      (r) => r.url().endsWith('/v1/jobs') && r.request().method() === 'POST'
    );
    await page.click('#speakBtn');
    const createdJob = await (await jobRespPromise).json();
    await expect(page.locator('#tab-jobs')).toHaveClass(/active/);
    const jobItem = page.locator(`.job-item[data-job-id="${createdJob.id}"]`);
    await expect(jobItem.locator('.badge')).toHaveText('done', { timeout: 20000 });

    const segRow = jobItem.locator('.job-segment[data-seg-idx="0"], .job-segment').first();
    const retakeBtn = segRow
      .locator('button[data-action="rerender"]')
      .or(segRow.getByRole('button', { name: /đọc lại đoạn này/i }))
      .first();
    await expect(retakeBtn).toBeVisible();

    await page.route('**/segments/*/rerender', async (route) => {
      await route.fulfill({
        status: 409,
        contentType: 'application/json',
        body: JSON.stringify({ detail: 'job chưa xong để đọc lại' }),
      });
    });

    await retakeBtn.click();
    const confirmBtn = jobItem.getByRole('button', { name: /xác nhận|áp dụng|rerender/i });
    if ((await confirmBtn.count()) > 0 && (await confirmBtn.first().isVisible())) {
      await confirmBtn.first().click();
    }

    await expect(jobItem.locator('.job-note.error-text')).toContainText(/chưa xong|409|lỗi/i);
    await expect(retakeBtn).toBeEnabled();
    expect(errors).toEqual([]);
  });

  test('T2-F9-05 390px mobile viewport with v0.4 Read, Emotion Bank, and Jobs open has no horizontal overflow', async ({ page }) => {
    const errors = trackPageErrors(page);
    await page.setViewportSize({ width: 390, height: 844 });
    await unlock(page);

    await expect(presetLocator(page)).toBeVisible();
    await expect(intensityLocator(page)).toBeVisible();
    await expect(emotionToolbarButtons(page).first()).toBeVisible();

    const readWidth = await page.evaluate(() => document.documentElement.scrollWidth);
    expect(readWidth).toBeLessThanOrEqual(395);

    const voiceName = 'vi-e2e-mobile-bank';
    await ensureCustomVoice(page, voiceName);
    await openEmotionPanelForVoice(page, voiceName);
    const libWidth = await page.evaluate(() => document.documentElement.scrollWidth);
    expect(libWidth).toBeLessThanOrEqual(395);

    await page.click('button[data-tab="read"]');
    await page.fill('#inputText', 'Đoạn một kiểm tra tràn màn hình mobile.\n\nĐoạn hai kiểm tra job.');
    await page.check('#backgroundJobInput');
    const jobRespPromise = page.waitForResponse(
      (r) => r.url().endsWith('/v1/jobs') && r.request().method() === 'POST'
    );
    await page.click('#speakBtn');
    const createdJob = await (await jobRespPromise).json();
    await expect(page.locator('#tab-jobs')).toHaveClass(/active/);
    const jobItem = page.locator(`.job-item[data-job-id="${createdJob.id}"]`);
    await expect(jobItem.locator('.badge')).toHaveText('done', { timeout: 20000 });
    await expect(jobItem.locator('.job-segment').first()).toBeVisible();
    const jobsWidth = await page.evaluate(() => document.documentElement.scrollWidth);
    expect(jobsWidth).toBeLessThanOrEqual(395);
    expect(errors).toEqual([]);
  });

  test('T2-F9-06 Forgetting API key causes 401 on Emotion Bank action and re-opens #keyPanel', async ({ page }) => {
    const errors = trackPageErrors(page);
    const voiceName = 'vi-e2e-auth-401';
    await ensureCustomVoice(page, voiceName);
    await unlock(page);

    await page.click('button[data-tab="library"]');
    await page.click('#keyBtn');
    await expect(page.locator('#keyPanel')).toBeVisible();
    await page.click('#forgetKeyBtn');
    await page.click('#keyBtn');
    await expect(page.locator('#keyPanel')).toBeHidden();

    const row = page.locator('#libraryBody tr', { hasText: voiceName }).first();
    const emoBtn = row
      .locator('button[data-action="emotions"]')
      .or(row.getByRole('button', { name: /cảm xúc|sắc thái|emotion/i }))
      .first();
    await expect(emoBtn).toBeVisible();
    const resp401 = page.waitForResponse(
      (r) => r.url().includes('/emotions') && r.status() === 401
    );
    await emoBtn.click();
    await resp401;

    await expect(page.locator('#keyPanel')).toBeVisible();
    expect(errors).toEqual([]);
  });

  test('T3-10 Preset + Intensity + Quick Emotion Toolbar route cleanly across Sync, Timed, and Job modes', async ({ page }) => {
    const errors = trackPageErrors(page);
    await unlock(page);

    await presetLocator(page).selectOption('podcast');
    await setRangeValue(intensityLocator(page), 0.8);
    await page.fill('#inputText', 'Đoạn tâm sự mở đầu. ');
    const tramBtn = emotionToolbarButtons(page).filter({ hasText: /trầm|tram/i }).first();
    await tramBtn.click();
    await page.locator('#inputText').fill(
      (await page.locator('#inputText').inputValue()) + ' Tiếp tục câu chuyện đêm khuya.'
    );

    // (a) Sync
    const syncReq = page.waitForRequest((r) => r.url().endsWith('/v1/audio/speech'));
    await page.click('#speakBtn');
    expect((await syncReq).postDataJSON()).toMatchObject({ preset: 'podcast', intensity: 0.8 });
    await expect(page.locator('#resultPanel')).toBeVisible();

    // (b) Timed
    await page.check('#subtitlesInput');
    const timedReq = page.waitForRequest((r) => r.url().endsWith('/v1/audio/speech/timed'));
    await page.click('#speakBtn');
    expect((await timedReq).postDataJSON()).toMatchObject({ preset: 'podcast', intensity: 0.8 });
    await expect(page.locator('#downloadSrtBtn')).toBeVisible();
    await expect(page.locator('#downloadVttBtn')).toBeVisible();

    // (c) Job
    await page.check('#backgroundJobInput');
    const jobReq = page.waitForRequest((r) => r.url().endsWith('/v1/jobs'));
    await page.click('#speakBtn');
    expect((await jobReq).postDataJSON()).toMatchObject({ preset: 'podcast', intensity: 0.8 });
    await expect(page.locator('#tab-jobs')).toHaveClass(/active/);
    expect(errors).toEqual([]);
  });

  test('T3-11 Library Emotion Bank upload integrates with Read job and Jobs segment retake', async ({ page }) => {
    const errors = trackPageErrors(page);
    const voiceName = 'vi-e2e-pair-bank';
    await ensureCustomVoice(page, voiceName);
    await unlock(page);

    const { panel } = await openEmotionPanelForVoice(page, voiceName);
    await panel.locator('#emoSelect, select[name="emotion"]').first().selectOption('nhanh');
    await panel.locator('#emoFile, input[type="file"]').first().setInputFiles({
      name: 'nhanh.wav',
      mimeType: 'audio/wav',
      buffer: wavBuffer(1.5, 360),
    });
    const uploadBtn = panel
      .locator('#emoUploadBtn')
      .or(panel.getByRole('button', { name: /tải lên|lưu sắc thái|thêm/i }))
      .first();
    const upResp = page.waitForResponse((r) => r.url().includes('/emotions') && r.request().method() === 'POST');
    await uploadBtn.click();
    expect([200, 201]).toContain((await upResp).status());

    await page.click('button[data-tab="read"]');
    await page.locator(`.voice-row[data-voice="${voiceName}"]`).click();
    await page.fill('#inputText', 'Đoạn một bình thường.\n\nĐoạn hai cần đọc nhanh hơn.');
    await page.check('#backgroundJobInput');
    const jobRespPromise = page.waitForResponse(
      (r) => r.url().endsWith('/v1/jobs') && r.request().method() === 'POST'
    );
    await page.click('#speakBtn');
    const createdJob = await (await jobRespPromise).json();

    await expect(page.locator('#tab-jobs')).toHaveClass(/active/);
    const jobItem = page.locator(`.job-item[data-job-id="${createdJob.id}"]`);
    await expect(jobItem.locator('.badge')).toHaveText('done', { timeout: 20000 });
    const seg1 = jobItem.locator('.job-segment').nth(1);
    await expect(seg1).toBeVisible();
    const emoPicker = seg1.locator('select[data-field="emotion"], select.seg-emotion, select').first();
    await expect(emoPicker).toBeVisible();
    await emoPicker.selectOption('nhanh');
    const rerenderRespPromise = page.waitForResponse((r) => /\/segments\/1\/rerender$/.test(r.url()) && r.status() === 200);
    await seg1.locator('button[data-action="rerender"]').or(seg1.getByRole('button', { name: /đọc lại đoạn này/i })).first().click();
    const confirmBtn = jobItem.getByRole('button', { name: /xác nhận|áp dụng|rerender/i });
    if ((await confirmBtn.count()) > 0 && (await confirmBtn.first().isVisible())) {
      await confirmBtn.first().click();
    }
    const rerenderResp = await rerenderRespPromise;
    const updatedJob = await rerenderResp.json();
    expect(updatedJob.segments[1].emotion).toBe('nhanh');

    await jobItem.locator('button[data-action="play"]').click();
    await expect.poll(
      () => jobItem.locator('audio').evaluate((a) => Boolean(a && a.src.startsWith('blob:') && a.duration > 0)),
      { timeout: 10000 }
    ).toBe(true);
    expect(errors).toEqual([]);
  });

  test('T4-07 Web UI Phòng thu complete creative session (Library -> Read -> Job Retake -> Mobile 390px)', async ({ page }) => {
    const errors = trackPageErrors(page);
    const voiceName = 'vi-e2e-studio-session';
    await ensureCustomVoice(page, voiceName);
    await unlock(page);

    // 1. Library: add tram emotion clip
    const { row, panel } = await openEmotionPanelForVoice(page, voiceName);
    await expect(row).toContainText(/0\s*sắc thái/i);
    await panel.locator('#emoSelect, select[name="emotion"]').first().selectOption('tram');
    await panel.locator('#emoFile, input[type="file"]').first().setInputFiles({
      name: 'session_tram.wav',
      mimeType: 'audio/wav',
      buffer: wavBuffer(1.8, 135),
    });
    const upBtn = panel.locator('#emoUploadBtn').or(panel.getByRole('button', { name: /tải lên|lưu sắc thái|thêm/i })).first();
    const upDone = page.waitForResponse((r) => r.url().includes('/emotions') && r.request().method() === 'POST');
    await upBtn.click();
    expect([200, 201]).toContain((await upDone).status());
    await expect(row).toContainText(/1\s*sắc thái/i);

    // 2. Read tab: select voice, story preset, 0.85 intensity, toolbar + pause, job + subtitles
    await page.click('button[data-tab="read"]');
    await page.locator(`.voice-row[data-voice="${voiceName}"]`).click();
    await presetLocator(page).selectOption('story');
    await setRangeValue(intensityLocator(page), 0.85);
    await page.fill('#inputText', '');
    await emotionToolbarButtons(page).filter({ hasText: /trầm|tram/i }).first().click();
    const cur = await page.locator('#inputText').inputValue();
    await page.fill('#inputText', `${cur} Đêm nay trời nhiều sao.`);
    await page.fill('#pauseSeconds', '1.0');
    await page.click('#insertPauseBtn');
    const withPause = await page.locator('#inputText').inputValue();
    await page.fill('#inputText', `${withPause}\n\nNgày mai mặt trời lại mọc rực rỡ!`);

    await page.check('#subtitlesInput');
    await page.check('#backgroundJobInput');
    const jobRespPromise = page.waitForResponse(
      (r) => r.url().endsWith('/v1/jobs') && r.request().method() === 'POST'
    );
    await page.click('#speakBtn');
    const createdJob = await (await jobRespPromise).json();

    // 3. Jobs tab: wait done, retake segment 0 -> nhanh, play + verify SRT/VTT
    await expect(page.locator('#tab-jobs')).toHaveClass(/active/);
    const jobItem = page.locator(`.job-item[data-job-id="${createdJob.id}"]`);
    await expect(jobItem.locator('.badge')).toHaveText('done', { timeout: 20000 });

    const seg0 = jobItem.locator('.job-segment').first();
    await expect(seg0).toBeVisible();
    const segEmo = seg0.locator('select[data-field="emotion"], select.seg-emotion, select').first();
    await expect(segEmo).toBeVisible();
    await segEmo.selectOption('nhanh');
    const retakeDonePromise = page.waitForResponse((r) => /\/segments\/0\/rerender$/.test(r.url()) && r.status() === 200);
    await seg0.locator('button[data-action="rerender"]').or(seg0.getByRole('button', { name: /đọc lại đoạn này/i })).first().click();
    const confirmBtn = jobItem.getByRole('button', { name: /xác nhận|áp dụng|rerender/i });
    if ((await confirmBtn.count()) > 0 && (await confirmBtn.first().isVisible())) {
      await confirmBtn.first().click();
    }
    const retakeDone = await retakeDonePromise;
    const updatedJob = await retakeDone.json();
    expect(updatedJob.segments[0].emotion).toBe('nhanh');

    await expect(jobItem.locator('button[data-action="srt"]')).toBeVisible();
    await expect(jobItem.locator('button[data-action="vtt"]')).toBeVisible();
    await jobItem.locator('button[data-action="play"]').click();
    await expect.poll(
      () => jobItem.locator('audio').evaluate((a) => Boolean(a && a.src.startsWith('blob:') && a.duration > 0)),
      { timeout: 10000 }
    ).toBe(true);

    // 4. Mobile 390px viewport overflow check
    await page.setViewportSize({ width: 390, height: 844 });
    const mobileWidth = await page.evaluate(() => document.documentElement.scrollWidth);
    expect(mobileWidth).toBeLessThanOrEqual(395);
    expect(errors).toEqual([]);
  });

  test('T5-01 Job rating clears stale rerender .error-text and adds .error-text on rating 500', async ({ page }) => {
    const errors = trackPageErrors(page);
    await unlock(page);

    await page.fill('#inputText', 'Đoạn một kiểm tra note.\n\nĐoạn hai kiểm tra note.');
    await page.check('#backgroundJobInput');
    const jobRespPromise = page.waitForResponse(
      (r) => r.url().endsWith('/v1/jobs') && r.request().method() === 'POST'
    );
    await page.click('#speakBtn');
    const createdJob = await (await jobRespPromise).json();
    await expect(page.locator('#tab-jobs')).toHaveClass(/active/);
    const jobItem = page.locator(`.job-item[data-job-id="${createdJob.id}"]`);
    await expect(jobItem.locator('.badge')).toHaveText('done', { timeout: 20000 });

    await page.route('**/segments/*/rerender', async (route) => {
      await route.fulfill({
        status: 409,
        contentType: 'application/json',
        body: JSON.stringify({ detail: 'job chưa xong để đọc lại' }),
      });
    });

    await jobItem.locator('button[data-action="rerender"]').first().click();
    await expect(jobItem.locator('.job-note.error-text')).toContainText(/chưa xong|409/i);

    await jobItem.locator('button[data-action="rate-up"]').click();
    await expect(jobItem.locator('.job-note')).toContainText('Đã gửi đánh giá.');
    await expect(jobItem.locator('.job-note.error-text')).toHaveCount(0);

    await page.route('**/v1/ratings', async (route) => {
      await route.fulfill({
        status: 500,
        contentType: 'application/json',
        body: JSON.stringify({ detail: 'db error' }),
      });
    });
    await jobItem.locator('button[data-action="rate-down"]').click();
    await expect(jobItem.locator('.job-note.error-text')).toContainText(/db error/i);
    expect(errors).toEqual([]);
  });

  test('T5-02 Background job polling preserves unsaved segment edits on done jobs', async ({ page }) => {
    const errors = trackPageErrors(page);
    await unlock(page);

    let pollCount = 0;
    await page.route('**/v1/jobs', async (route) => {
      if (route.request().method() !== 'GET') {
        await route.continue();
        return;
      }
      pollCount += 1;
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          object: 'list',
          data: [
            {
              id: 'job-running-1',
              status: 'running',
              segments_done: 1,
              segments_total: 2,
              progress: 0.5,
            },
            {
              id: 'job-done-1',
              status: 'done',
              segments_done: 2,
              segments_total: 2,
              progress: 1.0,
              history_id: 'hist-done-1',
              audio_url: '/v1/jobs/job-done-1/audio',
              segments: [
                { idx: 0, voice: 'Alpha', text: 'Đoạn một.', emotion: 'ke', speed: 1.0, start_s: 0.0, end_s: 0.5 },
                { idx: 1, voice: 'Alpha', text: 'Đoạn hai.', emotion: 'tram', speed: 1.0, start_s: 0.98, end_s: 1.5 },
              ],
            },
          ],
        }),
      });
    });

    await page.click('button[data-tab="jobs"]');
    const doneItem = page.locator('.job-item[data-job-id="job-done-1"]');
    await expect(doneItem).toBeVisible();
    const emoSel = doneItem.locator('.job-segment[data-seg-idx="0"] select[data-field="emotion"]');
    const speedIn = doneItem.locator('.job-segment[data-seg-idx="0"] input[data-field="speed"]');
    await emoSel.selectOption('nhanh');
    await speedIn.fill('1.25');

    await expect.poll(() => pollCount, { timeout: 6000 }).toBeGreaterThanOrEqual(2);
    await expect(emoSel).toHaveValue('nhanh');
    await expect(speedIn).toHaveValue('1.25');
    expect(errors).toEqual([]);
  });

  test('T5-03 Non-numeric #pauseSeconds falls back to [pause:1] and zero clamps to [pause:0.1]', async ({ page }) => {
    const errors = trackPageErrors(page);
    await unlock(page);

    await page.fill('#inputText', 'Xin chào ');
    await page.locator('#pauseSeconds').evaluate((el) => {
      el.type = 'text';
      el.value = 'abc';
    });
    await page.click('#insertPauseBtn');
    const afterAbc = await page.locator('#inputText').inputValue();
    expect(afterAbc).toContain('[pause:1]');
    expect(afterAbc).not.toContain('NaN');

    await page.locator('#pauseSeconds').evaluate((el) => {
      el.value = '0';
    });
    await page.click('#insertPauseBtn');
    expect(await page.locator('#inputText').inputValue()).toContain('[pause:0.1]');
    expect(errors).toEqual([]);
  });

  test('T5-04 Read tab #emotionSelect sends emotion when selected and omits when reset', async ({ page }) => {
    const errors = trackPageErrors(page);
    await unlock(page);

    await page.fill('#inputText', 'Kiểm tra chọn sắc thái mặc định.');
    await page.selectOption('#emotionSelect', 'tram');
    const reqTram = page.waitForRequest((r) => r.url().endsWith('/v1/audio/speech'));
    await page.click('#speakBtn');
    expect((await reqTram).postDataJSON().emotion).toBe('tram');
    await expect(page.locator('#resultPanel')).toBeVisible();

    await page.selectOption('#emotionSelect', '');
    const reqAuto = page.waitForRequest((r) => r.url().endsWith('/v1/audio/speech'));
    await page.click('#speakBtn');
    const autoPayload = (await reqAuto).postDataJSON();
    expect('emotion' in autoPayload).toBe(false);
    expect(errors).toEqual([]);
  });

  test('T5-05 Emotion toolbar [/emo] button replaces selected text range cleanly', async ({ page }) => {
    const errors = trackPageErrors(page);
    await unlock(page);

    await page.fill('#inputText', 'Xin chào thế giới');
    await page.locator('#inputText').evaluate((el) => {
      el.focus();
      el.setSelectionRange(4, 8);
    });
    await page.locator('#emotionToolbar button[data-tag="[/emo]"]').click();
    expect(await page.locator('#inputText').inputValue()).toBe('Xin [/emo] thế giới');
    expect(errors).toEqual([]);
  });

  test('T5-06 Switching voices while Auto-Miner request is in flight ignores stale results', async ({ page }) => {
    const errors = trackPageErrors(page);
    const voiceA = 'vi-e2e-race-voice-a';
    const voiceB = 'vi-e2e-race-voice-b';
    await ensureCustomVoice(page, voiceA);
    await ensureCustomVoice(page, voiceB);
    await unlock(page);

    const { panel } = await openEmotionPanelForVoice(page, voiceA);
    await expect(page.locator('#emoPanelVoiceName')).toHaveText(voiceA);
    await panel.locator('#mineFile').setInputFiles({
      name: 'long_sample.wav',
      mimeType: 'audio/wav',
      buffer: multiSegmentWavBuffer(),
    });

    let mineStartedResolve;
    const mineStarted = new Promise((res) => { mineStartedResolve = res; });
    let releaseMine;
    const mineGate = new Promise((res) => { releaseMine = res; });

    await page.route((url) => url.pathname.endsWith('/emotions/mine'), async (route) => {
      mineStartedResolve();
      await mineGate;
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          voice: voiceA,
          candidates: [
            {
              candidate_id: 'cand_stale_voice_a_1',
              emotion: 'tram',
              start_s: 0.0,
              end_s: 2.5,
              score: 0.96,
              f0_hz: 132,
              rms_db: -21.0,
              transcript: 'Ứng viên cũ của Voice A',
            },
          ],
        }),
      });
    });

    const mineRespPromise = page.waitForResponse((r) => r.url().includes('/emotions/mine'));
    await panel.locator('#mineBtn').click();
    await mineStarted;

    const rowB = page.locator('#libraryBody tr', { hasText: voiceB }).first();
    await expect(rowB).toBeVisible();
    const getVoiceBEmos = page.waitForResponse(
      (r) => r.url().includes(`/v1/voices/${encodeURIComponent(voiceB)}/emotions`) && r.request().method() === 'GET'
    );
    await rowB.locator('button[data-action="emotions"]').click();
    await getVoiceBEmos;
    await expect(page.locator('#emoPanelVoiceName')).toHaveText(voiceB);

    releaseMine();
    await mineRespPromise;

    await expect(page.locator('#emoPanelVoiceName')).toHaveText(voiceB);
    await expect(page.locator('#mineResults')).toBeEmpty();
    await expect(page.locator('#mineResults .mine-cand')).toHaveCount(0);
    await expect(page.locator('#mineStatus')).toHaveText('');
    await expect(page.locator('#mineBtn')).toBeEnabled();
    expect(errors).toEqual([]);
  });

  test('T5-07 Delayed GET /v1/jobs resolving after rerender does not overwrite updated segment emotion', async ({ page }) => {
    const errors = trackPageErrors(page);
    const bootJobsDone = page.waitForResponse(
      (r) => r.url().endsWith('/v1/jobs') && r.request().method() === 'GET'
    );
    await unlock(page);
    await bootJobsDone;

    let getJobsCount = 0;
    let staleStartedResolve;
    const staleStarted = new Promise((res) => { staleStartedResolve = res; });
    let releaseStale;
    const staleGate = new Promise((res) => { releaseStale = res; });
    let staleFulfilledResolve;
    const staleFulfilled = new Promise((res) => { staleFulfilledResolve = res; });

    const jobPayload = (emotion) => ({
      id: 'job-race-1',
      status: 'done',
      segments_done: 1,
      segments_total: 1,
      progress: 1.0,
      history_id: 'hist-race-1',
      audio_url: '/v1/jobs/job-race-1/audio',
      segments: [
        { idx: 0, voice: 'Alpha', text: 'Đoạn kiểm tra race.', emotion, speed: 1.0, start_s: 0.0, end_s: 0.5 },
      ],
    });

    await page.route('**/v1/jobs', async (route) => {
      if (route.request().method() !== 'GET') {
        await route.continue();
        return;
      }
      getJobsCount += 1;
      const callIdx = getJobsCount;
      if (callIdx === 1) {
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify({ object: 'list', data: [jobPayload('ke')] }),
        });
        return;
      }
      if (callIdx === 2) {
        staleStartedResolve();
        await staleGate;
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify({ object: 'list', data: [jobPayload('ke')] }),
        });
        staleFulfilledResolve();
        return;
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ object: 'list', data: [jobPayload('nhanh')] }),
      });
    });

    await page.route('**/v1/jobs/job-race-1/segments/0/rerender', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(jobPayload('nhanh')),
      });
    });

    await page.click('button[data-tab="jobs"]');

    const jobItem = page.locator('.job-item[data-job-id="job-race-1"]');
    const emoPill = jobItem.locator('.job-segment[data-seg-idx="0"] .seg-emo-pill');
    await expect(emoPill).toHaveText('ke');

    await jobItem.locator('.job-segment[data-seg-idx="0"] select[data-field="emotion"]').selectOption('nhanh');

    await page.click('#refreshJobsBtn');
    await staleStarted;

    const rerenderResp = page.waitForResponse(
      (r) => r.url().endsWith('/v1/jobs/job-race-1/segments/0/rerender') && r.request().method() === 'POST'
    );
    const rerenderJobsDone = page.waitForResponse(
      (r) => r.url().endsWith('/v1/jobs') && r.request().method() === 'GET'
    );
    await jobItem.locator('.job-segment[data-seg-idx="0"] button[data-action="rerender"]').click();
    await rerenderResp;
    await rerenderJobsDone;
    await expect(emoPill).toHaveText('nhanh');

    releaseStale();
    await staleFulfilled;
    await page.waitForTimeout(100);

    await expect(emoPill).toHaveText('nhanh');
    expect(errors).toEqual([]);
  });

  test('T5-08 Switching Emotion Bank from Voice A to Voice B on 500 clears #emoBankList and prevents cross-voice delete', async ({ page }) => {
    const errors = trackPageErrors(page);
    const voiceA = 'vi-e2e-bank-desync-a';
    const voiceB = 'vi-e2e-bank-desync-b';
    await ensureCustomVoice(page, voiceA);
    await ensureCustomVoice(page, voiceB);

    // Seed an emotion clip on Voice A via API
    const addResp = await page.request.post(`/v1/voices/${encodeURIComponent(voiceA)}/emotions`, {
      headers: { Authorization: 'Bearer test-key' },
      multipart: {
        emotion: 'tram',
        transcript: 'Alpha tram sample',
        audio: {
          name: 'alpha_tram.wav',
          mimeType: 'audio/wav',
          buffer: wavBuffer(1.0, 140),
        },
      },
    });
    expect([200, 201]).toContain(addResp.status());

    await unlock(page);
    const { panel } = await openEmotionPanelForVoice(page, voiceA);
    await expect(panel.locator('#emoPanelVoiceName')).toHaveText(voiceA);
    await expect(panel.locator('#emoBankList button[data-action="delete-emo"]')).toHaveCount(1);

    let betaDeleteFired = false;
    await page.route(`**/v1/voices/${encodeURIComponent(voiceB)}/emotions**`, async (route) => {
      const req = route.request();
      if (req.method() === 'DELETE') {
        betaDeleteFired = true;
        await route.fulfill({ status: 200, contentType: 'application/json', body: '{"deleted":true}' });
        return;
      }
      if (req.method() === 'GET') {
        await route.fulfill({
          status: 500,
          contentType: 'application/json',
          body: JSON.stringify({ detail: 'Simulated Emotion Bank 500' }),
        });
        return;
      }
      await route.continue();
    });

    const rowB = page.locator('#libraryBody tr', { hasText: voiceB }).first();
    await expect(rowB).toBeVisible();
    const failResp = page.waitForResponse(
      (r) => r.url().includes(`/v1/voices/${encodeURIComponent(voiceB)}/emotions`) && r.status() === 500
    );
    await rowB.locator('button[data-action="emotions"]').click();
    await failResp;

    await expect(page.locator('#emoBankList')).toBeEmpty();
    await expect(page.locator('#emoBankList button[data-action="delete-emo"]')).toHaveCount(0);
    await expect(page.locator('#banner')).toContainText('Simulated Emotion Bank 500');
    expect(betaDeleteFired).toBe(false);
    expect(errors).toEqual([]);
  });
});
