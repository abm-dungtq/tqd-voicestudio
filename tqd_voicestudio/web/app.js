(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const SAMPLE_TEXT = 'Xin chào, đây là giọng đọc mẫu của TQD Voice Studio.';
  const EMO_LABELS = {
    ke: 'Kể',
    tram: 'Trầm',
    nhan: 'Nhấn',
    hoi: 'Hỏi',
    nhanh: 'Nhanh',
    nhe: 'Nhẹ',
  };
  const EMO_ORDER = ['ke', 'tram', 'nhan', 'hoi', 'nhanh', 'nhe'];
  const state = {
    key: localStorage.getItem('tqd.apiKey') || '',
    voices: [],
    libraryVoices: [],
    librarySeq: 0,
    music: [],
    roles: [],
    lexicon: {},
    activeEmoVoice: '',
    emoPanelSeq: 0,
    minedCandidates: [],
    historyOffset: 0,
    historyLimit: 10,
    historyLastCount: 0,
    resultBlob: null,
    resultType: 'audio/wav',
    resultExt: 'wav',
    resultSrt: '',
    resultVtt: '',
    lastHistoryId: '',
    jobsTimer: null,
    jobsSeq: 0,
    rerendering: new Set(),
    cacheHits: new Set(JSON.parse(localStorage.getItem('tqd.cacheHits') || '[]')),
  };

  class ApiError extends Error {
    constructor(message, status = 0, body = null) {
      super(message);
      this.status = status;
      this.body = body;
    }
  }

  function showBanner(text, isError = false) {
    const b = $('banner');
    b.textContent = text;
    b.classList.toggle('error', isError);
    b.classList.remove('hidden');
  }

  function hideBanner() {
    $('banner').classList.add('hidden');
  }

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function errorDetail(data, fallback) {
    if (data && typeof data === 'object' && 'detail' in data) {
      return typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail, null, 2);
    }
    if (typeof data === 'string' && data) return data;
    return fallback;
  }

  async function api(path, options = {}) {
    const headers = new Headers(options.headers || {});
    if (state.key) headers.set('Authorization', `Bearer ${state.key}`);
    let body = options.body;
    if (Object.prototype.hasOwnProperty.call(options, 'json')) {
      headers.set('Content-Type', 'application/json');
      body = JSON.stringify(options.json);
    }
    let res;
    try {
      res = await fetch(path, { method: options.method || 'GET', headers, body });
    } catch (err) {
      showBanner('Không kết nối được server. Kiểm tra server đang chạy và mạng cục bộ.', true);
      throw new ApiError('Không kết nối được server', 0, err);
    }
    if (res.status === 401) {
      showKeyPanel(true);
      throw new ApiError('API key không đúng hoặc còn thiếu. Nhập key để tiếp tục.', 401);
    }
    if (res.status === 503) {
      showBanner('Server đang nạp model, vui lòng chờ. Giao diện sẽ tự thử lại.');
      throw new ApiError('server đang nạp model', 503);
    }
    if (!res.ok) {
      let data = null;
      const ct = res.headers.get('content-type') || '';
      try { data = ct.includes('json') ? await res.json() : await res.text(); } catch (_) { /* ignore */ }
      const detail = errorDetail(data, `Lỗi server (${res.status})`);
      if (res.status >= 500) showBanner(`Server báo lỗi ${res.status}: ${detail}`, true);
      throw new ApiError(detail, res.status, data);
    }
    if (options.blob) return { blob: await res.blob(), res };
    const ct = res.headers.get('content-type') || '';
    const data = ct.includes('json') ? await res.json() : await res.text();
    return { data, res };
  }

  function persistCacheHits() {
    localStorage.setItem('tqd.cacheHits', JSON.stringify([...state.cacheHits].slice(-300)));
  }

  function noteCacheHeader(res) {
    const hid = res.headers.get('x-tqd-history-id');
    if (hid) state.lastHistoryId = hid;
    if (res.headers.get('x-tqd-cache') === 'hit' && hid) {
      state.cacheHits.add(hid);
      persistCacheHits();
    }
  }

  function showKeyPanel(show) {
    $('keyPanel').classList.toggle('hidden', !show);
    if (show) $('apiKeyInput').value = state.key;
  }

  function setServerState(text, cls = '') {
    const el = $('serverState');
    el.textContent = text;
    el.className = `pill ${cls}`;
  }

  function wordCount(text) {
    return (text.trim().match(/\S+/g) || []).length;
  }

  function updateCounts() {
    const text = $('inputText').value;
    $('wordCount').textContent = `${wordCount(text)} từ`;
    $('charCount').textContent = `${text.length} ký tự`;
  }

  function voiceLabel(v) {
    const bits = [];
    if (v.gender) bits.push(v.gender === 'female' ? 'Nữ' : 'Nam');
    if (v.region) bits.push(v.region);
    if (v.kind) bits.push(v.kind === 'preset' ? 'có sẵn' : 'clone');
    return `${v.name}${bits.length ? ` — ${bits.join(' · ')}` : ''}`;
  }

  function fillVoiceSelect(select, voices, keepValue = true) {
    const old = keepValue ? select.value : '';
    select.innerHTML = '';
    for (const v of voices) {
      const opt = document.createElement('option');
      opt.value = v.name;
      opt.textContent = voiceLabel(v);
      select.appendChild(opt);
    }
    if (!voices.length) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'Không có giọng phù hợp';
      select.appendChild(opt);
    }
    if (old && voices.some((v) => v.name === old)) select.value = old;
  }

  function voiceQuery(genderEl, regionEl, kindEl, qEl = null) {
    const qs = new URLSearchParams();
    if (genderEl.value) qs.set('gender', genderEl.value);
    if (regionEl.value) qs.set('region', regionEl.value);
    if (kindEl.value) qs.set('kind', kindEl.value);
    if (qEl && qEl.value.trim()) qs.set('q', qEl.value.trim());
    const s = qs.toString();
    return s ? `?${s}` : '';
  }

  async function loadVoices() {
    const { data } = await api('/v1/voices');
    state.voices = data.data || [];
    fillVoiceSelect($('voiceSelect'), state.voices);
    renderVoicePicker();
    renderRoles();
  }

  function renderVoicePicker() {
    const box = $('voicePicker');
    if (!box) return;
    const q = ($('voiceSearch') && $('voiceSearch').value || '').trim().toLowerCase();
    const voices = state.voices.filter((v) => !q
      || v.name.toLowerCase().includes(q)
      || (v.description || '').toLowerCase().includes(q));
    box.innerHTML = '';
    if (!voices.length) {
      box.innerHTML = '<div class="muted picker-empty">Không có giọng phù hợp.</div>';
      return;
    }
    for (const v of voices) {
      const row = document.createElement('div');
      row.className = 'voice-row' + (v.name === $('voiceSelect').value ? ' selected' : '');
      row.dataset.voice = v.name;
      row.setAttribute('role', 'option');
      row.setAttribute('aria-selected', v.name === $('voiceSelect').value ? 'true' : 'false');
      const meta = [];
      if (v.gender) meta.push(v.gender === 'female' ? 'Nữ' : 'Nam');
      if (v.region) meta.push(v.region);
      if (v.kind) meta.push(v.kind === 'preset' ? 'có sẵn' : 'clone');
      const info = document.createElement('div');
      info.className = 'voice-info';
      const nm = document.createElement('div');
      nm.className = 'voice-name';
      nm.textContent = v.name;
      const mt = document.createElement('div');
      mt.className = 'voice-meta';
      let desc = (v.description || '').replace(/^\s*(Nữ|Nam)\s*·\s*(Bắc|Trung|Nam)\s*·\s*/u, '');
      const emos = Array.isArray(v.emotions) ? v.emotions : [];
      const emoSuffix = emos.length ? ` · ${emos.length} sắc thái` : '';
      mt.textContent = meta.join(' · ') + emoSuffix + (desc ? ` — ${desc}` : '');
      info.append(nm, mt);
      const play = document.createElement('button');
      play.type = 'button';
      play.className = 'ghost voice-play';
      play.title = 'Nghe mẫu';
      play.setAttribute('aria-label', `Nghe mẫu ${v.name}`);
      play.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5.5v13l11-6.5-11-6.5z"/></svg>';
      play.addEventListener('click', (e) => {
        e.stopPropagation();
        playSample(v.name, $('sampleAudio')).catch((err) => showBanner(err.message, true));
      });
      row.append(info, play);
      row.addEventListener('click', () => {
        $('voiceSelect').value = v.name;
        $('voiceSelect').dispatchEvent(new Event('change', { bubbles: true }));
        syncVoicePickerSelection();
      });
      box.appendChild(row);
    }
  }

  function syncVoicePickerSelection() {
    const box = $('voicePicker');
    if (!box) return;
    const cur = $('voiceSelect').value;
    for (const row of box.querySelectorAll('.voice-row')) {
      const on = row.dataset.voice === cur;
      row.classList.toggle('selected', on);
      row.setAttribute('aria-selected', on ? 'true' : 'false');
    }
  }

  async function loadLibrary() {
    const seq = ++state.librarySeq;
    const q = voiceQuery($('libraryGender'), $('libraryRegion'), $('libraryKind'), $('librarySearch'));
    let res;
    try {
      res = await api(`/v1/voices${q}`);
    } catch (e) {
      if (seq !== state.librarySeq) return;
      throw e;
    }
    if (seq !== state.librarySeq) return;
    state.libraryVoices = res.data.data || [];
    renderLibrary();
  }

  async function playSample(voice, audioEl) {
    audioEl.classList.remove('hidden');
    audioEl.removeAttribute('src');
    const { blob, res } = await api('/v1/audio/speech', {
      method: 'POST',
      blob: true,
      json: {
        input: SAMPLE_TEXT,
        voice,
        response_format: 'wav',
        sample_rate: 24000,
        speed: 1,
        style: 'auto',
      },
    });
    noteCacheHeader(res);
    audioEl.src = URL.createObjectURL(blob);
    audioEl.play().catch(() => {});
  }

  function insertTagAtCursor(tag) {
    const ta = $('inputText');
    if (!ta) return;
    const start = ta.selectionStart ?? ta.value.length;
    const end = ta.selectionEnd ?? start;
    ta.value = `${ta.value.slice(0, start)}${tag}${ta.value.slice(end)}`;
    ta.focus();
    ta.selectionStart = ta.selectionEnd = start + tag.length;
    updateCounts();
  }

  function renderLibrary() {
    const tbody = $('libraryBody');
    tbody.innerHTML = '';
    for (const v of state.libraryVoices) {
      const tr = document.createElement('tr');
      const kind = v.kind === 'preset' ? 'Có sẵn' : 'Tự clone';
      const emos = Array.isArray(v.emotions) ? v.emotions : [];
      tr.innerHTML = '<td><strong></strong></td><td></td><td></td><td></td><td class="emo-cell"></td><td></td><td class="actions"></td>';
      tr.children[0].firstChild.textContent = v.name;
      tr.children[1].textContent = v.gender === 'female' ? 'Nữ' : (v.gender === 'male' ? 'Nam' : '—');
      tr.children[2].textContent = v.region || '—';
      tr.children[3].textContent = kind;
      const emoCell = tr.children[4];
      const countSpan = document.createElement('span');
      countSpan.className = 'emo-count-pill';
      countSpan.textContent = `${emos.length} sắc thái`;
      emoCell.appendChild(countSpan);
      for (const emo of emos) {
        const pill = document.createElement('span');
        pill.className = 'emo-pill';
        pill.textContent = emo;
        emoCell.appendChild(pill);
      }
      tr.children[5].textContent = v.description || '';
      const actions = tr.children[6];
      const play = document.createElement('button');
      play.type = 'button'; play.className = 'ghost'; play.textContent = 'Nghe mẫu';
      play.addEventListener('click', () => playSample(v.name, $('libraryAudio')).catch((e) => showBanner(e.message, true)));
      actions.appendChild(play);
      const emoBtn = document.createElement('button');
      emoBtn.type = 'button'; emoBtn.className = 'ghost'; emoBtn.dataset.action = 'emotions'; emoBtn.textContent = 'Sắc thái';
      emoBtn.addEventListener('click', () => openEmotionBank(v.name).catch((e) => showBanner(e.message, true)));
      actions.appendChild(emoBtn);
      if (v.kind === 'custom') {
        const del = document.createElement('button');
        del.type = 'button'; del.className = 'ghost danger'; del.textContent = 'Xóa';
        del.addEventListener('click', async () => {
          if (!confirm(`Xóa giọng ${v.name}?`)) return;
          try {
            await api(`/v1/voices/${encodeURIComponent(v.name)}`, { method: 'DELETE' });
            if (state.activeEmoVoice === v.name) {
              state.activeEmoVoice = '';
              state.emoPanelSeq += 1;
              state.minedCandidates = [];
              if ($('emotionBankPanel')) $('emotionBankPanel').classList.add('hidden');
            }
            await Promise.all([loadVoices(), loadLibrary()]);
          } catch (e) { showBanner(e.message, true); }
        });
        actions.appendChild(del);
      }
      tbody.appendChild(tr);
    }
    if (!state.libraryVoices.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="muted">Không có giọng phù hợp.</td></tr>';
    }
  }

  function renderEmotionBankList(items, voiceName = state.activeEmoVoice) {
    const box = $('emoBankList');
    if (!box) return;
    box.innerHTML = '';
    if (!items || !items.length) {
      const empty = document.createElement('div');
      empty.className = 'muted';
      empty.textContent = 'Chưa có clip sắc thái riêng (đang dùng giọng gốc).';
      box.appendChild(empty);
      return;
    }
    const boundVoice = voiceName || state.activeEmoVoice;
    for (const item of items) {
      const row = document.createElement('div');
      row.className = 'item emo-item';
      const head = document.createElement('div');
      head.className = 'item-head';
      const left = document.createElement('div');
      const title = document.createElement('div');
      title.className = 'item-title';
      const label = EMO_LABELS[item.emotion] ? `${item.emotion} (${EMO_LABELS[item.emotion]})` : (item.emotion || '');
      const dur = Number(item.duration_s || 0).toFixed(1);
      title.textContent = `${label} · ${dur}s`;
      const tx = document.createElement('div');
      tx.className = 'muted';
      tx.textContent = item.transcript || '(không có lời thoại)';
      left.append(title, tx);
      const del = document.createElement('button');
      del.type = 'button';
      del.className = 'ghost danger';
      del.dataset.action = 'delete-emo';
      del.dataset.emo = item.emotion || '';
      del.textContent = 'Xóa';
      del.addEventListener('click', () => deleteEmotionClip(boundVoice, item.emotion));
      head.append(left, del);
      row.appendChild(head);
      box.appendChild(row);
    }
  }

  function setEmoStatus(msg, isError = false) {
    const statusEl = $('emoStatus');
    if (!statusEl) return;
    statusEl.textContent = msg || '';
    statusEl.classList.toggle('error-text', Boolean(msg) && Boolean(isError));
  }

  function setMineStatus(msg, isError = false) {
    const statusEl = $('mineStatus');
    if (!statusEl) return;
    statusEl.textContent = msg || '';
    statusEl.classList.toggle('error-text', Boolean(msg) && Boolean(isError));
  }

  async function refreshEmotionBankList(voiceName, expectedSeq = state.emoPanelSeq) {
    if (!voiceName) return;
    const { data } = await api(`/v1/voices/${encodeURIComponent(voiceName)}/emotions`);
    if (expectedSeq !== state.emoPanelSeq || state.activeEmoVoice !== voiceName) return;
    renderEmotionBankList((data && data.emotions) || [], voiceName);
  }

  async function openEmotionBank(voiceName) {
    const panel = $('emotionBankPanel');
    if (!panel) return;
    state.emoPanelSeq += 1;
    const seq = state.emoPanelSeq;
    state.activeEmoVoice = voiceName;
    state.minedCandidates = [];
    if ($('emoPanelVoiceName')) $('emoPanelVoiceName').textContent = voiceName;
    setEmoStatus('');
    setMineStatus('');
    if ($('emoBankList')) $('emoBankList').innerHTML = '';
    if ($('mineResults')) $('mineResults').innerHTML = '';
    if ($('emoUploadBtn')) $('emoUploadBtn').disabled = false;
    if ($('mineBtn')) $('mineBtn').disabled = false;
    try {
      await refreshEmotionBankList(voiceName, seq);
      if (seq !== state.emoPanelSeq || state.activeEmoVoice !== voiceName) return;
      panel.classList.remove('hidden');
    } catch (e) {
      if (seq !== state.emoPanelSeq || state.activeEmoVoice !== voiceName) return;
      if ($('emoBankList')) $('emoBankList').innerHTML = '';
      if (e.status === 401) {
        state.activeEmoVoice = '';
        panel.classList.add('hidden');
        return;
      }
      if (e.status === 404 || e.status === 501) {
        panel.classList.remove('hidden');
        renderEmotionBankList([], voiceName);
        setEmoStatus(e.message || 'Server chưa hỗ trợ Emotion Bank hoặc không tìm thấy giọng.', true);
        return;
      }
      state.activeEmoVoice = '';
      panel.classList.add('hidden');
      setEmoStatus(e.message || 'Không tải được danh sách sắc thái.', true);
      throw e;
    }
  }

  async function deleteEmotionClip(voiceName, emo) {
    if (!voiceName || !emo) return;
    const seq = state.emoPanelSeq;
    const targetVoice = state.activeEmoVoice;
    if (targetVoice !== voiceName) return;
    if (!confirm(`Xóa sắc thái ${emo} của giọng ${voiceName}?`)) return;
    if (seq !== state.emoPanelSeq || state.activeEmoVoice !== targetVoice) return;
    setEmoStatus('');
    try {
      await api(`/v1/voices/${encodeURIComponent(targetVoice)}/emotions/${encodeURIComponent(emo)}`, { method: 'DELETE' });
      if (seq !== state.emoPanelSeq || state.activeEmoVoice !== targetVoice) return;
      await refreshEmotionBankList(state.activeEmoVoice);
      if (seq !== state.emoPanelSeq || state.activeEmoVoice !== targetVoice) return;
      await Promise.all([loadVoices(), loadLibrary()]);
    } catch (e) {
      if (seq !== state.emoPanelSeq || state.activeEmoVoice !== targetVoice) return;
      if ($('emoStatus')) setEmoStatus(e.message, true);
      else showBanner(e.message, true);
    }
  }

  async function uploadEmotionClip() {
    if (!state.activeEmoVoice) {
      setEmoStatus('Hãy chọn một giọng trước.', true);
      return;
    }
    const file = $('emoFile')?.files?.[0];
    if (!file) {
      setEmoStatus('Chọn file audio mẫu trước.', true);
      return;
    }
    const seq = state.emoPanelSeq;
    const targetVoice = state.activeEmoVoice;
    const emo = $('emoSelect')?.value || 'tram';
    const tx = ($('emoTranscript')?.value || '').trim();
    const fd = new FormData();
    fd.append('emotion', emo);
    fd.append('audio', file, file.name);
    if (tx) fd.append('transcript', tx);
    const btn = $('emoUploadBtn');
    if (btn) btn.disabled = true;
    setEmoStatus('');
    try {
      await api(`/v1/voices/${encodeURIComponent(targetVoice)}/emotions`, { method: 'POST', body: fd });
      if (seq !== state.emoPanelSeq || state.activeEmoVoice !== targetVoice) return;
      if ($('emoFile')) $('emoFile').value = '';
      if ($('emoTranscript')) $('emoTranscript').value = '';
      await refreshEmotionBankList(targetVoice, seq);
      if (seq !== state.emoPanelSeq || state.activeEmoVoice !== targetVoice) return;
      setEmoStatus(`Đã lưu sắc thái ${emo}.`, false);
      await Promise.all([loadVoices(), loadLibrary()]);
    } catch (e) {
      if (seq !== state.emoPanelSeq || state.activeEmoVoice !== targetVoice) return;
      setEmoStatus(e.message, true);
    } finally {
      if (seq === state.emoPanelSeq && state.activeEmoVoice === targetVoice && btn) btn.disabled = false;
    }
  }

  function renderMinedCandidates(candidates) {
    const box = $('mineResults');
    if (!box) return;
    box.innerHTML = '';
    if (!candidates || !candidates.length) {
      const empty = document.createElement('div');
      empty.className = 'muted';
      empty.textContent = 'Không tìm thấy đoạn ứng viên phù hợp.';
      box.appendChild(empty);
      return;
    }
    candidates.forEach((cand, idx) => {
      const card = document.createElement('div');
      card.className = 'item mine-cand';
      const head = document.createElement('div');
      head.className = 'item-head';
      const info = document.createElement('div');
      const title = document.createElement('div');
      title.className = 'item-title';
      const startS = Number(cand.start_s || 0).toFixed(1);
      const endS = Number(cand.end_s || 0).toFixed(1);
      const score = Number(cand.score || 0).toFixed(2);
      const f0 = cand.f0_hz != null ? ` · F0 ${Math.round(Number(cand.f0_hz))}Hz` : '';
      const rms = cand.rms_db != null ? ` · ${Number(cand.rms_db).toFixed(1)}dB` : '';
      title.textContent = `${cand.emotion || 'ke'} · ${startS}s–${endS}s · score ${score}${f0}${rms}`;
      const tx = document.createElement('div');
      tx.className = 'muted';
      tx.textContent = cand.transcript || '(chưa có transcript)';
      info.append(title, tx);
      const saveBtn = document.createElement('button');
      saveBtn.type = 'button';
      saveBtn.className = 'primary';
      saveBtn.dataset.action = 'save-candidate';
      saveBtn.dataset.idx = String(idx);
      saveBtn.textContent = 'Lưu sắc thái';
      head.append(info, saveBtn);
      card.appendChild(head);
      if (cand.audio_base64 || cand.preview_url) {
        const audio = document.createElement('audio');
        audio.controls = true;
        audio.src = cand.preview_url || `data:audio/wav;base64,${cand.audio_base64}`;
        card.appendChild(audio);
      }
      box.appendChild(card);
    });
  }

  async function mineEmotionCandidates() {
    if (!state.activeEmoVoice) {
      setMineStatus('Hãy chọn một giọng trước.', true);
      return;
    }
    const file = $('mineFile')?.files?.[0];
    if (!file) {
      setMineStatus('Chọn file audio hoặc video trước.', true);
      return;
    }
    const seq = state.emoPanelSeq;
    const targetVoice = state.activeEmoVoice;
    const rawTopStr = $('mineTop')?.value?.trim();
    const rawTop = Number(rawTopStr);
    const top = rawTopStr && Number.isFinite(rawTop) ? Math.min(10, Math.max(1, Math.round(rawTop))) : 3;
    const fd = new FormData();
    fd.append('audio', file, file.name);
    const btn = $('mineBtn');
    if (btn) btn.disabled = true;
    setMineStatus('Đang quét ứng viên sắc thái…', false);
    try {
      const { data } = await api(
        `/v1/voices/${encodeURIComponent(targetVoice)}/emotions/mine?top=${top}`,
        { method: 'POST', body: fd },
      );
      if (seq !== state.emoPanelSeq || state.activeEmoVoice !== targetVoice) return;
      const cands = (data && data.candidates) || [];
      state.minedCandidates = cands;
      renderMinedCandidates(cands);
      setMineStatus(`Tìm thấy ${cands.length} ứng viên.`, false);
    } catch (e) {
      if (seq !== state.emoPanelSeq || state.activeEmoVoice !== targetVoice) return;
      setMineStatus(e.message, true);
    } finally {
      if (seq === state.emoPanelSeq && state.activeEmoVoice === targetVoice && btn) btn.disabled = false;
    }
  }

  async function saveMinedCandidate(idx, btn) {
    const seq = state.emoPanelSeq;
    const targetVoice = state.activeEmoVoice;
    const cand = state.minedCandidates[idx];
    if (!cand || !targetVoice) return;
    const body = {
      emotion: cand.emotion,
      transcript: cand.transcript || '',
    };
    if (cand.candidate_id) body.candidate_id = cand.candidate_id;
    else if (cand.source_path) body.source_path = cand.source_path;
    if (btn) btn.disabled = true;
    setMineStatus('');
    try {
      await api(`/v1/voices/${encodeURIComponent(targetVoice)}/emotions`, {
        method: 'POST',
        json: body,
      });
      if (seq !== state.emoPanelSeq || state.activeEmoVoice !== targetVoice) return;
      await refreshEmotionBankList(state.activeEmoVoice);
      if (seq !== state.emoPanelSeq || state.activeEmoVoice !== targetVoice) return;
      if (btn && btn.isConnected) {
        btn.disabled = true;
        btn.textContent = 'Đã lưu';
      }
      setMineStatus(`Đã lưu sắc thái ${cand.emotion}.`, false);
      await Promise.all([loadVoices(), loadLibrary()]);
    } catch (e) {
      if (seq !== state.emoPanelSeq || state.activeEmoVoice !== targetVoice) return;
      setMineStatus(e.message, true);
      if (btn && btn.isConnected) btn.disabled = false;
    }
  }

  function updateSliderLabels() {
    $('speedValue').textContent = Number($('speedInput').value).toFixed(2);
    if ($('intensityValue') && $('intensityInput')) {
      $('intensityValue').textContent = Number($('intensityInput').value).toFixed(2);
    }
    $('musicVolumeValue').textContent = $('musicVolume').value;
    $('musicDuckValue').textContent = $('musicDuck').value;
    $('musicFadeValue').textContent = Number($('musicFade').value).toFixed(1);
  }

  function renderRoles() {
    const box = $('rolesList');
    box.innerHTML = '';
    if (!$('rolesToggle').checked) return;
    for (const role of state.roles) {
      const row = document.createElement('div');
      row.className = 'role-row';
      const label = document.createElement('strong');
      label.textContent = role;
      const select = document.createElement('select');
      select.dataset.role = role;
      fillVoiceSelect(select, state.voices, false);
      row.append(label, select);
      box.appendChild(row);
    }
  }

  async function analyzeRoles() {
    const input = $('inputText').value;
    const { data } = await api('/v1/script/roles', { method: 'POST', json: { input } });
    state.roles = data.roles || [];
    renderRoles();
    if (!state.roles.length) $('rolesList').innerHTML = '<div class="muted">Không tìm thấy vai nào (cần dạng “Vai: lời thoại”).</div>';
  }

  function collectCast() {
    if (!$('rolesToggle').checked) return null;
    const cast = {};
    document.querySelectorAll('#rolesList select[data-role]').forEach((sel) => {
      if (sel.value) cast[sel.dataset.role] = sel.value;
    });
    return Object.keys(cast).length ? cast : null;
  }

  function buildPayload() {
    const payload = {
      input: $('inputText').value,
      voice: $('voiceSelect').value,
      response_format: $('formatSelect').value,
      sample_rate: 24000,
      speed: Number($('speedInput').value),
      style: 'auto',
      preset: $('presetSelect') ? $('presetSelect').value : 'story',
      intensity: $('intensityInput') ? Number($('intensityInput').value) : 0.7,
      normalize: $('normalizeInput').checked,
      trim_silence: $('trimInput').checked,
      cache: !$('cacheInput').checked,
      quality_check: $('qualityInput').checked,
    };
    const emo = $('emotionSelect') ? $('emotionSelect').value : '';
    if (emo) payload.emotion = emo;
    const cast = collectCast();
    if (cast) payload.cast = cast;
    if ($('musicEnabled').checked && $('musicSelect').value) {
      payload.music = {
        id: $('musicSelect').value,
        volume_db: Number($('musicVolume').value),
        duck_db: Number($('musicDuck').value),
        fade_s: Number($('musicFade').value),
      };
    }
    return payload;
  }

  function blobFromBase64(b64, type) {
    const raw = atob(b64);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i += 1) bytes[i] = raw.charCodeAt(i);
    return new Blob([bytes], { type });
  }

  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function updateQcInfo(res) {
    const cer = res.headers.get('x-qc-max-cer');
    const retries = res.headers.get('x-qc-retries');
    $('qcInfo').textContent = cer !== null
      ? `QC: CER cao nhất ${cer}, số lần đọc lại ${retries}`
      : ($('qualityInput').checked ? 'QC: server không trả header X-QC-* (ASR có thể chưa bật).' : '');
  }

  function showResult(blob, type, ext, res, timed = null) {
    state.resultBlob = blob;
    state.resultType = type;
    state.resultExt = ext;
    state.resultSrt = timed && timed.srt ? timed.srt : '';
    state.resultVtt = timed && timed.vtt ? timed.vtt : '';
    noteCacheHeader(res);
    updateQcInfo(res);
    const audio = $('resultAudio');
    audio.src = URL.createObjectURL(blob);
    $('resultPanel').classList.remove('hidden');
    $('downloadSrtBtn').classList.toggle('hidden', !state.resultSrt);
    $('downloadVttBtn').classList.toggle('hidden', !state.resultVtt);
    $('ratingStatus').classList.remove('error-text');
    $('ratingStatus').textContent = '';
  }

  function switchTab(name) {
    document.querySelectorAll('.tab').forEach((b) => b.classList.toggle('active', b.dataset.tab === name));
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('active', p.id === `tab-${name}`));
    if (name === 'jobs') refreshJobs().catch((e) => showBanner(e.message, true));
    if (name === 'history') refreshHistory().catch((e) => showBanner(e.message, true));
    if (name === 'library') loadLibrary().catch((e) => showBanner(e.message, true));
    if (name === 'settings') loadSettings().catch((e) => showBanner(e.message, true));
  }

  async function submitSpeech() {
    const text = $('inputText').value.trim();
    if (!text) {
      $('speakError').textContent = 'Hãy nhập văn bản trước.';
      return;
    }
    $('speakError').textContent = '';
    const payload = buildPayload();
    const asJob = $('backgroundJobInput').checked || wordCount(text) > 300;
    const started = performance.now();
    $('speakSpinner').classList.remove('hidden');
    $('speakBtn').disabled = true;
    const timer = setInterval(() => {
      $('elapsed').textContent = `${((performance.now() - started) / 1000).toFixed(1)}s`;
    }, 100);
    try {
      if (asJob) {
        const body = { ...payload, subtitles: $('subtitlesInput').checked };
        const hook = $('webhookUrl').value.trim();
        if (hook) body.webhook_url = hook;
        const { data } = await api('/v1/jobs', { method: 'POST', json: body });
        switchTab('jobs');
        showBanner(`Đã gửi job ${data.id}. Theo dõi tiến độ trong tab Job.`);
      } else if ($('subtitlesInput').checked) {
        const { data, res } = await api('/v1/audio/speech/timed', {
          method: 'POST',
          json: { ...payload, subtitle_format: 'both' },
        });
        const type = data.media_type || 'audio/wav';
        showResult(blobFromBase64(data.audio_base64, type), type, payload.response_format, res, data);
      } else {
        const { blob, res } = await api('/v1/audio/speech', { method: 'POST', json: payload, blob: true });
        showResult(blob, blob.type || 'audio/wav', payload.response_format, res);
      }
    } catch (e) {
      $('speakError').textContent = e.message;
    } finally {
      clearInterval(timer);
      $('speakSpinner').classList.add('hidden');
      $('speakBtn').disabled = false;
      $('elapsed').textContent = `xong sau ${((performance.now() - started) / 1000).toFixed(1)}s`;
    }
  }

  async function importFile() {
    const file = $('importFile').files[0];
    if (!file) {
      $('importStatus').textContent = 'Chọn file .txt, .md, .docx hoặc .pdf trước.';
      return;
    }
    const fd = new FormData();
    fd.append('file', file, file.name);
    try {
      const { data } = await api('/v1/import', { method: 'POST', body: fd });
      $('inputText').value = data.text;
      updateCounts();
      $('importStatus').textContent = `${data.title}: đã nhập ${data.words} từ từ ${data.source}`;
    } catch (e) {
      $('importStatus').textContent = e.message;
    }
  }

  async function importUrl() {
    const url = $('importUrl').value.trim();
    if (!url) {
      $('importStatus').textContent = 'Nhập URL trước.';
      return;
    }
    try {
      const { data } = await api('/v1/import', { method: 'POST', json: { url } });
      $('inputText').value = data.text;
      updateCounts();
      $('importStatus').textContent = `${data.title}: đã nhập ${data.words} từ từ ${data.source}`;
    } catch (e) {
      $('importStatus').textContent = e.message;
    }
  }

  async function submitRating(rating, ids = {}, statusEl = null) {
    if (statusEl) {
      statusEl.classList.remove('error-text');
      statusEl.textContent = '';
    }
    try {
      const note = $('ratingNote') ? $('ratingNote').value.trim() : '';
      await api('/v1/ratings', { method: 'POST', json: { ...ids, rating, note: note || undefined } });
      if (statusEl) {
        statusEl.classList.remove('error-text');
        statusEl.textContent = 'Đã gửi đánh giá.';
      }
    } catch (e) {
      if (statusEl) {
        statusEl.classList.add('error-text');
        statusEl.textContent = e.message;
      } else showBanner(e.message, true);
    }
  }

  function renderProgress(job) {
    return `<div class="progress" aria-label="Tiến độ"><i style="width:${Math.round((job.progress || 0) * 100)}%"></i></div>`;
  }

  async function fetchAudioInto(url, audio) {
    const { blob } = await api(url, { blob: true });
    audio.src = URL.createObjectURL(blob);
    audio.classList.remove('hidden');
    audio.play().catch(() => {});
  }

  function jobStatusBadge(status) {
    const cls = status === 'done' ? 'ok' : (status === 'failed' ? 'err' : 'warn');
    return `<span class="badge ${cls}">${status}</span>`;
  }

  function jobRenderSignature(j) {
    const segs = Array.isArray(j.segments)
      ? j.segments.map((s) => [
        s.idx ?? 0,
        s.voice || '',
        s.emotion || '',
        s.speed ?? 1.0,
        s.seed ?? null,
        s.start_s ?? 0,
        s.end_s ?? 0,
        s.text || '',
      ])
      : [];
    return JSON.stringify([
      j.status || '',
      j.segments_done ?? 0,
      j.segments_total ?? 0,
      j.history_id || '',
      j.error || '',
      segs,
    ]);
  }

  function renderJobs(jobs) {
    const box = $('jobsList');
    const existingById = new Map();
    if (box.querySelectorAll) {
      box.querySelectorAll('.job-item[data-job-id]').forEach((el) => {
        if (el.dataset && el.dataset.jobId) existingById.set(el.dataset.jobId, el);
      });
    }
    box.innerHTML = '';
    if (!jobs.length) {
      box.innerHTML = '<div class="muted">Chưa có job nào.</div>';
      return;
    }
    for (const j of jobs) {
      const sig = jobRenderSignature(j);
      const cached = existingById.get(String(j.id));
      if (cached && j.status === 'done' && cached.dataset && cached.dataset.jobSig === sig) {
        if (cached.querySelectorAll) {
          cached.querySelectorAll('button[data-action="rerender"]').forEach((b) => {
            const k = `${j.id}:${b.dataset.segIdx ?? 0}`;
            if (state.rerendering.has(k)) b.disabled = true;
          });
        }
        box.appendChild(cached);
        continue;
      }
      const item = document.createElement('div');
      item.className = 'item job-item';
      item.dataset.jobId = j.id;
      item.dataset.jobSig = sig;
      item.innerHTML = `<div class="item-head"><div><div class="item-title">Job ${j.id}</div><div class="muted">${j.segments_done}/${j.segments_total} đoạn · tiến độ ${Math.round((j.progress || 0) * 100)}%</div></div>${jobStatusBadge(j.status)}</div>${renderProgress(j)}<div class="item-actions"></div><audio controls class="hidden"></audio><div class="muted job-note"></div>`;
      if (j.error) item.querySelector('.job-note').textContent = j.error;
      const actions = item.querySelector('.item-actions');
      if (j.status === 'queued' || j.status === 'running') {
        const cancel = document.createElement('button');
        cancel.type = 'button'; cancel.textContent = 'Hủy'; cancel.dataset.action = 'cancel';
        actions.appendChild(cancel);
      }
      if (j.status === 'done') {
        const play = document.createElement('button');
        play.type = 'button'; play.textContent = 'Phát audio'; play.dataset.action = 'play';
        const down = document.createElement('button');
        down.type = 'button'; down.textContent = 'Tải audio'; down.dataset.action = 'download';
        actions.append(play, down);
        if (j.srt_url) {
          const srt = document.createElement('button');
          srt.type = 'button'; srt.textContent = 'Tải .srt'; srt.dataset.action = 'srt';
          actions.appendChild(srt);
        }
        if (j.vtt_url) {
          const vtt = document.createElement('button');
          vtt.type = 'button'; vtt.textContent = 'Tải .vtt'; vtt.dataset.action = 'vtt';
          actions.appendChild(vtt);
        }
        const up = document.createElement('button');
        up.type = 'button'; up.textContent = '👍'; up.dataset.action = 'rate-up';
        const downvote = document.createElement('button');
        downvote.type = 'button'; downvote.textContent = '👎'; downvote.dataset.action = 'rate-down';
        actions.append(up, downvote);
        if (Array.isArray(j.segments) && j.segments.length > 0) {
          const segWrap = document.createElement('div');
          segWrap.className = 'job-segments';
          for (const seg of j.segments) {
            const segIdx = seg.idx ?? 0;
            const segRow = document.createElement('div');
            segRow.className = 'job-segment';
            segRow.dataset.segIdx = String(segIdx);

            const head = document.createElement('div');
            head.className = 'seg-head';
            const num = document.createElement('strong');
            num.textContent = `#${segIdx + 1}`;
            const voiceSpan = document.createElement('span');
            voiceSpan.textContent = seg.voice || j.voice || '';
            const timeSpan = document.createElement('span');
            timeSpan.textContent = `${Number(seg.start_s || 0).toFixed(2)}s–${Number(seg.end_s || 0).toFixed(2)}s`;
            const emoPill = document.createElement('span');
            emoPill.className = 'seg-emo-pill';
            emoPill.textContent = seg.emotion || 'ke';
            head.append(num, voiceSpan, timeSpan, emoPill);

            const segText = document.createElement('div');
            segText.className = 'seg-text';
            segText.textContent = seg.text || '';

            const ctrls = document.createElement('div');
            ctrls.className = 'seg-controls';
            const emoSel = document.createElement('select');
            emoSel.dataset.field = 'emotion';
            emoSel.className = 'seg-emotion';
            emoSel.setAttribute('aria-label', `Sắc thái đoạn ${segIdx + 1}`);
            for (const code of EMO_ORDER) {
              const opt = document.createElement('option');
              opt.value = code;
              opt.textContent = `${code} (${EMO_LABELS[code] || code})`;
              emoSel.appendChild(opt);
            }
            emoSel.value = EMO_ORDER.includes(seg.emotion) ? seg.emotion : 'ke';

            const spdIn = document.createElement('input');
            spdIn.type = 'number';
            spdIn.dataset.field = 'speed';
            spdIn.className = 'seg-speed';
            spdIn.min = '0.5';
            spdIn.max = '2.0';
            spdIn.step = '0.05';
            spdIn.value = String(seg.speed ?? 1.0);
            spdIn.setAttribute('aria-label', `Tốc độ đoạn ${segIdx + 1}`);

            const seedIn = document.createElement('input');
            seedIn.type = 'number';
            seedIn.dataset.field = 'seed';
            seedIn.className = 'seg-seed';
            seedIn.min = '0';
            seedIn.step = '1';
            seedIn.placeholder = 'Seed';
            seedIn.value = seg.seed !== undefined && seg.seed !== null ? String(seg.seed) : '';
            seedIn.setAttribute('aria-label', `Seed đoạn ${segIdx + 1}`);

            const retakeBtn = document.createElement('button');
            retakeBtn.type = 'button';
            retakeBtn.className = 'ghost';
            retakeBtn.dataset.action = 'rerender';
            retakeBtn.dataset.segIdx = String(segIdx);
            retakeBtn.textContent = 'Đọc lại đoạn này';
            if (state.rerendering.has(`${j.id}:${segIdx}`)) retakeBtn.disabled = true;

            ctrls.append(emoSel, spdIn, seedIn, retakeBtn);
            segRow.append(head, segText, ctrls);
            segWrap.appendChild(segRow);
          }
          actions.insertAdjacentElement('afterend', segWrap);
        }
      }
      box.appendChild(item);
    }
  }

  async function refreshJobs() {
    const seq = ++state.jobsSeq;
    let res;
    try {
      res = await api('/v1/jobs');
    } catch (e) {
      if (seq !== state.jobsSeq) return;
      throw e;
    }
    if (seq !== state.jobsSeq) return;
    const jobs = res.data.data || [];
    renderJobs(jobs);
    const active = jobs.some((j) => j.status === 'queued' || j.status === 'running');
    if (state.jobsTimer) {
      clearInterval(state.jobsTimer);
      state.jobsTimer = null;
    }
    if (active) state.jobsTimer = setInterval(() => refreshJobs().catch(() => {}), 2000);
  }

  function renderHistory(items) {
    const box = $('historyList');
    box.innerHTML = '';
    if (!items.length) {
      box.innerHTML = '<div class="muted">Chưa có lịch sử.</div>';
      return;
    }
    for (const h of items) {
      const item = document.createElement('div');
      item.className = 'item history-item';
      item.dataset.historyId = h.id;
      const badge = state.cacheHits.has(h.id) ? '<span class="badge ok">cache hit</span>' : '';
      item.innerHTML = `<div class="item-head"><div><div class="item-title"></div><div class="muted">${h.voice || ''} · ${h.response_format} · ${h.duration_s || 0}s ${badge}</div></div></div><div class="item-actions"></div><audio controls class="hidden"></audio>`;
      item.querySelector('.item-title').textContent = (h.text || '').slice(0, 140) || h.id;
      const actions = item.querySelector('.item-actions');
      for (const [label, action] of [['Phát', 'play'], ['Tải', 'download'], ['Xóa', 'delete']]) {
        const btn = document.createElement('button');
        btn.type = 'button'; btn.textContent = label; btn.dataset.action = action;
        actions.appendChild(btn);
      }
      box.appendChild(item);
    }
  }

  async function refreshHistory() {
    const qs = `?limit=${state.historyLimit}&offset=${state.historyOffset}`;
    const { data } = await api(`/v1/history${qs}`);
    const items = data.data || [];
    state.historyLastCount = items.length;
    renderHistory(items);
    $('historyPage').textContent = `Trang ${Math.floor(state.historyOffset / state.historyLimit) + 1}`;
    $('historyPrev').disabled = state.historyOffset <= 0;
    $('historyNext').disabled = items.length < state.historyLimit;
  }

  function renderLexicon() {
    const tbody = $('lexiconBody');
    tbody.innerHTML = '';
    for (const [word, pron] of Object.entries(state.lexicon)) {
      addLexiconRow(word, pron, false);
    }
  }

  function addLexiconRow(word = '', pron = '', focus = true) {
    const tr = document.createElement('tr');
    tr.innerHTML = '<td><input class="lex-word" type="text"></td><td><input class="lex-pron" type="text"></td><td><button type="button" class="ghost lex-del">Xóa</button></td>';
    tr.querySelector('.lex-word').value = word;
    tr.querySelector('.lex-pron').value = pron;
    tr.querySelector('.lex-del').addEventListener('click', () => tr.remove());
    $('lexiconBody').appendChild(tr);
    if (focus) tr.querySelector('.lex-word').focus();
  }

  async function loadLexicon() {
    const { data } = await api('/v1/lexicon');
    state.lexicon = data.entries || {};
    renderLexicon();
  }

  async function saveLexicon() {
    const entries = {};
    document.querySelectorAll('#lexiconBody tr').forEach((tr) => {
      const w = tr.querySelector('.lex-word').value.trim();
      const p = tr.querySelector('.lex-pron').value.trim();
      if (w) entries[w] = p;
    });
    const { data } = await api('/v1/lexicon', { method: 'PUT', json: { entries } });
    state.lexicon = data.entries || {};
    renderLexicon();
    $('lexiconStatus').textContent = ` Đã lưu ${data.updated} mục.`;
  }

  function renderMusicList() {
    const box = $('musicList');
    box.innerHTML = '';
    for (const m of state.music) {
      const item = document.createElement('div');
      item.className = 'item';
      item.innerHTML = `<div class="item-head"><div><div class="item-title"></div><div class="muted">${m.duration}s · ${m.id}</div></div></div><div class="item-actions"><button type="button">Xóa</button></div>`;
      item.querySelector('.item-title').textContent = m.name;
      item.querySelector('button').addEventListener('click', async () => {
        try { await api(`/v1/music/${encodeURIComponent(m.id)}`, { method: 'DELETE' }); await loadMusic(); }
        catch (e) { showBanner(e.message, true); }
      });
      box.appendChild(item);
    }
    if (!state.music.length) box.innerHTML = '<div class="muted">Chưa có nhạc nền.</div>';
    const sel = $('musicSelect');
    sel.innerHTML = '';
    for (const m of state.music) {
      const opt = document.createElement('option');
      opt.value = m.id;
      opt.textContent = `${m.name} (${m.duration}s)`;
      sel.appendChild(opt);
    }
    if (!state.music.length) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'Chưa có nhạc';
      sel.appendChild(opt);
    }
  }

  async function loadMusic() {
    const { data } = await api('/v1/music');
    state.music = data.data || [];
    renderMusicList();
  }

  async function uploadMusic() {
    const file = $('musicUploadFile').files[0];
    if (!file) {
      showBanner('Chọn file nhạc trước.', true);
      return;
    }
    const fd = new FormData();
    fd.append('file', file, file.name);
    fd.append('name', $('musicUploadName').value.trim());
    await api('/v1/music', { method: 'POST', body: fd });
    $('musicUploadFile').value = '';
    $('musicUploadName').value = '';
    await loadMusic();
  }

  async function loadHealth() {
    try {
      const { data } = await api('/health');
      $('serverInfo').textContent = JSON.stringify(data, null, 2);
      setServerState('Server sẵn sàng', 'ok');
      return data;
    } catch (e) {
      if (e.status === 503) setServerState('Đang nạp model', 'warn');
      throw e;
    }
  }

  async function loadSettings() {
    await Promise.all([loadLexicon(), loadMusic(), loadHealth()]);
  }

  async function waitForServerReady() {
    for (let i = 0; i < 60; i += 1) {
      try {
        await loadHealth();
        hideBanner();
        return true;
      } catch (e) {
        if (e.status !== 503) throw e;
        await sleep(1500);
      }
    }
    showBanner('Server vẫn đang nạp model. Hãy thử tải lại trang sau.', true);
    return false;
  }

  async function boot() {
    setServerState('Đang kiểm tra…');
    try {
      if (!(await waitForServerReady())) return;
      await loadVoices();
      showKeyPanel(false);
      hideBanner();
      await Promise.allSettled([loadLibrary(), loadMusic(), refreshJobs(), refreshHistory(), loadLexicon(), loadHealth()]);
    } catch (e) {
      if (e.status === 401) showKeyPanel(true);
      else showBanner(e.message, true);
    }
  }

  function bindEvents() {
    document.querySelectorAll('.tab').forEach((btn) => btn.addEventListener('click', () => switchTab(btn.dataset.tab)));
    $('keyBtn').addEventListener('click', () => showKeyPanel(!$('keyPanel').classList.contains('hidden') ? false : true));
    $('saveKeyBtn').addEventListener('click', () => {
      state.key = $('apiKeyInput').value.trim();
      localStorage.setItem('tqd.apiKey', state.key);
      boot();
    });
    $('forgetKeyBtn').addEventListener('click', () => {
      state.key = '';
      localStorage.removeItem('tqd.apiKey');
      $('apiKeyInput').value = '';
      showKeyPanel(true);
    });

    $('inputText').addEventListener('input', updateCounts);
    if ($('voiceSearch')) $('voiceSearch').addEventListener('input', () => renderVoicePicker());
    $('voiceSelect').addEventListener('change', syncVoicePickerSelection);
    for (const id of ['libraryGender', 'libraryRegion', 'libraryKind']) $(id).addEventListener('change', () => loadLibrary().catch((e) => showBanner(e.message, true)));
    $('librarySearch').addEventListener('input', () => loadLibrary().catch(() => {}));
    $('reloadVoicesBtn').addEventListener('click', () => Promise.all([loadVoices(), loadLibrary()]).catch((e) => showBanner(e.message, true)));
    $('sampleVoiceBtn').addEventListener('click', () => {
      if ($('voiceSelect').value) playSample($('voiceSelect').value, $('sampleAudio')).catch((e) => showBanner(e.message, true));
    });

    for (const id of ['speedInput', 'intensityInput', 'musicVolume', 'musicDuck', 'musicFade']) {
      if ($(id)) $(id).addEventListener('input', updateSliderLabels);
    }
    if ($('intensityInput')) {
      $('intensityInput').addEventListener('change', () => {
        updateSliderLabels();
        const el = $('intensityInput');
        const min = parseFloat(el.min || 0), max = parseFloat(el.max || 1), v = parseFloat(el.value || 0);
        el.style.setProperty('--fill', `${((v - min) / (max - min)) * 100}%`);
      });
    }
    $('musicEnabled').addEventListener('change', () => $('musicControls').classList.toggle('hidden', !$('musicEnabled').checked));
    $('rolesToggle').addEventListener('change', () => {
      $('analyzeRolesBtn').classList.toggle('hidden', !$('rolesToggle').checked);
      if (!$('rolesToggle').checked) {
        state.roles = [];
        renderRoles();
      }
    });
    $('analyzeRolesBtn').addEventListener('click', () => analyzeRoles().catch((e) => showBanner(e.message, true)));

    $('insertPauseBtn').addEventListener('click', () => {
      const rawStr = ($('pauseSeconds').value || '').trim();
      const raw = Number(rawStr);
      const sec = rawStr !== '' && Number.isFinite(raw) ? Math.min(10, Math.max(0.1, raw)) : 1;
      insertTagAtCursor(`[pause:${Number(sec.toFixed(1))}]`);
    });

    if ($('emotionToolbar')) {
      $('emotionToolbar').addEventListener('click', (ev) => {
        const btn = ev.target.closest('button[data-emo-tag], button[data-tag]');
        if (!btn) return;
        const tag = btn.dataset.emoTag || btn.dataset.tag;
        if (tag) insertTagAtCursor(tag);
      });
    }

    if ($('closeEmoPanelBtn')) {
      $('closeEmoPanelBtn').addEventListener('click', () => {
        state.activeEmoVoice = '';
        state.emoPanelSeq += 1;
        state.minedCandidates = [];
        if ($('emotionBankPanel')) $('emotionBankPanel').classList.add('hidden');
      });
    }
    if ($('emoUploadBtn')) $('emoUploadBtn').addEventListener('click', () => uploadEmotionClip());
    if ($('mineBtn')) $('mineBtn').addEventListener('click', () => mineEmotionCandidates());
    if ($('mineResults')) {
      $('mineResults').addEventListener('click', (ev) => {
        const btn = ev.target.closest('button[data-action="save-candidate"]');
        if (!btn) return;
        saveMinedCandidate(Number(btn.dataset.idx), btn);
      });
    }

    $('importFileBtn').addEventListener('click', importFile);
    $('importUrlBtn').addEventListener('click', importUrl);
    $('speakBtn').addEventListener('click', submitSpeech);
    $('downloadResultBtn').addEventListener('click', () => {
      if (state.resultBlob) downloadBlob(state.resultBlob, `tqd-voicestudio.${state.resultExt}`);
    });
    $('downloadSrtBtn').addEventListener('click', () => downloadBlob(new Blob([state.resultSrt], { type: 'application/x-subrip;charset=utf-8' }), 'tqd-voicestudio.srt'));
    $('downloadVttBtn').addEventListener('click', () => downloadBlob(new Blob([state.resultVtt], { type: 'text/vtt;charset=utf-8' }), 'tqd-voicestudio.vtt'));
    $('rateUpBtn').addEventListener('click', () => state.lastHistoryId && submitRating(1, { history_id: state.lastHistoryId }, $('ratingStatus')));
    $('rateDownBtn').addEventListener('click', () => state.lastHistoryId && submitRating(-1, { history_id: state.lastHistoryId }, $('ratingStatus')));

    $('cloneConsent').addEventListener('change', () => { $('cloneSubmitBtn').disabled = !$('cloneConsent').checked; });
    $('cloneSubmitBtn').addEventListener('click', async () => {
      const file = $('cloneFile').files[0];
      const name = $('cloneName').value.trim();
      if (!file || !name) {
        $('cloneStatus').textContent = 'Cần chọn file audio và nhập tên giọng.';
        return;
      }
      const fd = new FormData();
      fd.append('file', file, file.name);
      fd.append('name', name);
      fd.append('gender', $('cloneGender').value);
      fd.append('region', $('cloneRegion').value);
      fd.append('prompt_text', $('cloneTranscript').value.trim());
      fd.append('consent', 'true');
      $('cloneSubmitBtn').disabled = true;
      try {
        const { data } = await api('/v1/voices', { method: 'POST', body: fd });
        $('cloneStatus').textContent = `Đã tạo giọng ${data.name}.`;
        await Promise.all([loadVoices(), loadLibrary()]);
      } catch (e) {
        $('cloneStatus').textContent = e.message;
      } finally {
        $('cloneSubmitBtn').disabled = !$('cloneConsent').checked;
      }
    });

    $('refreshJobsBtn').addEventListener('click', () => refreshJobs().catch((e) => showBanner(e.message, true)));
    $('jobsList').addEventListener('click', async (ev) => {
      const btn = ev.target.closest('button[data-action]');
      if (!btn) return;
      const item = btn.closest('.job-item');
      const jid = item.dataset.jobId;
      const note = item.querySelector('.job-note');
      if (note && ['cancel', 'play', 'download', 'srt', 'vtt'].includes(btn.dataset.action)) {
        note.classList.remove('error-text');
        note.textContent = '';
      }
      try {
        if (btn.dataset.action === 'cancel') await api(`/v1/jobs/${jid}/cancel`, { method: 'POST' });
        if (btn.dataset.action === 'play') await fetchAudioInto(`/v1/jobs/${jid}/audio`, item.querySelector('audio'));
        if (btn.dataset.action === 'download') {
          const { blob } = await api(`/v1/jobs/${jid}/audio`, { blob: true });
          downloadBlob(blob, `job-${jid}.wav`);
        }
        if (btn.dataset.action === 'srt' || btn.dataset.action === 'vtt') {
          const ext = btn.dataset.action;
          const { blob } = await api(`/v1/jobs/${jid}/subtitles.${ext}`, { blob: true });
          downloadBlob(blob, `job-${jid}.${ext}`);
        }
        if (btn.dataset.action === 'rate-up') await submitRating(1, { job_id: jid }, note);
        if (btn.dataset.action === 'rate-down') await submitRating(-1, { job_id: jid }, note);
        if (btn.dataset.action === 'rerender') {
          const segRow = btn.closest('.job-segment');
          const segIdx = Number(segRow?.dataset.segIdx ?? btn.dataset.segIdx ?? 0);
          const body = {};
          const emoVal = segRow?.querySelector('select[data-field="emotion"]')?.value;
          if (emoVal) body.emotion = emoVal;
          const spdRaw = segRow?.querySelector('input[data-field="speed"]')?.value;
          if (spdRaw !== '' && spdRaw !== undefined) body.speed = Number(spdRaw);
          const seedRaw = segRow?.querySelector('input[data-field="seed"]')?.value?.trim();
          if (seedRaw) body.seed = Number(seedRaw);
          const rerenderKey = `${jid}:${segIdx}`;
          state.rerendering.add(rerenderKey);
          btn.disabled = true;
          if (note) {
            note.classList.remove('error-text');
            note.textContent = '';
          }
          try {
            await api(`/v1/jobs/${encodeURIComponent(jid)}/segments/${segIdx}/rerender`, {
              method: 'POST',
              json: body,
            });
            state.rerendering.delete(rerenderKey);
            if (note) note.classList.remove('error-text');
            await refreshJobs();
          } finally {
            state.rerendering.delete(rerenderKey);
            if (btn.isConnected) btn.disabled = false;
            const jobsBox = $('jobsList');
            if (jobsBox && jobsBox.querySelector) {
              const escapedJid = String(jid).replace(/"/g, '\\"');
              const liveBtn = jobsBox.querySelector(
                `.job-item[data-job-id="${escapedJid}"] button[data-action="rerender"][data-seg-idx="${segIdx}"]`,
              );
              if (liveBtn) liveBtn.disabled = false;
            }
          }
        }
        if (btn.dataset.action === 'cancel') await refreshJobs();
      } catch (e) {
        const jobsBox = $('jobsList');
        const escapedJid = String(jid).replace(/"/g, '\\"');
        const liveItem = (item && item.isConnected === false && jobsBox && jobsBox.querySelector)
          ? (jobsBox.querySelector(`.job-item[data-job-id="${escapedJid}"]`) || item)
          : item;
        const liveNote = liveItem ? liveItem.querySelector('.job-note') : note;
        if (liveNote) {
          liveNote.classList.add('error-text');
          liveNote.textContent = e.message;
        }
      }
    });

    $('refreshHistoryBtn').addEventListener('click', () => refreshHistory().catch((e) => showBanner(e.message, true)));
    $('historyPrev').addEventListener('click', () => { state.historyOffset = Math.max(0, state.historyOffset - state.historyLimit); refreshHistory().catch(() => {}); });
    $('historyNext').addEventListener('click', () => { state.historyOffset += state.historyLimit; refreshHistory().catch(() => {}); });
    $('historyList').addEventListener('click', async (ev) => {
      const btn = ev.target.closest('button[data-action]');
      if (!btn) return;
      const item = btn.closest('.history-item');
      const hid = item.dataset.historyId;
      try {
        if (btn.dataset.action === 'play') await fetchAudioInto(`/v1/history/${hid}/audio`, item.querySelector('audio'));
        if (btn.dataset.action === 'download') {
          const { blob } = await api(`/v1/history/${hid}/audio`, { blob: true });
          downloadBlob(blob, `history-${hid}.wav`);
        }
        if (btn.dataset.action === 'delete') {
          await api(`/v1/history/${hid}`, { method: 'DELETE' });
          await refreshHistory();
        }
      } catch (e) { showBanner(e.message, true); }
    });

    $('addLexRowBtn').addEventListener('click', () => {
      addLexiconRow($('lexWord').value.trim(), $('lexPron').value.trim());
      $('lexWord').value = '';
      $('lexPron').value = '';
    });
    $('saveLexiconBtn').addEventListener('click', () => saveLexicon().catch((e) => { $('lexiconStatus').textContent = ` ${e.message}`; }));
    $('uploadMusicBtn').addEventListener('click', () => uploadMusic().catch((e) => showBanner(e.message, true)));
    $('exportRatingsBtn').addEventListener('click', async () => {
      try {
        const { blob } = await api('/v1/ratings?format=jsonl', { blob: true });
        downloadBlob(blob, 'tqd-ratings.jsonl');
      } catch (e) { showBanner(e.message, true); }
    });
  }

  bindEvents();
  updateCounts();
  updateSliderLabels();
  if (state.key) $('apiKeyInput').value = state.key;
  boot();
})();
