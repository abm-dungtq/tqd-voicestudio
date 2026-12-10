import re
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

import vizipvoice_openai_server as srv
from vizipvoice_addons import prosody


WEB_DIR = Path(__file__).resolve().parents[2] / "tqd_voicestudio" / "web"


class _DOMCollector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.html_attrs = {}
        self.ids = set()
        self.select_options = {}
        self._current_select = None
        self.attrs_by_id = {}

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        if tag == "html":
            self.html_attrs = attr_map
        if "id" in attr_map:
            el_id = attr_map["id"]
            self.ids.add(el_id)
            self.attrs_by_id[el_id] = attr_map
        if tag == "select":
            self._current_select = attr_map.get("id")
            if self._current_select:
                self.select_options[self._current_select] = []
        elif tag == "option" and self._current_select:
            self.select_options[self._current_select].append(attr_map.get("value", ""))

    def handle_endtag(self, tag):
        if tag == "select":
            self._current_select = None


def test_html_preserves_v03_and_exposes_v04_controls():
    html_text = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    dom = _DOMCollector()
    dom.feed(html_text)

    assert dom.html_attrs.get("lang") == "vi"

    v03_ids = {
        "inputText", "speakBtn", "insertPauseBtn", "pauseSeconds", "voiceSelect",
        "voicePicker", "speedInput", "formatSelect", "normalizeInput", "trimInput",
        "cacheInput", "qualityInput", "subtitlesInput", "backgroundJobInput",
        "rolesToggle", "analyzeRolesBtn", "musicEnabled", "libraryBody", "jobsList",
        "historyList", "cloneConsent", "cloneSubmitBtn",
    }
    assert v03_ids <= dom.ids

    v04_ids = {
        "presetSelect", "emotionSelect", "intensityInput", "intensityValue",
        "emotionToolbar", "emotionBankPanel", "emoSelect", "emoFile",
        "emoTranscript", "emoUploadBtn", "emoStatus", "mineFile", "mineTop",
        "mineBtn", "mineStatus", "mineResults",
    }
    assert v04_ids <= dom.ids

    assert set(prosody.PRESETS) <= set(dom.select_options["presetSelect"])
    assert {"", *prosody.EMOTIONS} <= set(dom.select_options["emotionSelect"])
    assert set(prosody.EMOTIONS) <= set(dom.select_options["emoSelect"])

    intensity = dom.attrs_by_id["intensityInput"]
    assert intensity.get("min") == "0"
    assert intensity.get("max") == "1"
    assert intensity.get("value") == "0.7"

    for tag in ("[trầm]", "[nhấn]", "[hỏi]", "[nhanh]", "[nhẹ]", "[kể]", "[/emo]"):
        assert tag in html_text

    # E2E requires #emoFile and #mineFile to stay visible (not hidden via proxyFile).
    assert "proxyFile(document.getElementById('emoFile')" not in html_text
    assert "proxyFile(document.getElementById('mineFile')" not in html_text

    # #emoStatus must not carry static error-text (toggled dynamically on error vs success).
    emo_status_classes = (dom.attrs_by_id["emoStatus"].get("class") or "").split()
    assert "status-text" in emo_status_classes
    assert "error-text" not in emo_status_classes


def test_web_ui_no_embedded_llm_keys_and_safe_contracts():
    html_text = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    js_text = (WEB_DIR / "app.js").read_text(encoding="utf-8")

    forbidden = (
        "api.openai.com",
        "generativelanguage.googleapis.com",
        "anthropic.com",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
    )
    for token in forbidden:
        assert token not in html_text
        assert token not in js_text

    # Backward-compatible synthesis payload & v0.4 fields
    assert "style: 'auto'" in js_text
    assert "preset:" in js_text
    assert "intensity:" in js_text

    # E2E wording and DOM constraints
    assert "sắc thái" in js_text
    assert "Đọc lại đoạn này" in js_text
    assert "encodeURIComponent(voiceName)" in js_text
    assert "fd.append('audio', file, file.name)" in js_text

    # Ensure .badge is only used in jobStatusBadge / history cache hit, never in .job-segment
    seg_block = js_text.split("if (Array.isArray(j.segments)")[1].split("actions.insertAdjacentElement")[0]
    assert "seg-emo-pill" in seg_block
    assert "'badge'" not in seg_block and '"badge"' not in seg_block and "badge " not in seg_block

    # Preserve mined candidates when saving/uploading; toggle error-text; guard mineTop
    assert "async function refreshEmotionBankList(" in js_text
    assert "setEmoStatus(" in js_text and "classList.toggle('error-text'" in js_text
    assert "Number.isFinite(rawTop)" in js_text
    save_fn = js_text.split("async function saveMinedCandidate(")[1].split("function updateSliderLabels(")[0]
    assert "refreshEmotionBankList(state.activeEmoVoice)" in save_fn
    assert "openEmotionBank(" not in save_fn
    assert "btn.textContent = 'Đã lưu'" in save_fn


def test_css_contains_v04_and_mobile_rules():
    css_text = (WEB_DIR / "app.css").read_text(encoding="utf-8")
    for sel in (
        ".prosody-controls",
        ".emo-toolbar",
        ".emotion-bank-panel",
        ".emo-subgrid",
        "#emoFile,#mineFile",
        ".job-segments",
        ".job-segment",
        ".seg-controls",
        ".seg-emo-pill",
    ):
        assert sel in css_text
    assert re.search(r"@media\s*\(max-width:\s*760px\)", css_text)


def test_fastapi_serves_v04_web_assets(monkeypatch):
    fake_eng = SimpleNamespace(list_voices=lambda: [])
    monkeypatch.setattr(srv, "API_KEY", "")
    monkeypatch.setattr(srv, "engine", fake_eng)
    client = TestClient(srv.app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "presetSelect" in r_html.text and "emotionBankPanel" in r_html.text

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "rerender" in r_js.text and "openEmotionBank" in r_js.text

    r_css = client.get("/static/app.css")
    assert r_css.status_code == 200
    assert ".job-segment" in r_css.text
