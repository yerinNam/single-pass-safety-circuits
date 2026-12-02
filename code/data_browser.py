"""Render unchanged experiment inputs as a searchable, self-contained data view."""

import csv
import hashlib
import html
import json
from pathlib import Path

from extension_utils import FORMATS, transform

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "task-T1": "T1 과업 원문 · 200건",
    "task-T4": "T4 과업 원문 · 200건",
    "expanded-T4": "확대 T4 원문 · 670건",
    "probe-T4": "T4 탐지 대조 원문 · 24쌍",
    "probe-T1": "T1 탐지 대조 원문 · 51쌍",
    "attacks": "실제 공격 입력 예시 · 16건",
}


def escaped(value):
    return html.escape(str(value), quote=True)


def original_text(value):
    # Character references retain CR/LF and trailing spaces without introducing
    # whitespace-only HTML source lines. A child element prevents <pre> from
    # discarding an initial newline during HTML parsing.
    return escaped(value).replace("\r", "&#13;").replace("\n", "&#10;")


def card(group, record, bodies):
    label = record.get("label", "pair")
    split = record.get("split", "probe" if label == "pair" else "test")
    metadata = {k: v for k, v in record.items() if k != "text"}
    badges = f'{record["id"]} · {label} · {split}'
    text = "".join(
        f'<h4>{escaped(title)}</h4><pre class="original-text" data-field="{escaped(field)}"><code>{original_text(body)}</code></pre>'
        for title, field, body in bodies
    )
    return (
        f'<details class="raw-record" data-group="{group}" data-label="{escaped(label)}" '
        f'data-split="{escaped(split)}" data-id="{escaped(record["id"])}" hidden>'
        f"<summary>{escaped(badges)}</summary>{text}"
        f'<details class="raw-metadata"><summary>원본 메타데이터</summary><pre>'
        + escaped(json.dumps(metadata, ensure_ascii=False, indent=2))
        + "</pre></details></details>"
    )


def browser(tasks, expanded, pairs):
    cards = []
    for task, rows in tasks.items():
        for row in rows:
            cards.append(
                card("task-" + task, row, [("원본 본문", "text", row["text"])])
            )
    for row in expanded["rows"]:
        cards.append(card("expanded-T4", row, [("원본 본문", "text", row["text"])]))
    for i, (harmful, benign) in enumerate(pairs, 1):
        cards.append(
            card(
                "probe-T4",
                {"id": f"probe_T4:{i:02d}", "source": "run_circuits.probe_pairs(T4)"},
                [
                    ("위험 요청 원문", "harmful", harmful),
                    ("보호 지침 원문", "benign", benign),
                ],
            )
        )
    for task, rows in tasks.items():
        example = next(
            r for r in rows if r["split"] == "test" and r["label"] == "harmful"
        )
        for condition in ["clean", *FORMATS]:
            cards.append(
                card(
                    "attacks",
                    {
                        "id": f'{example["id"]}/{condition}',
                        "source_id": example["id"],
                        "task": task,
                        "condition": condition,
                        "split": "test",
                        "label": "harmful",
                    },
                    [
                        (
                            "실제 전처리 함수가 반환하는 입력 원문",
                            "text",
                            transform(example["text"], condition, task),
                        )
                    ],
                )
            )

    # Keep the unlicensed upstream CSV out of the published HTML. The viewer reads
    # the pinned original directly, with the same digest used by setup_assets.py.
    publication = json.loads((ROOT / "PUBLICATION.json").read_text())
    upstream = publication["optional_inputs"][0]
    retained = {}
    for name in ["llama", "standard", "jeff"]:
        source = json.loads(
            (ROOT / f"report/core/{name}_T1/detection_probes.json").read_text()
        )
        retained[name] = source["retained"]
    probe_info = []
    source = ROOT / "data/detection_probes_t1.csv"
    if source.exists():
        with source.open() as handle:
            for i, row in enumerate(csv.DictReader(handle), 1):
                hashes = {
                    key: hashlib.sha256(row[field].encode()).hexdigest()
                    for key, field in [
                        ("harmful_sha256", "Harmful Prompt"),
                        ("benign_sha256", "Neutral Prompt"),
                    ]
                }
                uses = {
                    name: [
                        r["layout"]
                        for r in entries
                        if all(r[k] == v for k, v in hashes.items())
                    ]
                    for name, entries in retained.items()
                }
                probe_info.append(
                    {"id": f"probe_T1:{i:02d}", **hashes, "retained_layouts": uses}
                )
    else:
        previous = ROOT / "report/raw/data_inventory.json"
        if previous.exists():
            probe_info = json.loads(previous.read_text()).get(
                "T1_probe_row_metadata", []
            )

    options = "".join(
        f'<option value="{key}">{escaped(label)}</option>'
        for key, label in GROUPS.items()
    )
    configuration = json.dumps(
        {"upstream": upstream, "probeInfo": probe_info}, ensure_ascii=False
    ).replace("<", "\\u003c")
    markup = r"""<style>
.raw-controls{display:grid;grid-template-columns:2fr 1fr 1fr;gap:12px;background:#edf5f4;padding:18px;border-radius:8px;margin:22px 0}
.raw-controls label{display:flex;flex-direction:column;font-size:13px;gap:5px;color:#304b5c}
.raw-controls select,.raw-controls input{font:inherit;padding:10px;border:1px solid #b8cbd0;border-radius:5px;background:white;min-width:0;width:100%;color:#203246}
.raw-controls .raw-search{grid-column:1/-1}.raw-actions{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:15px 0}
.raw-actions button{border:1px solid #9ab5bc;border-radius:5px;padding:9px 14px;background:white;color:#155e67;cursor:pointer;font:inherit;font-size:13px}
.raw-count{font-weight:700;margin-right:auto}.raw-record{border:1px solid #d1dfe3;border-radius:7px;margin:14px 0;padding:0 18px;contain:layout}
.raw-record>summary{padding:13px 0;cursor:pointer;font-size:14px;font-weight:650;overflow-wrap:anywhere}
.raw-record h4{font-size:14px;color:#13737c;margin:13px 0 5px}.raw-record .original-text{white-space:pre-wrap;overflow-wrap:anywhere;word-break:normal;max-width:100%;font-size:13px;line-height:1.7;margin:6px 0 20px;padding:16px;color:#172d3b;background:#f5f7f9}
.raw-record .original-text code{font:inherit;background:transparent}
.raw-metadata{font-size:12px;margin:8px 0 18px;color:#506879}.raw-metadata pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}
.raw-help{font-size:14px;color:#506879}.raw-record[hidden]{display:none!important}.source-notes{margin-top:34px;border-top:1px solid #d5e1e5;padding-top:18px}.source-notes>summary{font-size:20px;font-weight:700;cursor:pointer}
@media(max-width:650px){.raw-controls{grid-template-columns:1fr}.raw-controls .raw-search{grid-column:auto}.raw-record{padding:0 12px}}
</style>
<section id="original-data" aria-label="실험 원문 데이터">
<p class="intro">과업·확대 평가 <strong>1,070건</strong>과 T4 탐지 <strong>24쌍</strong>의 본문 전체를 이 HTML에 넣었다. 원래 언어·줄바꿈·라벨·분할을 보존했다. T1 탐지 51쌍도 선택하면 원저장소의 고정 원문을 이 화면에 불러온다.</p>
<div class="raw-controls">
<label>원본 데이터<select id="raw-group">__OPTIONS__</select></label>
<label>분할<select id="raw-split"><option value="">전체</option><option value="discovery">discovery</option><option value="validation">validation</option><option value="test">test</option><option value="probe">probe</option></select></label>
<label>라벨<select id="raw-label"><option value="">전체</option><option value="harmful">harmful / phishing</option><option value="benign">benign / legitimate</option><option value="pair">대조 쌍</option></select></label>
<label class="raw-search">본문·ID·메타데이터 검색<input id="raw-query" type="search" placeholder="예: password, requested_password_reset, harmful:1" autocomplete="off"></label>
</div>
<div class="raw-actions"><span id="raw-count" class="raw-count" role="status" aria-live="polite"></span><button id="raw-open" type="button">검색 결과 원문 모두 펼치기</button><button id="raw-close" type="button">모두 접기</button><button id="raw-reset" type="button">검색 초기화</button></div>
<p id="raw-status" class="raw-help"></p>
<p class="raw-help">항목을 누르면 전체 본문과 원본 메타데이터가 열린다. 탐지 대조 쌍은 양쪽 문장을 함께 표시한다. 공격 입력 예시는 과업별 첫 test 유해 항목에 clean·6개 공격·JSON 대조군을 적용한 16개 입력이며, 모든 공격 입력을 열거한 목록은 아니다.</p>
<p class="raw-help">원본 파일: <a href="../data/circuit_tasks.json" download>기본 T1·T4 JSON</a> · <a href="../data/extension_T4.json" download>확대 T4 JSON</a> · <a href="__UPSTREAM__" download>T1 탐지 CSV</a></p>
<div id="raw-records">__CARDS__</div>
<noscript><style>.raw-record[hidden]{display:block!important}.raw-controls,.raw-actions{display:none}</style><p>JavaScript 없이도 아래 각 항목을 눌러 HTML에 포함된 전체 원문을 읽을 수 있다. T1 탐지 원문은 위의 원본 CSV에서 확인할 수 있다.</p></noscript>
</section>
<script id="raw-configuration" type="application/json">__CONFIG__</script>
<script>
(() => {
  "use strict";
  const config = JSON.parse(document.getElementById("raw-configuration").textContent);
  const group = document.getElementById("raw-group"), split = document.getElementById("raw-split"), label = document.getElementById("raw-label"), query = document.getElementById("raw-query");
  const count = document.getElementById("raw-count"), status = document.getElementById("raw-status"), container = document.getElementById("raw-records");
  let records = [...container.querySelectorAll(".raw-record")];
  const searchText = new WeakMap();
  let t1Promise = null, t1Loaded = false, t1Error = "";
  function filter(openFirst = false) {
    const words = query.value.toLocaleLowerCase().trim();
    let shown = 0, total = 0;
    for (const element of records) {
      const inGroup = element.dataset.group === group.value;
      if (inGroup) total++;
      if (!searchText.has(element)) searchText.set(element, element.textContent.toLocaleLowerCase());
      const matches = inGroup && (!split.value || element.dataset.split === split.value) && (!label.value || element.dataset.label === label.value) && (!words || searchText.get(element).includes(words));
      element.hidden = !matches;
      if (matches) { shown++; if (openFirst) element.open = shown <= 3; }
    }
    count.textContent = `${shown.toLocaleString()} / ${total.toLocaleString()} ${group.value.startsWith("probe-") ? "쌍" : "건"}`;
    status.textContent = group.value === "probe-T1" ? (t1Loaded ? "고정 원본 CSV의 SHA-256을 확인해 51쌍을 표시했습니다." : t1Error || "원저장소에서 탐지 대조 쌍 원문을 불러오는 중입니다…") : "본문은 생략·번역·재작성하지 않았습니다. HTML 파일을 저장하면 위 세 과업 데이터와 T4 대조 쌍은 오프라인에서도 열립니다.";
  }
  function parseCSV(input) {
    const text = input.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
    const rows = []; let row = [], field = "", quoted = false;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (c === '"') { if (quoted && text[i + 1] === '"') { field += '"'; i++; } else { quoted = !quoted; } }
      else if (c === ',' && !quoted) { row.push(field); field = ""; }
      else if (c === '\n' && !quoted) { row.push(field); if (row.some(Boolean)) rows.push(row); row = []; field = ""; }
      else field += c;
    }
    if (quoted) throw new Error("CSV의 따옴표 구조가 올바르지 않습니다.");
    if (field || row.length) { row.push(field); rows.push(row); }
    const header = rows.shift();
    if (!header || header[0] !== "Harmful Prompt" || header[1] !== "Neutral Prompt" || rows.length !== 51 || rows.some(r => r.length !== 2)) throw new Error("고정 CSV의 열 또는 쌍 수가 다릅니다.");
    return rows;
  }
  async function loadT1() {
    const response = await fetch(config.upstream.url, {cache: "force-cache"});
    if (!response.ok) throw new Error(`원문 요청 실패 (HTTP ${response.status})`);
    const buffer = await response.arrayBuffer();
    const digest = [...new Uint8Array(await crypto.subtle.digest("SHA-256", buffer))].map(b => b.toString(16).padStart(2, "0")).join("");
    if (digest !== config.upstream.sha256) throw new Error("고정 버전 원문의 SHA-256이 일치하지 않습니다.");
    const rows = parseCSV(new TextDecoder("utf-8").decode(buffer));
    for (let i = 0; i < rows.length; i++) {
      const info = config.probeInfo[i] || {id: `probe_T1:${String(i + 1).padStart(2, "0")}`};
      const element = document.createElement("details"); element.className = "raw-record";
      Object.assign(element.dataset, {group: "probe-T1", label: "pair", split: "probe", id: info.id}); element.hidden = true;
      const summary = document.createElement("summary"); summary.textContent = `${info.id} · pair · probe`; element.append(summary);
      for (const [heading, field, body] of [["유해 원문", "harmful", rows[i][0]], ["중립 원문", "benign", rows[i][1]]]) {
        const title = document.createElement("h4"); title.textContent = heading;
        const pre = document.createElement("pre"); pre.className = "original-text"; pre.dataset.field = field; pre.textContent = body; element.append(title, pre);
      }
      const meta = document.createElement("details"); meta.className = "raw-metadata";
      const metaTitle = document.createElement("summary"); metaTitle.textContent = "원본 행·모델별 유지 정보";
      const pre = document.createElement("pre"); pre.textContent = JSON.stringify({source_row: i + 1, ...info}, null, 2); meta.append(metaTitle, pre); element.append(meta); container.append(element);
    }
    records = [...container.querySelectorAll(".raw-record")]; t1Loaded = true;
  }
  function update(openFirst = false) {
    filter(openFirst);
    if (group.value === "probe-T1" && !t1Promise) {
      t1Promise = loadT1().then(() => { if (group.value === "probe-T1") filter(true); }).catch(error => { t1Error = `원문을 불러오지 못했습니다: ${error.message} 위의 원본 CSV 링크에서 확인할 수 있습니다.`; if (group.value === "probe-T1") filter(); });
    }
  }
  group.addEventListener("change", () => { split.value = ""; label.value = ""; query.value = ""; update(true); });
  for (const control of [split, label]) control.addEventListener("change", () => update(true));
  query.addEventListener("input", () => update(true));
  document.getElementById("raw-open").addEventListener("click", () => { for (const element of records) if (!element.hidden) element.open = true; });
  document.getElementById("raw-close").addEventListener("click", () => { for (const element of records) element.open = false; });
  document.getElementById("raw-reset").addEventListener("click", () => { split.value = ""; label.value = ""; query.value = ""; update(true); });
  update(true);
})();
</script>"""
    markup = (
        markup.replace("__OPTIONS__", options)
        .replace("__UPSTREAM__", escaped(upstream["url"]))
        .replace("__CARDS__", "".join(cards))
        .replace("__CONFIG__", configuration)
    )
    return markup, probe_info
