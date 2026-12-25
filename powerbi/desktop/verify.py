"""Checks the project inside a running Power BI Desktop: refresh, DAX, screenshots. Windows only, started by run.ps1.

    python powerbi/desktop/verify.py <engine port> <debugging port> <Desktop folder> <output folder>

pip install pythonnet websocket-client
"""
import base64
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import expected as E

PORT, DEBUG, BIN, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
REPORT = Path(__file__).resolve().parents[1] / "FraudModelValidation.Report" / "definition"
ERRORS = re.compile(r"can.t display|see details|something.s wrong|fix this|error fetching|couldn.t load|no longer available", re.I)


# ---------------------------------------------------------------- engine
def connect():
    import clr
    dll = next(p for n in ("Microsoft.PowerBI.AdomdClient.dll", "Microsoft.AnalysisServices.AdomdClient.dll")
               for p in BIN.rglob(n))
    print("ADOMD client:", dll)
    clr.AddReference(str(dll))
    from Microsoft.AnalysisServices.AdomdClient import AdomdConnection
    c = AdomdConnection(f"Data Source=localhost:{PORT}")
    c.Open()
    return c


def plain(v):
    name = type(v).__name__
    return None if v is None or name == "DBNull" else v if isinstance(v, (str, bool, int, float)) else float(str(v))


def query(connection, text):
    command = connection.CreateCommand()
    command.CommandText = text
    reader = command.ExecuteReader()
    try:
        rows = []
        while reader.Read():
            rows.append([plain(reader.GetValue(i)) for i in range(reader.FieldCount)])
        return rows
    finally:
        reader.Close()


def refresh(connection):
    db = query(connection, "SELECT [CATALOG_NAME] FROM $SYSTEM.DBSCHEMA_CATALOGS")[0][0]
    command = connection.CreateCommand()
    command.CommandText = json.dumps({"refresh": {"type": "full", "objects": [{"database": db}]}})
    command.ExecuteNonQuery()
    connection.ChangeDatabase(db)
    print("full refresh done:", db)


def run_checks(connection):
    report, failed = [], 0
    for check in E.checks() + E.controls():
        control = check["id"].startswith("control")
        try:
            rows = query(connection, check["dax"])
            faults = E.differences(check, rows)
        except Exception as e:   # a DAX error is a failure, not a crash of the report
            rows, faults = [], [f"DAX error: {str(e).splitlines()[0]}"]
        ok = bool(faults) if control else not faults
        failed += not ok
        report.append({**check, "received": rows, "differences": faults, "ok": ok})
        print("PASS" if ok else "FAIL", check["id"], f"({len(rows)} rows)", *(faults[:3] if faults else []), sep=" | ")
    (OUT / "dax_results.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return failed


# ---------------------------------------------------------------- report canvas
class Page:
    """Minimal client of the browser debugging protocol."""
    def __init__(self, target):
        import websocket
        self.ws, self.n = websocket.create_connection(target["webSocketDebuggerUrl"], timeout=60, suppress_origin=True), 0

    def call(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            answer = json.loads(self.ws.recv())
            if answer.get("id") == self.n:
                assert "error" not in answer, answer
                return answer["result"]

    def js(self, code):
        r = self.call("Runtime.evaluate", expression=code, returnByValue=True, awaitPromise=True)
        assert "exceptionDetails" not in r, r
        return r["result"].get("value")


    def click(self, code):
        """Real mouse click in the middle of the element returned by the JavaScript expression; False when there is none."""
        box = self.js(f"(() => {{const e = {code}; if (!e) return null; const b = e.getBoundingClientRect();"
                      "return [b.x + b.width / 2, b.y + b.height / 2]})()")
        for kind in ("mouseMoved", "mousePressed", "mouseReleased") if box else ():
            self.call("Input.dispatchMouseEvent", type=kind, x=box[0], y=box[1],
                      button="none" if kind == "mouseMoved" else "left", clickCount=int(kind != "mouseMoved"))
        return bool(box)

    def picture(self, name, **options):
        (OUT / name).write_bytes(base64.b64decode(self.call("Page.captureScreenshot", format="png", **options)["data"]))


def report_view():
    for _ in range(60):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{DEBUG}/json", timeout=20) as f:
                return Page(next(t for t in json.load(f) if t["url"].endswith("/reportView.html")))
        except (OSError, StopIteration):
            time.sleep(2)
    raise SystemExit("the report view of Desktop is not reachable")


FIND = "[...document.querySelectorAll('%s')].find(e => e.textContent.trim() === %s)"
VISUALS = r"""(() => {
  const area = document.querySelector('[data-testid="display-area"]');
  const seen = e => getComputedStyle(e).visibility === 'visible' && e.getBoundingClientRect().height > 0;
  const split = e => {   // words broken in the middle, on two lines
    const node = [...e.childNodes].find(n => n.nodeType === 3), range = document.createRange();
    return !node ? [] : [...node.data.matchAll(/[^\s-]+/g)].filter(m => {
      range.setStart(node, m.index); range.setEnd(node, m.index + m[0].length);
      return new Set([...range.getClientRects()].map(b => Math.round(b.top))).size > 1;
    }).map(m => m[0]);
  };
  return [...area.querySelectorAll('[data-testid="visual-container"]')].map(v => ({
    lines: v.innerText.split('\\n').map(t => t.trim()).filter(t => t),
    drawn: [...v.querySelectorAll('svg text')].map(t => t.textContent.trim()).filter(t => t),
    scrollbars: [...v.querySelectorAll('.scroll-bar-div, .scroll-bar, .scrollbar')].filter(seen).length,
    cut: [...v.querySelectorAll('div, span, h3, p')].filter(e => e.children.length === 0 && e.textContent.trim() && seen(e)
         && getComputedStyle(e).overflow === 'hidden' && (e.scrollWidth > e.clientWidth + 1 || e.scrollHeight > e.clientHeight + 3)
         && !/visually-hidden/.test(e.className)).map(e => e.textContent.trim()),
    split: [...v.querySelectorAll('div, span, h3, p')].filter(e => seen(e) && !/visually-hidden/.test(e.className)).flatMap(split),
  }));
})()"""


def close_callouts(view):
    for closer in (".tutorial-popup .close-btn", "single-page-coachmark button"):
        view.click(f"document.querySelector('{closer}')")
    time.sleep(2)


def user_refresh(view, connection):
    """What the README asks the user to do: click Refresh now. Returns the list of defects."""
    close_callouts(view)
    button, clicks = FIND % ("button", '"Refresh now"'), 0
    for i in range(60):
        if i % 10 == 0:   # the first click may only close the sign-in callout
            clicks += view.click(button)
        time.sleep(2)
        try:
            if query(connection, "EVALUATE ROW(\"n\", COUNTROWS('Input Drift'))")[0][0]:
                print(f"PASS | Refresh now: data loaded ({clicks} clicks)")
                return []
        except Exception:   # the tables cannot be queried while they are being loaded
            pass
    print(f"FAIL | Refresh now did not load the data ({clicks} clicks)")
    view.picture("refresh_failed.png")
    return ["Refresh now did not load the data"]


def check_page(view, page, texts):
    """Opens the page as a user does, takes the picture, returns the list of defects."""
    name = json.loads((page / "page.json").read_text(encoding="utf-8"))["displayName"]
    view.click(FIND % ('[role="tab"]', json.dumps(name))) or view.click(FIND % (".textLabel", json.dumps(name)))
    before = None
    for _ in range(40):   # until nothing changes any more
        time.sleep(3)
        now = view.js(VISUALS)
        if now == before:
            break
        before = now
    close_callouts(view)
    box = view.js("(() => {const b = document.querySelector('[data-testid=\"display-area\"]').getBoundingClientRect();"
                  "return {x: b.x, y: b.y, width: b.width, height: b.height}})()")
    # the pointer leaves the visuals, so that no hover effect is in the picture
    view.call("Input.dispatchMouseEvent", type="mouseMoved", x=box["x"] + 4, y=box["y"] + 4)
    time.sleep(2)
    view.picture(f"{page.name}.png", clip={**box, "scale": 1.5})
    visuals = view.js(VISUALS)
    (OUT / f"{page.name}.json").write_text(json.dumps(visuals, indent=1, ensure_ascii=False), encoding="utf-8")

    files = [json.loads(p.read_text(encoding="utf-8")) for p in page.glob("visuals/*/visual.json")]
    faults = [] if len(files) == len(visuals) else [f"{len(files)} visuals in the file, {len(visuals)} drawn"]
    for v in visuals:
        text = " ".join(v["lines"] + v["drawn"])
        faults += [f"error message: {text[:200]}"] if ERRORS.search(text) else []
        faults += [f"scrollbar in: {text[:60]}"] if v["scrollbars"] else []
        faults += [f"cut text: {t}" for t in v["cut"] + [t for t in v["lines"] + v["drawn"] if "…" in t or t.endswith("...")]]
        faults += [f"word on two lines: {t}" for t in v["split"]]
    for f in files:
        if f["name"] in texts:
            title = f["visual"]["visualContainerObjects"]["title"][0]["properties"]["text"]["expr"]["Literal"]["Value"][1:-1]
            found = [v for v in visuals if title in " ".join(v["lines"])]   # a long title takes two lines
            have = Counter(found[0]["lines"]) | Counter(found[0]["drawn"]) if len(found) == 1 else Counter()
            faults += [f"{f['name']}: not displayed: {dict(missing)}"] if (missing := Counter(texts[f["name"]]) - have) else []
    print("PASS" if not faults else "FAIL", f"page {name}: {len(visuals)} visuals", *faults, sep=" | ")
    return faults


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    engine, canvas = connect(), report_view()
    engine.ChangeDatabase(query(engine, "SELECT [CATALOG_NAME] FROM $SYSTEM.DBSCHEMA_CATALOGS")[0][0])
    defects = user_refresh(canvas, engine)
    refresh(engine)
    bad = run_checks(engine)
    expected_texts = E.displayed()
    pages = json.loads((REPORT / "pages" / "pages.json").read_text(encoding="utf-8"))["pageOrder"]
    defects += [d for p in pages for d in check_page(canvas, REPORT / "pages" / p, expected_texts)]
    canvas.picture("window.png")
    wrong = {**expected_texts, "recall": ["99.9%"]}
    print("control: the next line must report 99.9% as not displayed")
    caught = check_page(canvas, REPORT / "pages" / "monitoring", wrong)
    assert any("99.9%" in d for d in caught), "the display check must notice a wrong number"
    print(f"DAX checks failed: {bad}; display defects: {len(defects)}")
    sys.exit(bool(bad or defects))
