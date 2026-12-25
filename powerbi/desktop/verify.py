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
from pathlib import Path

import expected as E

PORT, DEBUG, BIN, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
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


def targets():
    with urllib.request.urlopen(f"http://127.0.0.1:{DEBUG}/json", timeout=20) as f:
        return json.load(f)


def explore():
    """Everything needed to understand what Desktop shows."""
    for i, t in enumerate(targets()):
        print("TARGET", t["type"], t["url"][:120], "|", t["title"])
        if t["type"] != "page":
            continue
        try:
            p = Page(t)
            text = p.js("document.body ? document.body.innerText : ''")
            (OUT / f"target_{i}.txt").write_text(t["url"] + "\n" + text, encoding="utf-8")
            (OUT / f"target_{i}.html").write_text(p.js("document.documentElement.outerHTML"), encoding="utf-8")
            (OUT / f"target_{i}.png").write_bytes(base64.b64decode(p.call("Page.captureScreenshot", format="png")["data"]))
        except Exception as e:
            print("  not readable:", e)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    explore()
    c = connect()
    refresh(c)
    bad = run_checks(c)
    time.sleep(15)
    for f in OUT.glob("target_*"):
        f.rename(f.with_name("before_" + f.name))
    explore()
    print("failed checks:", bad)
    sys.exit(bool(bad))
