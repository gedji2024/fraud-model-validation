"""Checks the generated Power BI project without Power BI. Standard library, plus jsonschema for the schema check.

    pip install jsonschema && python powerbi/validate.py

It checks the PBIR files against Microsoft's published JSON schemas (downloaded), that every field used by the report or by
a DAX measure exists in the model, that visuals neither overlap nor leave the page, and that the embedded data equal the CSV
files. It does not run DAX and does not draw anything: only Power BI Desktop can do that.
"""
import csv
import json
import re
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE / "FraudModelValidation.SemanticModel"
REPORT = HERE / "FraudModelValidation.Report"


def read(path):
    return path.read_text(encoding="utf-8-sig")


def unquote(name):
    name = name.strip()
    return name[1:-1].replace("''", "'") if name.startswith("'") else name


def model():
    """{table: {columns, measures {name: DAX}, partition source}} read from the TMDL files."""
    out = {}
    for path in sorted((MODEL / "definition" / "tables").glob("*.tmdl")):
        body = read(path)
        name = unquote(re.search(r"^table (.+)$", body, re.M)[1])
        measures = {unquote(a): b for a, b in re.findall(r"^\tmeasure ('(?:[^']|'')+'|\S+) = (.+)$", body, re.M)}
        out[name] = {"columns": {unquote(c) for c in re.findall(r"^\tcolumn (.+)$", body, re.M)}, "measures": measures,
                     "source": body[body.index("\tpartition "):]}
    return out


def walk(node, kind):
    if isinstance(node, dict):
        if kind in node and "Property" in node[kind]:
            yield node[kind]
        node = node.values()
    if isinstance(node, (list, type({}.values()))):
        for child in node:
            yield from walk(child, kind)


def check_references(M):
    """Every field used in a visual or a measure exists; returns the number of references checked."""
    n, measures = 0, {m: t for t, d in M.items() for m in d["measures"]}
    assert len(measures) == sum(len(d["measures"]) for d in M.values()), "duplicate measure name"
    for table, d in M.items():
        assert not {c.lower() for c in d["columns"]} & {m.lower() for m in measures if measures[m] == table}, table
        for name, dax in d["measures"].items():
            bare = re.sub(r'"[^"]*"', '""', dax)
            assert bare.count("(") == bare.count(")"), name
            for t, c in re.findall(r"('[^']+'|\b\w+)\[([^\]]+)\]", bare):
                assert c in M[unquote(t)]["columns"], (name, t, c)
                n += 1
            for ref in re.findall(r"(?<![\w'])\[([^\]]+)\]", bare):
                assert ref in measures, (name, ref)
                n += 1
    for path in REPORT.glob("definition/pages/*/visuals/*/visual.json"):
        content = json.loads(read(path))
        alias = {f["Name"]: f["Entity"] for x in content.get("filterConfig", {}).get("filters", []) for f in x["filter"]["From"]}
        used = set()
        for kind, where in (("Column", "columns"), ("Measure", "measures")):
            for f in walk(content, kind):
                source = f["Expression"]["SourceRef"]
                table = source.get("Entity") or alias[source["Source"]]
                assert f["Property"] in M[table][where], (path, table, f["Property"])
                used.add(f"{table}.{f['Property']}")
                n += 1
        state = content["visual"].get("query", {}).get("queryState", {})
        shown = [p for role in state.values() for p in role["projections"]]
        names = [p["nativeQueryRef"] for p in shown]
        assert len(names) == len(set(names)), f"duplicate field label in {path}"
        for ref in re.findall(r'"metadata": "([^"]+)"', json.dumps(content)):
            assert ref in {p["queryRef"] for p in shown}, (path, ref)
    text = read(MODEL / "definition" / "relationships.tmdl")
    ends = re.findall(r"(?:from|to)Column: ('[^']+'|\w+)\.('[^']+'|\w+)", text)
    for t, c in ends:
        assert unquote(c) in M[unquote(t)]["columns"]
    return n + len(ends)


def check_layout():
    count = 0
    for page in REPORT.glob("definition/pages/*/page.json"):
        size, boxes = json.loads(read(page)), []
        for path in page.parent.glob("visuals/*/visual.json"):
            p = json.loads(read(path))["position"]
            box = (p["x"], p["y"], p["x"] + p["width"], p["y"] + p["height"])
            assert box[0] >= 0 and box[1] >= 0 and box[2] <= size["width"] and box[3] <= size["height"], path
            for other in boxes:
                assert box[2] <= other[0] or other[2] <= box[0] or box[3] <= other[1] or other[3] <= box[1], path
            boxes.append(box)
            count += 1
    return count


def embedded_rows(source):
    """Rows of the #table(...) literal."""
    rows = []
    for row in re.findall(r"^\s*\{(.+)\},?$", source, re.M):
        cells = re.findall(r'"((?:[^"]|"")*)"|([^,\s][^,]*)', row)
        rows.append([b.strip() if b else a.replace('""', '"') for a, b in cells])
    return rows


def check_data(M):
    count = 0
    for table, d in M.items():
        name = re.search(r"powerbi/data/(\w+)\.csv", d["source"])[1]
        with (HERE / "data" / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            head, *rows = csv.reader(f)
        lower = lambda rs: [[v.lower() if v in ("True", "False") else v for v in r] for r in rs]
        assert re.findall(r"(\w+) = ", re.search(r"type table \[(.+?)\]", d["source"])[1]) == head, table
        assert embedded_rows(d["source"]) == lower(rows), table
        count += len(rows)
    return count


def check_relationship_keys():
    """One side unique, many side fully matched."""
    def column(file, name):
        with (HERE / "data" / f"{file}.csv").open(encoding="utf-8", newline="") as f:
            return [r[name] for r in csv.DictReader(f)]
    for many, one, key in (("model_metrics", "models", "model_key"), ("cost_sensitivity", "models", "model_key"),
                           ("cost_sensitivity", "cost_ratios", "cost_ratio"), ("monthly_monitoring", "months", "month"),
                           ("input_drift", "months", "month"), ("input_drift", "inputs", "input"),
                           ("input_importance", "inputs", "input")):
        keys = column(one, key)
        assert len(keys) == len(set(keys)) and set(column(many, key)) <= set(keys), (many, one)


def check_schemas():
    import jsonschema
    from referencing import Registry, Resource
    cache = {}

    def get(url):
        if url not in cache:
            with urllib.request.urlopen(url, timeout=60) as r:
                cache[url] = Resource.from_contents(json.loads(r.read().decode("utf-8-sig")))
        return cache[url]
    registry, count = Registry(retrieve=get), 0
    files = [p for p in HERE.rglob("*") if p.suffix in (".json", ".pbir", ".pbism", ".pbip") or p.name == ".platform"]
    for path in sorted(files):
        if "StaticResources" in path.parts or path.parent.name == "theme" or ".pbi" in path.parts:
            continue
        content = json.loads(read(path))
        validator = jsonschema.validators.validator_for(get(content["$schema"]).contents)
        errors = list(validator(get(content["$schema"]).contents, registry=registry).iter_errors(content))
        assert not errors, (path, [e.message[:300] for e in errors[:3]])
        count += 1
    return count, len(cache)


def offline():
    M = model()
    check_relationship_keys()
    return {"tables": len(M), "measures": sum(len(d["measures"]) for d in M.values()), "references": check_references(M),
            "visuals inside the page without overlap": check_layout(), "embedded rows equal to the CSV files": check_data(M)}


if __name__ == "__main__":
    for k, v in offline().items():
        print(f"OK  {k}: {v}")
    print("OK  files valid against %d downloaded Microsoft schemas: %d" % check_schemas()[::-1])
