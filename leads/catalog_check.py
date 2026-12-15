"""Deterministic critic and read-only evidence check for drafted catalog entries. Never execute fetched material.

Usage: python3 scripts/catalog_check.py evidence   (discover job: critic plus evidence, before upload)
       python3 scripts/catalog_check.py critique   (propose job: critic again against fresh main and open PRs)
       python3 scripts/catalog_check.py results    (by hand: read the source page of every record in catalogs/_results)
Both hold the whole batch on any issue. See docs/discovery-*.md.
"""
import json
import os
import re
import sys
from pathlib import Path

from common import canonical, get, visible, words
from entries import entries, results, validate_entry


def primary(entry):
    """The page the citation excerpt must appear on."""
    for label in ("Paper", "Dataset", "Source", "Weights", "Code", "Project"):
        if label in entry["links"]:
            return canonical(entry["links"][label])
    raise ValueError("no primary link")


def critique(rows, known, consulted):
    """rows and known are lists of (catalog, entry). Returns a list of issues. An empty list passes."""
    ids = {(c, e["id"]) for c, e in known}
    names = {(c, e["name"].casefold()) for c, e in known}
    urls = {canonical(u) for _, e in known for u in e["links"].values()}
    issues = []
    seen = set()
    for catalog, entry in rows:
        key = f"{catalog}/{entry['id']}"
        try:
            validate_entry(entry, catalog)
        except ValueError as error:
            issues.append(f"{key} invalid: {error}")
            continue
        if catalog in seen:
            issues.append(f"{key} second draft in one catalog")
        seen.add(catalog)
        mine = {canonical(u) for u in entry["links"].values()}
        if (catalog, entry["id"]) in ids or (catalog, entry["name"].casefold()) in names or mine & urls:
            issues.append(f"{key} possible duplicate")
        if primary(entry) not in consulted:
            issues.append(f"{key} missing primary consultation")
        if len(entry["evidence"].split()) < 6 or len(entry["limitation"].split()) < 5:
            issues.append(f"{key} insufficient evidence or limitation")
        if entry["type"] == "Swarm" and not re.search(r"agent|participant|player|monitor|swarm", entry["setup"], re.I):
            issues.append(f"{key} clarify swarm roles")
        if catalog == "interp" and "Paper" not in entry["links"] and "Project" not in entry["links"]:
            issues.append(f"{key} small-release needs a paper or write-up")
        ids.add((catalog, entry["id"]))
        names.add((catalog, entry["name"].casefold()))
        urls |= mine
    return issues


def inspect(entry, citation, read=get):
    """Compare the excerpt, the evidence words and every percentage with the visible primary page. Check each link."""
    if not isinstance(citation, dict) or not str(citation.get("locator", "")).strip():
        return ["missing claim locator"]
    excerpt = citation.get("excerpt", "")
    if not isinstance(excerpt, str) or not 25 <= len(excerpt) <= 300:
        return ["expected short verbatim evidence"]
    issues = []
    try:
        body = visible(read(primary(entry)))
        if visible(excerpt) not in body:
            issues.append("excerpt absent from primary page")
        if len(words(body) & words(entry["behavior"] + " " + entry["evidence"])) < 2:
            issues.append("weak primary evidence overlap")
        if set(re.findall(r"\b\d+(?:\.\d+)?%", entry["evidence"])) - set(re.findall(r"\b\d+(?:\.\d+)?%", body)):
            issues.append("percentage missing from primary page")
    except (OSError, ValueError):
        issues.append("primary page unavailable for independent check")
    for label, url in entry["links"].items():
        if canonical(url) == primary(entry):
            continue
        try:
            if not read(url).strip():
                issues.append(label + " empty")
        except (OSError, ValueError):
            issues.append(label + " requires manual link check")
    return issues


def number_forms(value):
    """Ways a source can print a number: as given, without a trailing zero, and as a percentage for a fraction."""
    forms = {str(value), f"{value:g}"}
    if isinstance(value, float) and 0 < value < 1:
        forms |= {f"{value * 100:g}%", f"{value * 100:.1f}%"}
    return forms


def inspect_result(record, read=get):
    """Check that the value and n of one result record appear on its source page."""
    url = record["source"]["url"]
    try:
        body = visible(read(url))
    except (OSError, ValueError):
        return [f"{url} requires manual check at {record['locator']}"]
    issues = []
    if not any(form in body for form in number_forms(record["value"])):
        issues.append(f"value {record['value']} absent from {url}; check {record['locator']}")
    if not re.search(rf"\b{record['n']}\b", body):
        issues.append(f"n {record['n']} absent from {url}; check {record['locator']}")
    return issues


def proposals(folder):
    rows = []
    for path in sorted(folder.glob("*/*.json")):
        entry = json.loads(path.read_text())
        if path.stem != entry.get("id") or path.parent.name != entry.get("catalog"):
            raise ValueError("ID or catalog mismatch: " + str(path))
        rows.append((path.parent.name, entry))
    return rows


def known_entries(pending):
    return [(c, e) for c, group in entries().items() for e in group] + [(e["catalog"], e) for e in pending]


def score_proposals(folder):
    """Check every draft on its own, so one bad draft does not hide the others."""
    rows = proposals(folder / "proposals")
    citations = json.loads((folder / "citations.json").read_text()) if (folder / "citations.json").exists() else {}
    consulted = {canonical(u) for u in json.loads((folder / "consulted.txt").read_text())} if (folder / "consulted.txt").exists() else set()
    known = known_entries([])
    out = []
    for catalog, entry in rows:
        critic = critique([(catalog, entry)], known, consulted)
        evidence = inspect(entry, citations.get(entry["id"]))
        out.append({"draft": f"{catalog}/{entry['id']}", "name": entry["name"], "kind": entry["kind"], "links": entry["links"],
                    "critic": critic, "evidence": evidence, "passes": not critic and not evidence})
    return out


if __name__ == "__main__" and sys.argv[1:] == ["results"]:
    found = [f"{eval_id} {r['model']['name']}: {issue}" for eval_id, records in results().items() for r in records for issue in inspect_result(r)]
    print("\n".join(found) or "Every value and n appear on the source page.")
    sys.exit(1 if found else 0)

if __name__ == "__main__":
    temp = Path(os.environ["RUNNER_TEMP"])
    rows = proposals(temp / "proposals")
    pending = json.loads((temp / "pending-entries.json").read_text())
    consulted = {canonical(u) for u in json.loads((temp / "consulted.txt").read_text())}
    issues = critique(rows, known_entries(pending), consulted)
    if sys.argv[1] == "evidence":
        citations = json.loads((temp / "citations.json").read_text())
        for catalog, entry in rows:
            issues += [f"{catalog}/{entry['id']} {issue}" for issue in inspect(entry, citations.get(entry["id"]))]
        (temp / "critique.json").write_text(json.dumps(issues))
    elif sys.argv[1] != "critique":
        raise ValueError("Unknown check")
    print("Automated critique", len(rows), "proposals", issues)
    if issues or not rows:
        raise ValueError("Hold batch for manual inspection: " + str(issues))
