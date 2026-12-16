"""Keep one Hugging Face collection for each catalog in the GlassBay organisation.

  python3 scripts/hf_collections.py              # print the plan, change nothing
  HF_TOKEN=... python3 scripts/hf_collections.py --apply

Each collection holds the Hub repos (models, datasets, spaces) and the arXiv papers in the `links` of the
catalog's entries. The base model is not added: it is not the subject of the entry. The sync adds missing
items, sets each item note to the entry name, and removes items that no entry links to.
The token needs write access to the organisation. Standard library only.
"""
import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request

from entries import ROOT, SPEC

API = "https://huggingface.co/api"
OWNER = "GlassBay"
HUB = re.compile(r"^https://huggingface\.co/(?:(datasets|spaces)/)?([\w][\w.-]*/[\w.-]+)/?(?:[?#].*)?$")
ARXIV = re.compile(r"^https?://(?:www\.)?arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})(?:v\d+)?")
TYPES = {None: "model", "datasets": "dataset", "spaces": "space"}


def item_of(url):
    """Return (type, id) for a Hub repo or arXiv URL, or None."""
    m = HUB.match(url)
    if m:
        return TYPES[m.group(1)], m.group(2)
    m = ARXIV.match(url)
    return ("paper", m.group(1)) if m else None


def wanted(catalog):
    """Return {(type, id): note} for one catalog, in entry order."""
    items = {}
    for path in sorted((ROOT / "catalogs" / catalog).glob("*.json")):
        entry = json.loads(path.read_text())
        for url in entry.get("links", {}).values():
            key = item_of(url)
            if key:
                items.setdefault(key, [])
                if entry["name"] not in items[key]:
                    items[key].append(entry["name"])
    return {k: "; ".join(v)[:500] for k, v in items.items()}


def meta(catalog):
    """Return the collection title and description. The Hub allows 60 and 150 characters."""
    spec = SPEC["catalogs"][catalog]
    return {"title": f"GlassBay: {spec['title']}", "description": spec["summary"]}


def call(method, path, token, body=None):
    req = urllib.request.Request(API + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "glassbay-collections",
                                          **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read().decode()
    return json.loads(text) if text else None


def existing(token):
    """Return {title: slug} for the organisation's collections."""
    rows = call("GET", f"/collections?owner={OWNER}&limit=100", token) or []
    return {c["title"]: c["slug"] for c in rows}


def sync(catalog, slugs, token, apply):
    info, want = meta(catalog), wanted(catalog)
    slug = slugs.get(info["title"])
    if not slug:
        print(f"{catalog}: create collection '{info['title']}'")
        if not apply:
            print("\n".join(f"  add {kind} {ident}  ({note})" for (kind, ident), note in want.items()))
            return []
        slug = call("POST", "/collections", token, {**info, "namespace": OWNER, "private": False})["slug"]
    elif apply:
        call("PATCH", f"/collections/{slug}", token, info)
    have = {(it["type"], it["id"]): it for it in call("GET", f"/collections/{slug}", token)["items"]}
    changes, errors, skipped = [], [], []
    for (kind, ident), note in want.items():
        old = have.get((kind, ident))
        if old and (old.get("note") or {}).get("text") == note:
            continue
        verb = "note" if old else "add"
        changes.append(f"{verb} {kind} {ident}")
        if not apply:
            continue
        try:
            if old:
                call("PATCH", f"/collections/{slug}/items/{old['_id']}", token, {"note": note})
            else:
                call("POST", f"/collections/{slug}/items", token, {"item": {"type": kind, "id": ident}, "note": note})
        except urllib.error.HTTPError as err:
            if err.code == 404 and verb == "add":
                print(f"WARNING: {kind} {ident} not found on Hugging Face (HTTP 404). Skipped.", file=sys.stderr)
                skipped.append(f"{kind} {ident}")
                continue
            errors.append(f"{verb} {kind} {ident}: HTTP {err.code}")
    for key, old in have.items():
        if key not in want:
            changes.append(f"remove {key[0]} {key[1]}")
            if apply:
                call("DELETE", f"/collections/{slug}/items/{old['_id']}", token)
    print(f"{catalog}: {slug}, {len(want)} items, {len(changes)} changes")
    for line in changes + [f"SKIPPED (HTTP 404) {k}" for k in skipped] + [f"ERROR {e}" for e in errors]:
        print(f"  {line}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="Change the collections. Needs HF_TOKEN.")
    parser.add_argument("--catalog", choices=list(SPEC["catalogs"]), help="Sync one catalog only.")
    args = parser.parse_args()
    token = os.environ.get("HF_TOKEN")
    if args.apply and not token:
        sys.exit("HF_TOKEN is not set.")
    slugs = existing(token)
    errors = []
    for catalog in [args.catalog] if args.catalog else SPEC["catalogs"]:
        errors += sync(catalog, slugs, token, args.apply)
    if args.apply and errors:
        sys.exit(f"{len(errors)} items failed.")


if __name__ == "__main__":
    main()
