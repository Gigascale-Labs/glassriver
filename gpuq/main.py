"""The queue: python -m gpuq.main --run-dir DIR. The jobs run in the order of jobs()."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "leads"))


def jobs(folder):
    from gpuq.gate import GateJob, open_leads
    from gpuq.pages import Pages
    pages = Pages(folder / "pages")
    gate = dict(pages=pages, folder=folder, raw_folder=folder / "raw")
    measured = "GR 61 bench think1000: 85 leads in 227 s at 8 in flight on a shared server (2.7 s per lead)"
    return [
        GateJob("gb23-paper-release", lambda: open_leads(True), note="glassbay #23: open leads with a paper and a release", sec_per_item=2.7,
                rate_source=measured, **gate),
        GateJob("gb23-rest", lambda: open_leads(False), note="glassbay #23: all other open leads", sec_per_item=2.7, rate_source=measured, **gate),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True, help="results, checkpoints and status.json; outside /tmp")
    ap.add_argument("--list", action="store_true", help="write the item lists and status.json, then stop")
    args = ap.parse_args()
    if not os.environ.get("GLASSBAY_DIR"):
        sys.exit("Set GLASSBAY_DIR to a glassbay checkout.")
    os.environ.pop("OPENROUTER_API_KEY", None)
    from gpuq.runner import Queue
    folder = args.run_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    queue = Queue(folder, jobs(folder))
    if args.list:
        queue.refresh()
        queue.state = "listed"
        queue.write_status()
        return
    queue.main()


if __name__ == "__main__":
    main()
