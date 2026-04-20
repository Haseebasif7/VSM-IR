import argparse
import os
import subprocess
import sys

from indexes import build_indexes, load_indexes, save_indexes
from query_engine import doc_ids_to_filenames, run_query

_DEFAULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "speech")
_INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "indexes.pkl")

def cmd_build(args):
    inv, vsm, n = build_indexes(args.data_dir)
    save_indexes(args.out, inv, vsm, n)
    print(n, "documents indexed")

def cmd_query(args):
    inv, vsm, n = load_indexes(args.index)
    results = run_query(args.q, inv, n, vsm, alpha=args.alpha, top_k=args.top_k)
    doc_ids = [doc_id for doc_id, _score in results]
    if args.names:
        names = doc_ids_to_filenames(doc_ids, args.data_dir, n)
        for (doc_id, score), name in zip(results, names):
            print(f"{doc_id} {name} score={score:.6f}")
    else:
        for doc_id, score in results:
            print(f"{doc_id} score={score:.6f}")

def cmd_gui(_args):
    root = os.path.dirname(os.path.abspath(__file__))
    gui_py = os.path.join(root, "gui.py")
    os.chdir(root)
    sys.exit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                gui_py,
                "--browser.gatherUsageStats",
                "false",
            ]
        )
    )

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("build")
    pb.add_argument("--data-dir", default=_DEFAULT_DIR)
    pb.add_argument("--out", default=_INDEX_PATH)
    pb.set_defaults(func=cmd_build)
    pq = sub.add_parser("query")
    pq.add_argument("--index", default=_INDEX_PATH)
    pq.add_argument("--data-dir", default=_DEFAULT_DIR)
    pq.add_argument("--names", action="store_true")
    pq.add_argument(
        "--alpha",
        type=float,
        default=0.005,
        help="Cosine similarity threshold.",
    )
    pq.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Limit VSM results to top-k ranked documents.",
    )
    pq.add_argument("q")
    pq.set_defaults(func=cmd_query)
    pg = sub.add_parser("gui")
    pg.set_defaults(func=cmd_gui)
    args = p.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
