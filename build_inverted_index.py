import os
from indexes import build_indexes, save_indexes

_BASE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(_BASE, "data", "speech")
_INDEX = os.path.join(_BASE, "indexes.pkl")

if __name__ == "__main__":
    inv, vsm, n = build_indexes(_DATA)
    save_indexes(_INDEX, inv, vsm, n)
    print(len(inv), "terms,", n, "documents")
