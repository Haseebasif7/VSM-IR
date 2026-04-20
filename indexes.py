import os
import pickle
import re
import math
from collections import Counter
from preprocess import preprocess

def sort_dir(data_dir):
    files = [f for f in os.listdir(data_dir) if f.endswith(".txt")]
    def natural_key(filename):
        m = re.match(r"^speech_(\d+)\.txt$", filename, flags=re.IGNORECASE)
        return (0, int(m.group(1))) if m else (1, filename.lower())
    return sorted(files, key=natural_key)

def build_indexes(data_dir):
    inverted = {}
    doc_term_tf = {}
    doc_norms = {}
    files = sort_dir(data_dir)
    for doc_id, filename in enumerate(files):
        path = os.path.join(data_dir, filename)
        with open(path, encoding="utf-8", errors="replace") as f:
            tokens = preprocess(f.read())
        tf = Counter(tokens)
        doc_term_tf[doc_id] = dict(tf)
        for t in tf.keys():
            inverted.setdefault(t, set()).add(doc_id)
    inv_list = {k: sorted(v) for k, v in sorted(inverted.items())}
    n_docs = len(files)
    df = {term: len(doc_ids) for term, doc_ids in inv_list.items()}
    idf = {
        term: math.log(n_docs / df_val) if df_val > 0 and n_docs > 0 else 0.0
        for term, df_val in df.items()
    }
    for doc_id, term_counts in doc_term_tf.items():
        sq_sum = 0.0
        for term, tf_val in term_counts.items():
            w = tf_val * idf.get(term, 0.0)
            sq_sum += w * w
        doc_norms[doc_id] = math.sqrt(sq_sum)
    vsm = {
        "doc_term_tf": doc_term_tf,
        "df": df,
        "idf": idf,
        "doc_norms": doc_norms,
        "alpha_default": 0.005,
    }
    return inv_list, vsm, n_docs

def save_indexes(path, inverted, vsm, n_docs):
    with open(path, "wb") as f:
        pickle.dump(
            {
                "inverted": inverted,
                "vsm": vsm,
                "n_docs": n_docs,
            },
            f,
        )

def load_indexes(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    inverted = d["inverted"]
    n_docs = d["n_docs"]
    vsm = d.get("vsm", {})
    if not vsm:
        df = {term: len(doc_ids) for term, doc_ids in inverted.items()}
        idf = {
            term: math.log(n_docs / df_val) if df_val > 0 and n_docs > 0 else 0.0
            for term, df_val in df.items()
        }
        doc_term_tf = d.get("doc_term_tf", {})
        if not doc_term_tf:
            positional = d.get("positional", {})
            for term, postings in positional.items():
                for doc_id, positions in postings.items():
                    doc_term_tf.setdefault(doc_id, {})[term] = len(positions)
        doc_norms = {}
        for doc_id, term_counts in doc_term_tf.items():
            sq_sum = 0.0
            for term, tf_val in term_counts.items():
                w = tf_val * idf.get(term, 0.0)
                sq_sum += w * w
            doc_norms[doc_id] = math.sqrt(sq_sum)
        vsm = {
            "doc_term_tf": doc_term_tf,
            "df": df,
            "idf": idf,
            "doc_norms": doc_norms,
            "alpha_default": 0.005,
        }
    return inverted, vsm, n_docs
