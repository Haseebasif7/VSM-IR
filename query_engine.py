import math
from collections import Counter
from preprocess import preprocess
from indexes import sort_dir

def run_vsm_query(query, inverted, vsm, n_docs, alpha=0.005, top_k=None):
    terms = preprocess(query)
    if not terms:
        return []
    q_tf = Counter(terms)
    idf = vsm.get("idf", {})
    doc_norms = vsm.get("doc_norms", {})
    q_weights = {}
    q_sq_sum = 0.0
    for term, tf_val in q_tf.items():
        w = tf_val * idf.get(term, 0.0)
        if w != 0.0:
            q_weights[term] = w
            q_sq_sum += w * w
    q_norm = math.sqrt(q_sq_sum)
    if q_norm == 0.0:
        return []
    scores = {}
    for term, q_weight in q_weights.items():
        for doc_id in inverted.get(term, []):
            positions = vsm.get("doc_term_tf", {}).get(doc_id, {})
            tf_doc = positions.get(term, 0)
            if tf_doc == 0:
                continue
            d_weight = tf_doc * idf.get(term, 0.0)
            scores[doc_id] = scores.get(doc_id, 0.0) + (q_weight * d_weight)
    ranked = []
    for doc_id, dot in scores.items():
        d_norm = doc_norms.get(doc_id, 0.0)
        if d_norm == 0.0:
            continue
        sim = dot / (d_norm * q_norm)
        if sim >= alpha:
            ranked.append((doc_id, sim))
    ranked.sort(key=lambda x: (-x[1], x[0]))
    if top_k is not None:
        ranked = ranked[: max(0, int(top_k))]
    return ranked

def run_query(query, inverted, n_docs, vsm, alpha=0.005, top_k=None):
    q = query.strip()
    if vsm is None:
        raise ValueError("VSM metadata missing. Rebuild index with `python main.py build`.")
    return run_vsm_query(q, inverted, vsm, n_docs, alpha=alpha, top_k=top_k)

def doc_ids_to_filenames(doc_ids, data_dir, n_docs):
    files = sort_dir(data_dir)
    return [files[i] for i in doc_ids if 0 <= i < n_docs]
