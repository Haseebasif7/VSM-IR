import os

import streamlit as st

st.set_page_config(page_title="IR MODEL 23K-0539", layout="centered")

from indexes import load_indexes
from query_engine import doc_ids_to_filenames, run_query

_BASE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_INDEX = os.path.join(_BASE, "indexes.pkl")
_DEFAULT_DATA = os.path.join(_BASE, "data", "speech")

@st.cache_resource
def ir_indexes():
    if not os.path.isfile(_DEFAULT_INDEX):
        return None, None, 0
    return load_indexes(_DEFAULT_INDEX)

def show_vsm_results(results, n_docs):
    ids = [doc_id for doc_id, _score in results]
    names = doc_ids_to_filenames(ids, _DEFAULT_DATA, n_docs)
    st.success(str(len(results)) + " ranked document(s)")
    lines = "\n".join(
        f"{doc_id}  {name}  score={score:.6f}"
        for (doc_id, score), name in zip(results, names)
    )
    st.code(lines or "(none)", language=None)

st.title("Trump Speeches")
st.caption("Vector Space Model (tf-idf + cosine similarity)")
inv, vsm, n_docs = ir_indexes()
if not inv:
    st.warning("Build the index first: `python main.py build`")
else:
    with st.form("search"):
        q = st.text_input(
            "Query",
            placeholder="immigration policy economy",
        )
        alpha = st.number_input(
            "Alpha threshold (VSM)",
            min_value=0.0,
            value=0.005,
            step=0.001,
            format="%.3f",
        )
        top_k = st.number_input(
            "Top-K (0 means no limit)",
            min_value=0,
            value=20,
            step=1,
        )
        submitted = st.form_submit_button("Search")
    if submitted and q.strip():
        q = q.strip()
        try:
            k = None if int(top_k) == 0 else int(top_k)
            results = run_query(
                q,
                inv,
                n_docs,
                vsm,
                alpha=float(alpha),
                top_k=k,
            )
            show_vsm_results(results, n_docs)
        except Exception as e:
            st.error(str(e))
