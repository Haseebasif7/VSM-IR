# CS4051 — IR Assignment (Trump Speeches)

Assignment 2 implementation uses a Vector Space Model (VSM) with `tf*idf` weighting, cosine similarity ranking, and alpha-threshold filtering.

## Setup

```bash
pip install -r req.txt
```

Extract speeches into `data/speech/` (e.g. RAR → `extract_rar.py` or your own step). Expect `speech_0.txt` … `speech_N.txt`.

## Build indexes

Writes `indexes.pkl` with:
- inverted index
- VSM metadata (`tf`, `df`, `idf`, document norms)

```bash
python main.py build
```

Or: `python build_inverted_index.py`

## Query (CLI)

```bash
python main.py query --names "immigration border security"
python main.py query --names --alpha 0.005 --top-k 10 "america first policy"
```

## GUI

```bash
python main.py gui
```

Opens Streamlit in the browser (`streamlit run gui.py` also works).
The GUI supports VSM ranked retrieval.

## Layout

| File | Role |
|------|------|
| `preprocess.py` | Tokenize, stopwords, Porter stem |
| `indexes.py` | Build / save / load indexes (including VSM metadata) |
| `query_engine.py` | VSM ranking (tf-idf + cosine + alpha) |
| `main.py` | `build`, `query`, `gui` |
| `gui.py` | Streamlit UI |
| `stopwords.txt` | Provided stopword list used by preprocessing |

