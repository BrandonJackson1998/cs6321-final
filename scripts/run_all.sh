#!/usr/bin/env bash
# Rebuild splits and rerun every experiment end to end (about 2.5 h on Apple MPS, mostly DistilBERT).
# Assumes data/raw/ is populated (src/download_data.py) and GloVe is in data/raw/glove/.
# Usage: scripts/run_all.sh [--from <step-substring>]   e.g. --from distilbert to resume
#        nohup scripts/run_all.sh > outputs/run_all.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
FROM="${2:-}"; [[ "${1:-}" == "--from" ]] || FROM=""
step() {
  if [[ -n "$FROM" ]]; then [[ "$*" == *"$FROM"* ]] && FROM="" || return 0; fi
  echo; echo "=== $(date +%H:%M:%S) $* ==="; "$@"
}

[[ -f data/processed/pool.parquet ]] || step $PY src/prepare_data.py
step $PY src/make_splits.py
step $PY -m pytest -q tests
step $PY src/text_variants.py

# Classical models + analyses (CPU)
step $PY src/baseline_tfidf_lr.py
step $PY src/ngram_lm.py
step $PY src/ngram_analysis.py
step $PY src/preprocessing_ablation.py
step $PY src/style_vs_topic.py
step $PY src/lda_topics.py
step $PY src/lda_by_decade.py

# Neural models built from scratch (GPU/MPS)
step $PY src/bilstm.py
step $PY src/bilstm.py --embeddings random
for c in no_dateline ner_masked style_only topic_only; do step $PY src/bilstm.py --column "$c"; done
step $PY src/transformer.py
step $PY src/attention_viz.py --ids 73001 73602 74210 75406

# Pretrained reference
step $PY src/distilbert.py
for c in no_dateline ner_masked style_only topic_only; do step $PY src/distilbert.py --column "$c"; done
step $PY src/retrieval_knn.py

step $PY src/learning_curve.py --bilstm
step $PY src/year_error_analysis.py
step $PY src/compare_models.py
step $PY src/slide_charts.py
step $PY docs/slides/build_slides.py
echo; echo "=== $(date +%H:%M:%S) done ==="
