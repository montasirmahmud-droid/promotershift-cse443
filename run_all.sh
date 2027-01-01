#!/usr/bin/env bash
# Full pipeline. Resumable: re-run the same command after an interruption.
set -e
CFG=${1:-configs/default.yaml}
python -m src.prepare_data --config $CFG      # download EPDnew + genomes, build data, cluster, split
python -m src.embeddings   --config $CFG      # cache frozen DNABERT-2 / NT embeddings
python -m src.experiments  --config $CFG      # train + evaluate everything
python -m src.analyze      --config $CFG      # tables + figures
