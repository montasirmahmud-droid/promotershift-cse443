# PromoterShift
Cross-species generalization of DNA language models and deep-learning architectures for promoter prediction
(CSE443 Bioinformatics course project).

**Question:** do promoter predictors still work on species they have never seen, once sequence-similarity
leakage is removed?

## Design
| Item | Choice |
|---|---|
| Positives | EPDnew promoters (human, mouse, *D. melanogaster*, *A. thaliana*), 300 bp window (-249..+50 around TSS) |
| Negatives | random genomic windows >=500 bp from any EPD TSS, **GC-matched** per positive (20 GC bins) |
| Datasets | 4 species = 4 datasets (cap: 15,000 positives each, 1:1 classes) |
| Homology-aware split | sequences clustered (MMseqs2 at 80% id if installed, else built-in canonical 10-mer clustering); whole clusters go to train/val/test (80/10/10) |
| Random split | stratified random, for comparison (shows leakage inflation) |
| Cross-species test | train on species A, test on B; additionally *filtered* = B sequences with <~80% similarity to A's training set removed (orthologous promoters would otherwise leak) |
| Own models | CNN, CNN-BiLSTM, **gated fusion** (one-hot CNN + frozen LM embedding) |
| Recent SOTA | DNABERT-2 (Zhou et al., ICLR 2024), Nucleotide Transformer v2-50M (Dalla-Torre et al., 2024/25) - frozen (embedding+MLP) and fully fine-tuned |
| Extra baselines | GC-only and 5-mer logistic regression (do not count toward the 5 models) |
| Analyses | within vs cross-species; random vs homology split; frozen vs fine-tuned; fusion ablation (gated / concat / one-hot only / embedding only); error analysis by GC content |
| Metrics | Accuracy, Precision, Recall, F1, MCC, AUROC, AUPRC, mean ± std over seeds |
| Model selection | early stopping / checkpoint choice on the **validation** split only; test set never used for tuning |

Models were *adapted* from the public HuggingFace checkpoints (`zhihan1996/DNABERT-2-117M`,
`InstaDeepAI/nucleotide-transformer-v2-50m-multi-species`); the CNN, CNN-BiLSTM and fusion models are our own implementations.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # install a CUDA build of torch from pytorch.org if you have a GPU
pip uninstall -y triton                                   # only if DNABERT-2 errors about triton / flash-attention
```
Optional: `mmseqs` (MMseqs2) on PATH for "real" clustering (Linux/WSL2/Mac). Without it, the built-in fallback is used automatically.
Disk: ~3.5 GB for the human genome + ~4 GB for the other genomes, models, embeddings.

## Run
```bash
./run_all.sh                    # or run the 4 steps below one by one
python -m src.prepare_data --config configs/default.yaml   # 1. data
python -m src.embeddings   --config configs/default.yaml   # 2. frozen LM embeddings (cached)
python -m src.experiments  --config configs/default.yaml   # 3. all experiments (resumable)
python -m src.analyze      --config configs/default.yaml   # 4. tables + figures -> results/
```
Useful options: `--models cnn fusion`, `--species human mouse` (experiments). Edit `configs/default.yaml` to change seeds,
species, model list, epochs, etc. **To save time**: drop `dnabert2_ft`/`nt_ft` from `models`, or lower `ft.max_train`.

If a download URL fails, download the file yourself into `data/raw/` as `<species>.bed` (EPDnew BED) and
`<species>.fa` (uncompressed genome FASTA) and re-run step 1. Chromosome names are matched automatically (`chr1` vs `1`).

**Smoke test (no internet, no GPU):** `bash tests/smoke_test.sh` runs the whole pipeline on synthetic data with mock embeddings. Results from it are meaningless; it only proves the code runs.

## Layout
```
configs/default.yaml     all hyper-parameters
src/genome_data.py       EPDnew + genome download, positives, GC-matched negatives
src/similarity.py        clustering (MMseqs2 / k-mer) and cross-species similarity filter
src/prepare_data.py      step 1 CLI (clusters, splits, data_stats.csv)
src/lm.py                DNABERT-2 / Nucleotide Transformer: embeddings, fine-tuning wrapper
src/models.py            CNN, CNN-BiLSTM, gated fusion, embedding MLP
src/trainer.py           training loops
src/experiments.py       step 3: all runs, resumable -> results/raw_results.csv, results/preds/
src/analyze.py           step 4: tables (CSV + LaTeX) and figures
```
Outputs: `results/tables/*.csv|.tex`, `results/figures/*.png`, `results/environment.txt`, `results/config_used.yaml`
(hardware/software and hyper-parameters for the report), `data/processed/data_stats.csv` (dataset table).

## Reproducibility
Fixed split seed (42), model seeds in the config (default 0,1,2; fine-tuned LMs use seed 0 only), AdamW, lr 1e-3,
batch 128, <=30 epochs with patience 5, BCE-with-logits for scratch models; LM fine-tuning lr 2e-5, batch 32, 3 epochs.
GPU kernels can still cause tiny run-to-run differences.

## References to cite in the report (verify the exact details before citing)
- EPDnew: Meylan et al., "The EPD in 2020: enhanced data visualization and extension to ncRNA promoters", Nucleic Acids Research 2020 (and Dreos et al. for EPDnew).
- DNABERT-2: Zhou et al., "DNABERT-2: Efficient Foundation Model and Benchmark for Multi-Species Genome", ICLR 2024.
- Nucleotide Transformer: Dalla-Torre et al., "Nucleotide Transformer: building and evaluating robust foundation models for human genomics", Nature Methods 2025.
- MMseqs2: Steinegger & Soding, Nature Biotechnology 2017. CD-HIT: Fu et al., Bioinformatics 2012.
- PyTorch, HuggingFace Transformers, scikit-learn, pyfaidx.
Also cite the genome assemblies (hg38, mm10, dm6, TAIR10) and the earlier CNN promoter predictors you discuss in related work.

## Honest limitations (put these in the report)
Negatives are random genomic windows, not hard negatives; cross-species filtering is k-mer based (approximates ~80% identity);
single-linkage clustering can create large clusters; fine-tuning uses fewer seeds; results depend on the EPDnew version downloaded.
