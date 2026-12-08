# Deep Learning Lab 5 - Attention Mechanisms & Transformers (NER)

Jupyter notebook report ([lab5.ipynb](./lab5.ipynb)) implementing Recurrent Neural Networks with Manual Attention (`BiLSTM + Bahdanau Attention`, `BiLSTM + Scaled Dot-Product Multi-Head Attention`) and Transformer Fine-Tuning (`DistilBERT`) with **Python, PyTorch, and Hugging Face Transformers** on the CoNLL-2003 Named Entity Recognition dataset (`lab-5-transformers-attention`).

## Contents

1. **Exploratory Data Analysis & Token Representation**: Document-boundary split (`-DOCSTART-`), IOB-9 (`B-LOC..O`) and flat entity (`{O, PER, LOC, ORG, MISC}`) Micro/Macro-F1 metrics, orthographic casing features, and character-level `Conv1d` embeddings.
2. **BiLSTM & Manual Attention Mechanisms**: Comparison of `BiLSTM (No Attention)`, `BiLSTM + Bahdanau Additive Attention`, and `BiLSTM + Scaled Dot-Product Multi-Head Attention` with `BucketBatchSampler` and gradient clipping.
3. **Transformer Adaptation & Knowledge Distillation**: Comparison of `DistilBERT` Linear Probing (frozen encoder) vs. Full Fine-Tuning (`distilbert-base-cased` with subword alignment via `word_ids()`), plus temperature-scaled Knowledge Distillation ($T = 3.0$) from `DistilBERT` into `BiLSTM + MHA`.
4. **Attention Weight Visualization & Interpretability**: Word-level attention heatmaps comparing additive BiLSTM attention and multi-head Transformer self-attention across entity spans.
5. **Submission**: Document-context fine-tuning with IOB transition consistency (`enforce_iob_consistency`) generating `submission.csv` (`row_id,label` with IOB tags for 46,666 test tokens).
