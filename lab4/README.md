# Deep Learning Lab 4 - Recurrent Neural Networks for Sequence Prediction

Jupyter notebook report ([lab4.ipynb](./lab4.ipynb)) implementing Recurrent Neural Networks (`SequenceRNN` with `SimpleRNN`, `LSTM`, `GRU`, and `BiGRUAttention`) with **Python and PyTorch** on the Podcast Listening Time sequence dataset (`lab-4-recurrent-neural-networks-for-sequence-pred`).

## Contents

1. **Data Preprocessing & Sequence Construction**: Outlier filtering (`Episode_Length_minutes` and `Number_of_Ads`), hierarchical exact-match imputation for missing durations, 5-fold out-of-fold (OOF) group residuals, and $T = 16$ step contextual token sequences.
2. **Baseline Vanilla RNN (`SimpleRNN`)**: Single-hidden-layer `nn.RNN` trained with BPTT and gradient norm clipping (`clip_grad_norm_`).
3. **Architecture Comparison (`SimpleRNN` vs. `LSTM` vs. `GRU` vs. `BiGRU-Attention`)**: Progression from `SimpleRNN` (`13.0798` val RMSE) to `LSTM` (`12.9255`), `GRU` (`12.8164`), and `BiGRU-Attention` (`12.3803`) with Bahdanau Cross-Step Attention and residual skip connections.
4. **Hidden State Analysis & Visualization**: Step-by-step linear probing ($h_t \mapsto y$) across $t = 1 \dots 16$, `GRU` hidden unit activation heatmaps, 2D PCA projections of $h_T$, and learned cross-step attention weights $\alpha_t$.
5. **Submission**: Generates `submission.csv` (`id,Listening_Time_minutes` for 250,000 test episodes).
