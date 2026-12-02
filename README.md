# Modern Recommender Systems

A hands-on research and engineering repository exploring modern recommender systems, from classical retrieval and sequential recommendation to generative recommendation and efficient inference.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Research](https://img.shields.io/badge/Focus-Recommender%20Systems-blue)

## Motivation

Modern recommendation systems are evolving beyond traditional multi-stage retrieval and ranking pipelines toward unified architectures, generative retrieval, semantic representations and efficient inference.

This repository is a personal research lab for understanding these developments through mathematical intuition, hands-on implementations, GPU-based experimentation and reproducible evaluation.

## Research areas

| Area | Topics | Existing files |
|---|---|---|
| Retrieval | Two-tower models, embedding-based retrieval | [Python implementation](two_tower_movielens.py), [Notebook](two_tower_movielens_explained.ipynb) |
| Sequential recommendation | SASRec, self-attention, next-item prediction | [SASRec](sasrec_movielens.ipynb), [Attention visualization](attention_visual.ipynb) |
| Ranking | Learning to rank, cross-encoders, neural ranking | [Learning to rank](learning2rank.ipynb), [Cross-encoder](cross_encoder.ipynb), [PyTorch LTR](mslr_pytorch_ltr.ipynb) |
| Reranking | Tree-based ranking models | [LightGBM and XGBoost](mslr_lightgbm_xgboost_rerankers.ipynb) |
| Generative recommendation | Semantic IDs, discrete item representations | [Semantic IDs](semantic_ids_movielens.ipynb) |
| Efficient inference | KV caching, inference optimization | [Efficient inference](efficient_inference_movielens.ipynb), [KV cache](kv_cache.ipynb) |
| Research notes | Emerging architectures and research directions | [Modern inference](modern_inference.md), [RecSys themes](recsys26_themes.md) |

## Research roadmap

- [ ] **Foundations:** Matrix factorization, BPR and collaborative filtering
- [ ] **Retrieval:** Two-tower models, contrastive learning, hard negative sampling and ANN search
- [ ] **Sequential recommendation:** SASRec, GRU4Rec and BERT4Rec
- [ ] **Ranking and reranking:** Pointwise, pairwise and listwise learning objectives; cross-encoders
- [ ] **Generative recommendation:** Residual quantization, RQ-VAE, semantic IDs and TIGER-style retrieval
- [ ] **Unified architectures:** Joint retrieval and ranking, large-scale sequential models
- [ ] **Efficient inference:** KV caching, constrained decoding, batching and GPU profiling
- [ ] **Causal recommendation:** Exposure bias, counterfactual evaluation and off-policy evaluation
- [ ] **Reproducibility:** Standardized configurations, evaluation scripts and experiment tracking

The roadmap represents planned development and deeper experimentation, not a claim that all listed models are implemented or validated.

## Datasets

- [MovieLens](https://grouplens.org/datasets/movielens/) — recommendation and sequential interaction experiments.
- [Microsoft Learning to Rank (MSLR-WEB)](https://www.microsoft.com/en-us/research/project/mslr/) — ranking and reranking experiments.

## Evaluation and benchmarking

Experiments will aim to report metrics appropriate to each task:

| Dimension | Metrics |
|---|---|
| Retrieval | Recall@K, Hit Rate@K |
| Ranking | NDCG@K, MRR@K |
| Recommendation quality | Catalog coverage, diversity, novelty |
| Training efficiency | Training time, throughput, peak GPU memory |
| Inference efficiency | Latency (p50/p99), throughput, memory usage |

Experimental results, hardware configurations and evaluation protocols will be documented as benchmarks are completed. Comparisons should use consistent data splits, candidate sets and evaluation settings.

## Getting started

```bash
git clone https://github.com/Sanjaykrishnamurthy/modern-recsys.git
cd modern-recsys
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Open the relevant notebook in VS Code or Jupyter. For GPU experiments, ensure your PyTorch installation is compatible with your NVIDIA driver and CUDA environment.

```python
import torch

print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
```

Individual notebooks may require additional dataset preparation or dependencies.

## Selected research references

- Kang & McAuley (2018). [Self-Attentive Sequential Recommendation (SASRec)](https://arxiv.org/abs/1808.09781).
- Sun et al. (2019). [BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer](https://arxiv.org/abs/1904.06690).
- Rajput et al. (2023). [Recommender Systems with Generative Retrieval (TIGER)](https://arxiv.org/abs/2305.05065).
- Kwon et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180).

## Project principles

- Understand the mathematics before optimizing the implementation.
- Build simple, reproducible baselines before introducing complex architectures.
- Evaluate recommendation quality alongside computational efficiency.
- Document assumptions, experimental failures and trade-offs.
- Use public datasets and independent research implementations.

## About

Maintained by [Sanjay Krishnamurthy](https://github.com/Sanjaykrishnamurthy), a Senior Data Scientist with a PhD research background in recommender systems.

This is an independent personal research project and is not affiliated with or endorsed by any employer.

**Status:** Active learning and research. Implementations and experimental protocols are evolving.
