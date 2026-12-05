# Transformer for German → English translation

A PyTorch implementation of the encoder–decoder Transformer of [Vaswani et al.](https://arxiv.org/abs/1706.03762)
with a fairseq-style IWSLT'14 German → English recipe. Attention, masking, the decoder key/value cache and beam search
are written directly rather than taken from `torch.nn.Transformer` or fairseq.

The IWSLT recipe uses width 512, feed-forward width 1,024, four attention heads, six layers per stack, 4,096 tokens per
batch and a beam of five: the paper's architecture adapted to IWSLT, not its WMT14 benchmark.

*Written in 2026 from the paper; the repository records no training run or benchmark numbers.*

## Quick start

```bash
pip install -r requirements.txt

# Synthetic corpus: preparation → training → decoding (CPU, a few minutes)
python scripts/make_toy_corpus.py --out data/toy/orig/de-en.tgz
python scripts/prepare_iwslt14.py --orig data/toy/orig --out data/toy/iwslt14.tokenized.de-en
python preprocess.py --textdir data/toy/iwslt14.tokenized.de-en --destdir data-bin/toy
python train.py --config configs/smoke.yaml --device cpu
python generate.py --expdir logs/smoke --device cpu

# IWSLT'14 German → English (the corpus archive is downloaded separately)
python scripts/prepare_iwslt14.py
python preprocess.py --textdir data/iwslt14.tokenized.de-en --destdir data-bin/iwslt14.tokenized.de-en
python train.py --config configs/iwslt14_deen.yaml
python generate.py --expdir logs/iwslt14_deen --sacrebleu
```

An interrupted run resumes from the last completed epoch; use a new `expname` when the recipe changes. Checkpoints and
binary corpora are read as trusted local files, so never load ones you did not produce.

## Results

This repository records no IWSLT'14 run. `generate.py` writes predictions and a BLEU JSON report (tokenized BLEU with
BPE removed; `--sacrebleu` adds the detokenized score). Compare scores only for the same split, tokenization and
decoding settings. `pytest` runs 24 tests (about 20 seconds on CPU): masks, causal attention, cached decoding, beam search, loss, BLEU,
checkpoints and the toy pipeline.

## Layout

| Path | Contents |
|---|---|
| `transformer/` | Model (attention, masks, tied embeddings, KV cache), loss, beam search, data, config |
| `train.py`, `preprocess.py`, `generate.py` | Entry points |
| `scripts/`, `configs/`, `tests/` | Corpus preparation, settings, tests |

Recipe and data preparation follow the [fairseq translation example](https://github.com/facebookresearch/fairseq/tree/main/examples/translation);
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
