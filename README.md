# Transformer from Scratch

English-to-French Transformer trained from scratch on WMT14.

## Results

The scratch model has 46.0M parameters. On the reported test evaluation,
greedy decoding reached BLEU 10.23 (95% CI: 9.86–10.59) and chrF 37.27.
The best development BLEU was 14.75.

A pretrained Helsinki-NLP/opus-mt-en-fr reference scored BLEU 39.45 and
chrF 64.54. Treat this as a reference, not a direct comparison unless the
evaluation data and settings are confirmed to match.

The results are a transparent record of an educational implementation,
not a claim of production-quality translation. See results.json for metrics
and sample translations; transformer.ipynb contains the training workflow.
