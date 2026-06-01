# Open Source Maintenance

This document summarizes the public maintenance model for `attention-is-all-you-need-2025`.

## Project scope

`attention-is-all-you-need-2025` is a PyTorch reproduction and learning project for the Transformer machine-translation architecture. It includes data preparation, BPE tokenization, model components, training, inference, REST/Web serving, attention visualization, model analysis, and BLEU-style evaluation notes.

The repository is intended to be useful for:

- students and developers learning the Transformer architecture end to end
- researchers comparing implementation details around preprocessing, masking, decoding, and evaluation
- contributors improving reproducibility, documentation, visualization, and tests

## Maintainer responsibilities

The primary maintainer is responsible for:

- reviewing changes to preprocessing, BPE tokenization, model layers, masks, training, inference, and serving code
- triaging issues about reproducibility, hardware limits, dataset setup, benchmark claims, and visualization behavior
- keeping private data, credentials, large checkpoints, and non-redistributable artifacts out of version control
- documenting dataset assumptions, hardware assumptions, and benchmark provenance
- cutting releases when the public baseline, model behavior, or educational documentation changes materially

## Current maintenance priorities

1. Verify README claims against the checked-in scripts and examples.
2. Replace placeholder contact text with GitHub issue-based support.
3. Add tests around masks, tokenization, inference, and API health checks.
4. Document small/standard model configurations and hardware expectations.
5. Keep checkpoints, logs, and generated data out of the source tree unless redistribution is explicit.

## API-credit use boundary

If external AI/API credits are used, they should support open-source maintenance: documentation, test generation, issue triage, code-review assistance, and educational examples. They should not run a hosted translation service or misrepresent benchmark results.
