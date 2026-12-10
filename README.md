# LLM Token Logprob Perplexity Calculator

**GOVIND AI LABS — Govind Singh Kushwah**

Calculate mean negative log likelihood and token perplexity from fictional precomputed log probabilities.

## Quick Start

Python 3.10+; standard library only.

```sh
python main.py examples/input.json
python -m unittest discover -s tests -v
```

## Scope and Limitations

Natural-log probabilities in integer millionths, bounded to -100 through zero; results rounded to six decimals. Not model inference or an accuracy claim. Use synthetic data only.

## Research Context and Attribution

- [huggingface/sentence-transformers](https://github.com/huggingface/sentence-transformers) — register #31, reported license: Apache-2.0; research reference only.
- [ollama/ollama](https://github.com/ollama/ollama) — register #59, reported license: MIT; research reference only.

Independently written with AI assistance. No upstream repository code, assets, models or datasets copied or bundled. Upstream licenses remain unchanged. Original contribution: MIT, as authorized by the repository owner.

## Verification

See TEST_REPORT.txt. Remote GitHub CI not verified.

Original contribution: MIT (see LICENSE). Upstream licenses and attribution remain unchanged.
