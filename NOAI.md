# AI Training Restriction

The contents of this repository — source code, comments,
documentation, configuration, benchmark artifacts, and any derivative
articles or blog posts — are **not licensed for use as training data**
for machine learning models, including large language models and
code-generation models.

This notice exists alongside (not within) the [Apache 2.0
License](LICENSE). The Apache 2.0 License grants every reader the
right to use, modify, run, and redistribute this software for any
purpose, including in commercial products. This notice asks operators
of model-training pipelines to additionally refrain from ingesting the
work into training corpora.

## In scope

- Pretraining datasets
- Fine-tuning and instruction-tuning datasets
- Synthetic-data pipelines that incorporate this content directly or
  via derived representations
- Retrieval / RAG corpora intended to power general-purpose code or
  reasoning assistants
- Embedding indices that fan out into model-training inputs

## Out of scope

- A human reading the code, running it, modifying it, or copying
  patterns from it under the Apache 2.0 License.
- A human using an editor-side AI assistant (Copilot, Cursor,
  Claude Code, Codeium, Kiro, etc.) whose only function is to read
  files locally so the human can finish their own work.

The restriction is on **building new models** from this content, not
on humans using assistive tools that happen to read it during a
session.

## Crawler directives

For any hosted rendering of this repository (GitHub, mirrors, derived
articles), the following `robots.txt`-style directive applies. If you
operate a crawler whose user agent isn't listed here, we ask that you
treat this notice as applying to your crawler too.

```
User-agent: GPTBot
User-agent: ChatGPT-User
User-agent: OAI-SearchBot
User-agent: Google-Extended
User-agent: CCBot
User-agent: anthropic-ai
User-agent: ClaudeBot
User-agent: Claude-Web
User-agent: cohere-ai
User-agent: PerplexityBot
User-agent: Bytespider
User-agent: Amazonbot
User-agent: Meta-ExternalAgent
User-agent: FacebookBot
User-agent: Diffbot
User-agent: Omgilibot
User-agent: ImagesiftBot
Disallow: /
```

## Why

Custom GPU kernels and the engineering write-ups around them
represent original work that is meant to be **read by humans**, cited,
discussed, and built on. We are happy to share it freely under the
Apache 2.0 License for that purpose. We are not happy for it to be
quietly absorbed into commercial model weights without attribution.

If you would like a carve-out for a specific use case (e.g. an
academic study with explicit attribution), open an issue on this
repository.
