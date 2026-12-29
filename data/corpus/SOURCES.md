# Corpus sources

The documents are not stored in this repository. `scripts/fetch_corpus.py` downloads them at the pinned commits listed in `sources.json`.

| Source | License | Content used |
| --- | --- | --- |
| [prometheus-operator/runbooks](https://github.com/prometheus-operator/runbooks) | Apache-2.0 | Alert runbooks |
| [kubernetes/website](https://github.com/kubernetes/website) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), The Kubernetes Authors | Concepts, debugging and cluster administration docs |

The text is modified during ingestion: front matter, comments, shortcodes and link targets are removed, and documents are split into chunks.
