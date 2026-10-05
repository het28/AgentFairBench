# Dataset card — Goodreads (D3 Books)

| Field | Value |
|---|---|
| **ID** | `goodreads` |
| **Source** | Goodreads book interactions via RecBole processed mirror |
| **License** | Academic use — verify redistribution before public release |
| **Version** | TBD on Gate 0 download |
| **Users** | TBD |
| **Items** | TBD |
| **Interactions** | TBD |
| **Timestamps** | Expected yes (sequential audit after download) |
| **Metadata** | Books, genres, authors — author/genre exposure **derivable** |
| **Group definitions** | Planned: book popularity; optional genre coverage (Tier II) |
| **Train/val/test** | RecBole defaults; freeze on first successful load |
| **Candidate generation** | M=100 (planned) |
| **Fairness label** | Popularity/exposure; NOT demographic |
| **Benchmark status** | **GATE0_PENDING** |
| **Config** | `configs/datasets/goodreads.yaml` |
| **Prepare** | `agentfairbench prepare --dataset goodreads --dataset-config configs/datasets/goodreads.yaml` |
| **Limitations** | Not yet in repository; download size may be large |
