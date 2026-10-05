# Dataset card — Amazon Books (D4 E-commerce)

| Field | Value |
|---|---|
| **ID** | `amazon-books` |
| **Source** | McAuley Amazon Review Data — RecBole `amazon-books` category |
| **License** | Academic (McAuley lab terms) |
| **Version** | RecBole processed through 2023 |
| **Users** | TBD on Gate 0 |
| **Items** | TBD |
| **Timestamps** | Expected yes |
| **Metadata** | Categories, brands — category/brand exposure derivable |
| **Group definitions** | Planned: product popularity head/tail |
| **Benchmark status** | **GATE0_PENDING** |
| **Config** | `configs/datasets/amazon-books.yaml` |
| **Prepare** | `agentfairbench prepare --dataset amazon-books --dataset-config configs/datasets/amazon-books.yaml` |
| **Limitations** | Large download; single category frozen for reproducibility |
