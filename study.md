# How few reversals would change the conclusion?

Losses are examples that off gets right and medium gets wrong. The reported p is the two-sided exact sign test at the first failing overlap. Paired predictions were not recorded, so these are sensitivity limits.

| Dataset | Cutoff | Net gain | Last passing losses | First failing losses | Exact p |
|---|---|---|---|---|---|
| covertype | 0.05 | 9 | 4 | 5 | 0.06357 |
| covertype | 0.025 | 9 | 2 | 3 | 0.03516 |
| covertype | 0.01 | 9 | 0 | 1 | 0.01172 |
| adult | 0.05 | 3 | None | 0 | 0.25 |
| adult | 0.025 | 3 | None | 0 | 0.25 |
| adult | 0.01 | 3 | None | 0 | 0.25 |

[Try the interactive demo](https://himanshu748.github.io/tabpfn-workshop/uncertainty/) · [Reproduce the comparison](https://github.com/himanshu748/tabpfn-workshop/blob/main/STUDIES.md)
