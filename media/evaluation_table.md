| Coach | training world (1,500 starts) | noisier world (1,000 starts) | new opponent (hybrid) (1,000 starts) |
|---|---|---|---|
| Always pick and roll left | 0.878 | 0.842 | 0.827 |
| Rulebook expert | 0.809 (-0.069 ± 0.020) | 0.820 (-0.022 ± 0.022) | 0.847 (+0.020 ± 0.007) |
| Surrogate coach | 0.939 (+0.061 ± 0.014) | 0.904 (+0.061 ± 0.025) | 0.828 (+0.001 ± 0.023) |
| Imitation student | 0.809 / 0.819 (-0.069 ± 0.020) | 0.821 (-0.022 ± 0.022) | 0.846 / 0.839 (+0.019 ± 0.007) |
| RL, beta 0 (5 seeds) | 0.922 / 0.920 (+0.044 ± 0.013) | 0.844 / 0.843 (+0.001 ± 0.019) | 0.792 / 0.791 (-0.035 ± 0.026) |
| RL, beta 0.05 | 0.864 / 0.862 (-0.013 ± 0.015) | 0.840 / 0.841 (-0.002 ± 0.018) | 0.847 / 0.841 (+0.020 ± 0.007) |
| RL, beta 0.5 | 0.810 / 0.823 (-0.068 ± 0.019) | 0.820 / 0.823 (-0.022 ± 0.022) | 0.846 / 0.840 (+0.019 ± 0.007) |
| RL, beta 0, mix-and-match | 0.919 (+0.041 ± 0.014) | 0.845 (+0.003 ± 0.019) | 0.878 (+0.051 ± 0.009) |
| RL, beta 0.05, mix-and-match | 0.855 / 0.860 (-0.022 ± 0.017) | 0.835 / 0.839 (-0.007 ± 0.019) | 0.848 / 0.851 (+0.021 ± 0.008) |
| RL inside the surrogate, beta 0 | 0.925 / 0.926 (+0.047 ± 0.014) | 0.855 / 0.854 (+0.012 ± 0.022) | 0.801 (-0.026 ± 0.026) |
| RL inside the surrogate, beta 0.05 | 0.863 / 0.875 (-0.015 ± 0.016) | 0.840 / 0.847 (-0.002 ± 0.019) | 0.846 / 0.848 (+0.018 ± 0.007) |

Expected points per possession. Greedy (most likely play) first; where sampling the coach's probabilities scores differently, that follows after a slash. In brackets: greedy minus always pick and roll left, same starts, 95% range.
