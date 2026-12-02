| model | setup | runs | blind acc | blind n | gold acc | gold n | gap (points) |
|---|---|---|---|---|---|---|---|
| openrouter/anthropic/claude-haiku-5.5 | B | 3 | 84.8% (84.3%-85.2%) | 4-5 | 87.8% (87.2%-88.2%) | 16-20 | -3.0 |
| openrouter/anthropic/claude-haiku-5.5 | C | 3 | 84.7% (84.2%-85.0%) | 4-5 | 87.6% (87.5%-87.7%) | 16-19 | -2.9 |
| openrouter/qwen/qwen-2.5-7b-instruct | B | 3 | 73.9% (69.5%-76.3%) | 5 | 68.2% (66.0%-70.4%) | 19-20 | +5.8 |
| openrouter/qwen/qwen-2.5-7b-instruct | C | 3 | 73.9% (73.3%-74.9%) | 5 | 68.2% (66.5%-69.8%) | 19-20 | +5.7 |
| openrouter/qwen/qwen3-235b-a22b-2507 | B | 3 | 86.1% (84.2%-88.0%) | 4-5 | 85.6% (85.1%-86.0%) | 17-19 | +0.5 |
| openrouter/qwen/qwen3-235b-a22b-2507 | C | 3 | 86.5% (86.1%-86.7%) | 5 | 86.1% (85.6%-87.0%) | 19-20 | +0.3 |

Second label set: data/labels_blind (jd_004, jd_005, jd_008, jd_014, jd_015). Accuracy = normalized field accuracy over valid outputs; `n` = labelled
documents with a valid output behind each run's figure; cells are mean (min-max) over the runs; gap = blind - gold.
