# Reasoning probe, 2026-12-02

Model `openrouter/anthropic/claude-haiku-5.5`. Prompt: the eval prompt (`agent.build_messages`), plain mode, no temperature; output tokens include reasoning tokens.

```
reasoning probe - jd_001 - claude-haiku-5.5 via OpenRouter
same prompt, plain mode, 3 calls each

reasoning: default (nothing sent)
  call  output tokens  reasoning  reply chars  cost
  1               768        565          483  $0.000669
  2               700        514          442  $0.000635
  3               882        696          442  $0.000726

reasoning: off  {"effort": "none"}
  call  output tokens  reasoning  reply chars  cost
  1               244          0          590  $0.000407
  2               259          0          626  $0.000414
  3               261          0          635  $0.000415

mean output tokens: 783 vs 255   mean cost per call: $0.00068 vs $0.00041
total $0.003267 (cost source: provider)
upstream: Claude Platform on AWS (6)
```
