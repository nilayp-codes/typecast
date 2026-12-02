# Claude Haiku 5.5 schema mode: constraint violations by upstream provider

Model `openrouter/anthropic/claude-haiku-5.5`, reasoning off, strict `json_schema` with OpenRouter
`require_parameters`, 2026-12-01.

## Per provider, from the eval runs

Source: `logs/attempts.jsonl` (gitignored), limited to the eval ids of the 2026-12-01 report files below and counted
with the eval's own `soa.eval.constraint_violations`, applied to each provider's replies separately. A reply counts
once if it broke at least one constraint the schema carries; the per-kind columns count replies containing that kind.
The per-provider totals add up to the `constraint_violations.n_outputs` of the reports (C 2 + 6 + 5 = 13, D 6).

| setup | eval ids (report files) | provider | replies | replies breaking a schema constraint | list_size (30-item cap on `skills`) | string_length | documents over the cap |
|---|---|---|---|---|---|---|---|
| C x3 | 3b44af, ad1b7b, 9f3b77 (`*_C.json`, `*_C_2.json`, `*_C_3.json`) | Azure | 50 | 8 | 6 | 2 | jd_002, jd_003, jd_005, jd_021, jd_029 |
| C x3 | | Anthropic | 21 | 4 | 4 | 0 | jd_002, jd_003, jd_005 |
| C x3 | | Google | 19 | 1 | 0 | 1 | none |
| C x3 | | **total** | **90** | **13** | **10** | **3** | |
| D x1 | d98b75 (`*_D.json`) | Azure | 20 | 4 | 4 | 0 | jd_003, jd_021, jd_029 |
| D x1 | | Google | 11 | 1 | 1 | 0 | jd_029 |
| D x1 | | Anthropic | 5 | 1 | 0 | 1 | none |
| D x1 | | **total** | **36** | **6** | **5** | **1** | |

Setups A and B were all served by Claude Platform on AWS (the `providers` field of each report), which never served a
schema-mode request (see the 404 below).

## Pinned-provider probe (outside the eval)

A scratch script, not `soa eval`: jd_002, strict `json_schema`, reasoning off, `provider.order` set to one provider,
`allow_fallbacks: false`, `require_parameters: true`, 3 calls per provider. Total cost $0.0079. No log lines were
written, so this table is the record.

| provider slug | served by | `skills` items per call | valid |
|---|---|---|---|
| google-vertex | Google | 33, 35, 35 | 0 of 3 |
| azure | Azure | 30, 30, 30 | 3 of 3 |
| anthropic | Anthropic | 35, 33, 35 | 0 of 3 |
| claude-on-aws | (no endpoint) | HTTP 404 x3 | n/a |
| amazon-bedrock | (no endpoint) | HTTP 404 x3 | n/a |

Azure's 3 of 3 at exactly 30 is not taken as proof that it enforces the cap: Azure replies went over 30 in the eval
runs above, jd_002 among them.

The 404 text, in full:

> No endpoints found for anthropic/claude-haiku-5.5. Every candidate endpoint was removed during routing: Filter by
> Regional Surcharge removed google-vertex/europe, google-vertex/us, azure/us, amazon-bedrock/us-east-1,
> amazon-bedrock/eu-west-1; Filter by Parameters removed claude-on-aws, amazon-bedrock; Filter by Fallback removed
> google-vertex/global, azure/global, anthropic.

"Filter by Parameters removed claude-on-aws, amazon-bedrock" is `require_parameters` excluding those two providers in
schema mode, which is why setups C and D only ever routed to Azure, Anthropic and Google.
