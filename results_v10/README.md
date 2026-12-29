| File | Contents |
|---|---|
| `test.json` | Full test of all policies on 240 unseen and 60 larger scenarios, and panels on or off |
| `federated_4000.jsonl` | Federated comparison with 4,000 flights per area, 30 rounds |
| `federated_12000.jsonl` | The same with 12,000 flights per area |
| `federated_12000_120rounds.jsonl` | 12,000 flights per area, 120 rounds, without pooled and private training |
| `panel_alternatives.json` | Panels against no panel, one more drone, a metal plate, storage boxes and receivers; aiming errors |
| `panel_optimised.json` | The same with panels at optimised places and angles |
| `panel_placement.json` | Rule of thumb, random and optimised placement, with every chosen pose |
| `panel_separate.json`, `_cos1`, `_cos3` | Location and angle told apart, for three element patterns |

The panel files belong to [`docs/ris_panel.md`](../docs/ris_panel.md). How the others were made is in [`v10/README.md`](../v10/README.md).
