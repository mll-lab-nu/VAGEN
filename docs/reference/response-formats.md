# Response formats

How the model is asked to answer, and what counts as a well-formed turn. The per-environment
defaults are also here.

## Prompt formats

`prompt_format` in `envs[].config` selects the response the model is asked for and how it is
parsed.

| Format | Response shape |
|---|---|
| `wm` | `<perception>...</perception><reasoning>...</reasoning><prediction>...</prediction><answer>...</answer>` |
| `wm_think` | Optional native `<think>...</think>` prefix, then the full `wm` response |
| `free_think` | `<think>...</think><answer>...</answer>`; the opening `<think>` may come from the chat template |
| `answer` | Optional free text or closed thinking, then one `<answer>...</answer>` at the end |
| `no_think` | Exactly one `<answer>...</answer>` and nothing else |
| `eval_mode` | Like `answer`: lenient text before one final `<answer>...</answer>` |

| Env | Formats | Default |
|---|---|---|
| sokoban | `wm`, `wm_think`, `free_think`, `answer` | `wm` |
| frozenlake | `wm`, `free_think` | `free_think` |
| primitive_skill | `wm`, `free_think` | `wm` |
| navigation | `wm`, `free_think`, `no_think`, `eval_mode` | `free_think` |

SpatialGym has no `prompt_format` key: `prompt_config.enable_think: true` (default) uses
`free_think`, `false` uses answer-only parsing. For native-thinking models use `wm_think` or
`free_think` ([Models](../guides/models.md#native-thinking-models)).
[State reward](../guides/state-reward.md) requires `wm` or `wm_think`.

## Response-format rules

A turn is well-formed (`format_correct`) only when:

- The whole response, apart from surrounding whitespace, matches the format, sections in order.
- Each section appears once and contains no other section's tag.
- `<answer>` holds 1 to `max_actions_per_step` actions separated by `action_sep`; a longer
  list is malformed, not truncated.

Text inside a closed `<think>...</think>` is never executed or scored; only sections after the
last `</think>` count.

A malformed turn earns no format or state reward. Whether an action salvaged from its text
still executes depends on the environment: Sokoban and FrozenLake discard it under
`strict_format: true` (the default) and execute it under `false`; Navigation never executes
it; PrimitiveSkill and SpatialGym always do. On Sokoban `free_think` and SpatialGym, the
salvaged action may come from GLM's native `<|begin_of_box|>...<|end_of_box|>` answer.
