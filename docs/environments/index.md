# Environments

VAGEN comes with five environments behind one interface. You choose them in a
[dataset YAML](../reference/dataset.md), for training and for evaluation.

<ul class="vg-gallery" markdown>
<li markdown>![Sokoban room with a player, a box and a target](../assets/images/env-sokoban.webp)[Sokoban](sokoban.md) Push the box onto the target</li>
<li markdown>![FrozenLake grid with holes and a gift](../assets/images/env-frozenlake.webp)[FrozenLake](frozenlake.md) Reach the gift, avoid the holes</li>
<li markdown>![First-person view of a dining room](../assets/images/env-navigation.webp)[Navigation](navigation.md) Find an object in a home</li>
<li markdown>![Robot arm behind a stack of three cubes](../assets/images/env-primitiveskill.webp)[PrimitiveSkill](primitive-skill.md) Move objects with a robot arm</li>
<li markdown>![First-person view of a room with a few objects](../assets/images/env-spatialgym.webp)[SpatialGym](spatial-gym.md) Explore, then answer questions</li>
</ul>

## Compare them

| Environment | Dataset `name` | Observation | Prerequisites | State reward |
|---|---|---|---|---|
| [Sokoban](sokoban.md) | `Sokoban` | `text` (default) or `vision` | none | yes (judge or exact) |
| [FrozenLake](frozenlake.md) | `FrozenLake` | `text` (default) or `vision` | none | yes (judge or exact) |
| [Navigation](navigation.md) | `RemoteEnv` (task set in `config.eval_set`) | `vision` (egocentric RGB) | AI2-THOR env server | no |
| [PrimitiveSkill](primitive-skill.md) | `RemoteEnv` (task in `config.env_id`) | `vision` (default) or `text` | ManiSkill env server | no |
| [SpatialGym](spatial-gym.md) | `SpatialGym` | `vision` | dataset download, extra requirements | no |

Names map to classes in `vagen/configs/env_registry.yaml`. Navigation and PrimitiveSkill run
in a separate server process that the [RemoteEnv](remote.md) client talks to. To bring your
own task, see [Add an environment](../customize/environment.md).

## Common `config` keys

These go under `envs[].config`. The recipes in `examples/train/<env>/` and
`examples/evaluate/<env>/` often override the defaults below.

| Key | Sokoban | FrozenLake | PrimitiveSkill | Navigation | SpatialGym | Description |
|---|---|---|---|---|---|---|
| `render_mode` | `text` | `text` | `vision` | n/a | `vision` | `text` or `vision`. |
| `format_reward` | `0.1` | `0.02` | `0.1` | `0.0` | `0.0` | Paid on a well-formed turn with a valid action. Navigation: an end-of-episode bonus on success if every turn was well-formed. |
| `success_reward` | `1.0` | `1.0` | `10.0` | `1.0` | n/a | Paid on task success. |
| `strict_format` | `true` | `true` | n/a | n/a | n/a | Discard actions salvaged from a malformed turn. |
| `max_actions_per_step` | `3` | `5` | `2` | `5` | n/a | Actions allowed in one `<answer>`. |
| `action_sep` | `,` | `,` | <code>&#124;</code> | <code>&#124;</code> | n/a | Separator between actions. |
| `use_example_in_sys_prompt` | `true` | `true` | n/a | n/a | n/a | Include a worked example in the system prompt. |
| `image_placeholder` | `<image>` | `<image>` | `<image>` | `<image>` | `<image>` | Image token in vision observations. |
