# Remote environments

<p class="vg-summary">Run an environment in its own process, on this machine or another one.</p>

`RemoteEnv` is the client for any environment served over HTTP. It reads the keys below and
forwards every other `config` key to the server-side environment.

| Key | Default | Description |
|---|---|---|
| `base_urls` | none | Server URL, or a list of URLs. Required unless `url_file` is set. |
| `url_file` | none | File with one URL per line. |
| `timeout` | `120.0` | Request timeout in seconds. |
| `retries`, `backoff` | `6`, `2.0` | Retries per request and backoff multiplier. |
| `failover_after_failures` | `4` | Switch to the next URL after this many failures. |
| `token` | none | API key sent to the server. |

To serve your own environment this way, see [Custom environment](../customize/environment.md).

[Navigation](navigation.md) and [PrimitiveSkill](primitive-skill.md) work this way.
