# Coding Agent Clients

[README](../README.md) | [Server](SERVER.md)

With the Jucee app, its supervisor serves the OpenAI- and Anthropic-compatible
API for the active model ([docs/PROXY.md](../../docs/PROXY.md) lists the routes)
on the port in `~/.jucee/port` (47291 on a new install; a Mac installed before
that default keeps 8000). A machine in a cluster asks remote clients for the
cluster's API key as a bearer token ([docs/CLUSTER.md](../../docs/CLUSTER.md));
local clients on loopback are never asked. If you run `jucee-engine` standalone
without Jucee, it listens on port `8000` instead:

```sh
./jucee-engine --ctx 100000 --kv-disk-dir ~/ds4-kv --kv-disk-space-mb 8192
```

Set the client's context limit no higher than the server's. Output tokens also
consume that context; a client limit does not enlarge the server allocation.
The examples below target Jucee on localhost (`127.0.0.1:47291`). The
`jucee-local` placeholder is used on loopback, where no key is required. For a
remote Mac in a cluster, change the address and replace `jucee-local` with the
cluster's API key.

Replace `<model-id>` below with the model you run: either its entry id in
`~/.jucee/models.ini` (for a model from Downloads, its download name, such as
`qwen38-q4k`) or a name from `curl -s http://127.0.0.1:47291/v1/models`.

## Pi

Add this provider to `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "jucee": {
      "baseUrl": "http://127.0.0.1:47291/v1",
      "api": "openai-completions",
      "apiKey": "jucee-local",
      "compat": {
        "supportsStore": false,
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": true,
        "supportsUsageInStreaming": true,
        "maxTokensField": "max_tokens",
        "supportsStrictMode": false,
        "thinkingFormat": "deepseek",
        "requiresReasoningContentOnAssistantMessages": true
      },
      "models": [{
        "id": "<model-id>",
        "name": "DeepSeek V4.1 Flash",
        "reasoning": true,
        "thinkingLevelMap": {
          "off": null, "minimal": "low", "low": "low",
          "medium": "medium", "high": "high", "xhigh": "xhigh"
        },
        "input": ["text"],
        "contextWindow": 100000,
        "maxTokens": 16384,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
      }]
    }
  }
}
```

Select `jucee/<model-id>` (or your active model id
from `/v1/models`) in Pi. This is a text-only client configuration; image use
also requires the appropriate client input declaration and server vision
encoder.

## OpenCode

Merge the provider into `~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "jucee": {
      "name": "Jucee",
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0.1:47291/v1",
        "apiKey": "jucee-local"
      },
      "models": {
        "<model-id>": {
          "name": "DeepSeek V4.1 Flash",
          "limit": {"context": 100000, "output": 16384}
        }
      }
    }
  }
}
```

Select `jucee/<model-id>` as the model.

## Codex CLI

Use the Responses API. Add a provider to `~/.codex/config.toml`:

```toml
[model_providers.jucee]
name = "Jucee"
base_url = "http://127.0.0.1:47291/v1"
wire_api = "responses"
stream_idle_timeout_ms = 1000000
```

```sh
codex --model <model-id> -c model_provider=jucee
```

## Claude Code

Use the Anthropic-compatible endpoint. A shell wrapper can select the local
model for the main agent and its secondary model roles:

```sh
#!/bin/sh
unset ANTHROPIC_API_KEY
export ANTHROPIC_BASE_URL="http://127.0.0.1:47291"
export ANTHROPIC_AUTH_TOKEN="jucee-local"
export ANTHROPIC_MODEL="<model-id>"
export ANTHROPIC_DEFAULT_SONNET_MODEL="<model-id>"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="<model-id>"
export ANTHROPIC_DEFAULT_OPUS_MODEL="<model-id>"
export CLAUDE_CODE_SUBAGENT_MODEL="<model-id>"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_STREAM_IDLE_TIMEOUT_MS=600000
exec claude "$@"
```

Give the wrapper a different name from `claude`. Agent clients can send large
initial prompts, so the first prefill may take time. Disk caching helps reuse
compatible prefixes on later sessions.
