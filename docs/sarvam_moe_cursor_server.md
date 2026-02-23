# sarvam_moe server for Cursor

This repo already includes an OpenAI-compatible HTTP server via `mlx_lm server`.
Use this helper script to run `sarvam_moe` and connect Cursor to it.

## 1) Start the server

```bash
chmod +x scripts/start_sarvam_moe_cursor_server.sh
./scripts/start_sarvam_moe_cursor_server.sh /path/to/your/sarvam_moe_model
```

If you omit the argument, it defaults to `sarvam_moe` (from the current working
directory or cache).

Useful environment overrides:

```bash
SARVAM_MOE_HOST=127.0.0.1
SARVAM_MOE_PORT=8080
SARVAM_MOE_MODEL_PATH=/path/to/sarvam_moe
SARVAM_MOE_MAX_TOKENS=2048
SARVAM_MOE_TEMP=0.2
SARVAM_MOE_TOP_P=0.95
SARVAM_MOE_TRUST_REMOTE_CODE=1
```

## 2) Verify locally

```bash
curl http://127.0.0.1:8080/health
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default_model",
    "messages": [{"role": "user", "content": "Write one sentence about India."}],
    "temperature": 0.2
  }'
```

## 3) Configure Cursor

In Cursor model/provider settings, add a custom OpenAI-compatible provider with:

- Base URL: `http://127.0.0.1:8080/v1`
- API key: any non-empty string (the local server does not require validation)
- Model: `default_model`

After saving, Cursor requests should route to the local `sarvam_moe` server.
