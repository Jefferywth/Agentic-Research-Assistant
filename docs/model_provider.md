# Model Provider Configuration

## Overview

The system supports multiple LLM providers through an OpenAI-compatible abstraction layer. This allows you to use OpenAI, DeepSeek, Qwen, or any OpenAI-compatible API server (including local models via vLLM, Ollama, etc.).

## Architecture

```
BaseLLMClient (ABC)
    └── OpenAICompatibleClient
            ├── OpenAI API
            ├── DeepSeek API
            ├── Qwen (DashScope) API
            └── Any OpenAI-compatible endpoint
```

The `OpenAICompatibleClient` uses the official `openai` Python SDK with configurable `base_url` and `api_key`.

## Configuration

All configuration is via environment variables in `.env`:

### Common

```bash
LLM_PROVIDER=openai_compatible
```

### OpenAI

```bash
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
```

Recommended models:
- `gpt-4o` (best quality, higher cost)
- `gpt-4o-mini` (good balance for MVP)
- `gpt-3.5-turbo` (fast, lower quality)

### DeepSeek

```bash
OPENAI_API_KEY=sk-...              # Use DEEPSEEK_API_KEY here
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_MODEL=deepseek-chat
```

Recommended models:
- `deepseek-chat` (DeepSeek-V3)
- `deepseek-reasoner` (DeepSeek-R1, slower but stronger reasoning)

### Qwen (Alibaba Cloud DashScope)

```bash
OPENAI_API_KEY=sk-...              # Use QWEN_API_KEY here
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
OPENAI_MODEL=qwen-plus
```

Recommended models:
- `qwen-plus` (good balance)
- `qwen-max` (best quality)
- `qwen-turbo` (fast, lower quality)

### Local Models (Ollama, vLLM, etc.)

```bash
OPENAI_API_KEY=not-needed          # Local servers often ignore the key
OPENAI_BASE_URL=http://localhost:8000/v1
OPENAI_MODEL=llama-3.1-8b
```

For Ollama specifically:
```bash
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_MODEL=llama3.1:8b
```

## How It Works

```python
from backend.llm import get_llm_client

client = get_llm_client()
response = client.generate(
    messages=[{"role": "user", "content": "Hello!"}],
    temperature=0.2,
    max_tokens=1024,
)

json_result = client.generate_json(
    messages=[{"role": "user", "content": "Return JSON: {\"key\": \"value\"}"}],
    schema_hint="A JSON object with a 'key' field",
)
```

## Adding a New Provider

To add a new provider:

1. Create a new client class inheriting from `BaseLLMClient` in `backend/llm/`
2. Implement `generate()` and `generate_json()` methods
3. Register it in `backend/llm/__init__.py` factory

## Testing

All LLM tests use `unittest.mock.MagicMock`:

```python
mock_llm = MagicMock()
mock_llm.generate.return_value = "Mocked response"
mock_llm.generate_json.return_value = {"key": "value"}
```

No real API keys are required for unit tests.
