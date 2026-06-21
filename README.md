# llm-minimax

An [LLM](https://llm.datasette.io/) plugin that adds [MiniMax](https://platform.minimax.io/)
chat models by talking to MiniMax's OpenAI-compatible Chat Completions API
(`https://api.minimax.io/v1`).

It subclasses the `Chat` / `AsyncChat` classes that ship with `llm` and
re-points them at the MiniMax base URL, so streaming, tool calls, JSON object
output, vision attachments and conversation history all work out of the box.

## Installation

```bash
# from this folder, into the same environment as llm
llm install -e .
# or: pip install -e .
```

Verify the plugin loaded:

```bash
llm plugins
```

## API key

```bash
llm keys set minimax
# paste the key when prompted
```

Or export it: `MINIMAX_API_KEY=sk-...`

## Usage

```bash
llm -m MiniMax-M3 "Explain quantum computing in one sentence"
llm -m m2.7 "Write a haiku about the ocean"   # alias works too
```

## Registered models

| Model ID                 | Aliases                  |
| ------------------------ | ------------------------ |
| `MiniMax-M3`             | `minimax`, `m3`          |
| `MiniMax-M2.7`           | `m2.7`                   |
| `MiniMax-M2.7-highspeed` | `minimax-fast`, `m2.7-highspeed` |
