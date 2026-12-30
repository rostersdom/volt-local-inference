# Volt — Local LLM Inference for Gemma 4 (GGUF)

**Volt 0.1.0 — MIT-licensed local inference controller, web chat and OpenAI-compatible text API subset for compatible llama.cpp/ggml runtimes.** Validated on Linux x86-64 with an NVIDIA RTX 2050 4 GB, Intel i5-11260H and a Gemma 4 26B-A4B mixture-of-experts (MoE) IQ4_XS GGUF checkpoint with a matching MTP assistant.

Volt provides a private browser chat, configuration and process management, real prefill/decode telemetry, and conservative context, system memory, VRAM and temperature guards. It is not an independent model graph or a llama.cpp replacement. **External runtime, model weights and optional acceleration modules are not included.** Nothing is downloaded or installed automatically.

[Русская документация](README.ru.md) · [Verification and benchmarks](docs/verification.md) · [Local HTTP API](docs/api.md) · [Dependency and licensing notes](docs/dependencies-and-publication.md)

## Quick start: run Gemma 4 GGUF with trusted local dependencies

This version was measured and validated on Linux x86-64, Intel i5-11260H (6 physical cores), one NVIDIA RTX 2050 4 GB, CUDA 13-compatible libraries and the selected local Gemma 4 26B-A4B IQ4_XS derivative + matching Q4_0 MTP assistant. It is not yet a general multi-model/multi-GPU application. Other hardware/runtime builds are not claimed supported. The exact Unsloth b13729-mix runtime uses both llama.cpp MIT and Unsloth AGPL-only covered components; see `docs/dependencies-and-publication.md` before distributing or hosting anything.

1. Supply an existing trusted Python ≥3.11 environment with `aiohttp` (tested Python 3.14.8 / aiohttp 3.14.5, see `requirements.txt`). You may set up your own virtual environment using locally available approved packages; the launcher never runs a package installer or contacts a repository. Set `VOLT_PYTHON` to an existing interpreter if it is not the system Python/this checkout's `.venv/bin/python`.
2. Copy `runtime.example.json` to `${XDG_CONFIG_HOME:-$HOME/.config}/volt/runtime.json`, mode `0600`. Replace the placeholder absolute paths with your legally obtained **existing** backend and compatible CUDA libraries, target GGUF and matching MTP assistant. The exact file identities are pinned by SHA-256 in `volt_config.py`. No weights or runtime files are included. Keep `native_modules` empty if you do not have the optional exact modules; then only Quality and GPU are offered. The optimized Stable/Previous/Original modules are not included or cleared for redistribution.
3. Run `./start-volt --check-config` to verify local dependencies, including target hash (13.9 GB; may take time), assistant, runtime and selected CUDA libraries. It does not launch a server/model. This is fingerprint compatibility, not a complete system library closure or legal clearance.
4. Run `./start-volt`, open **http://127.0.0.1:8098/**, click Start and wait for Ready. The panel loads no model by default. `--config FILE`, `--data-dir DIR` (private mode `0700`, outside source tree), `--port PORT` are available. Defaults follow XDG config/data conventions. Do not start another inference engine on the same GPU simultaneously.

The native backend is started as an owned subprocess, only on loopback with an ephemeral private key for controller→backend requests. Browser/API are loopback-only and no client API key is required; this is intended for a trusted local user, not LAN or internet hosting. Host/Origin/cross-site requests are restricted. External browser fonts/scripts/CDNs and telemetry services are absent. Do not reverse-proxy the API onto a network.

## Inference profiles, MTP and context settings

- Stable Max (optional local module): previously measured approximate MoE/compact-vocabulary acceleration with MTP. Some responses hit max length; complex exact code/JSON/name tasks may fail. Public source alone does not provide this module or its speed. See the measured results below.
- Stable Previous and Original: optional exact prior modules, 4K only. Quality / Full target: no approximate native module, slower; still quantized and no guarantee of factual correctness. GPU / Full target: all expert arithmetic on GPU with RAM backing, much slower on 4 GB VRAM.
- Stable Max 4K/8K/16K verified previously (16K fresh 15,888-token prefill ~479 s); intermediate aligned sizes permitted but not individually tested. 4K default, F16 KV. Other profiles restricted to verified 4K. No fake unsupported settings: reasoning/sampler/draft/threads options are gated; experimental controls remain disabled.
- 2048 output tokens default, configurable up to 4096 with context reserve (4K max3840). If remaining context is smaller, local chat visibly clamps to available space. Timeout limits absence of data, not a healthy stream's total duration. `length` is shown as incomplete, and Continue preserves the exact stored partial assistant prefix and appends to the same turn; no automatic continuation or context shift.
- Real native prefill and decode timing, token counts, context occupancy, CPU/GPU temperature, RAM/RSS/VRAM; previous measurement labeled separately. Unknown prefill progress is indeterminate, never a fake percentage. Startup requires CPU ≤72°C sustained 17 seconds and safe RAM/VRAM; stop only owned runtime at ≥89°C, RAM ≥19.8 GB, RSS ≥17 GB, repeated free VRAM <64 MiB or missing critical telemetry. These conservative limits were designed for the measured laptop, not optimized for every computer.

Data lives outside the repository in a private local directory. New Chat archives the existing chat; Stop doesn't erase chats. Keep copies of your config/data when upgrading and stop Volt normally before swapping source folders. To roll back, start the prior source with the same trusted config/data directory. Never bundle those directories in a release.

## Measured decode throughput on RTX 2050 4 GB

| Test | Actual emitted decode | Scope |
| --- | ---: | --- |
| Earlier approximate Stable | 67.57 tok/s | 20 varied prompts, reasoning off |
| Optional Stable Max | 72.08 / 72.16 tok/s | Same 20 prompts, repeated run |
| Stable Max release-local smoke | 49.83 tok/s | Seven short mixed questions, all stopped naturally |
| Quality / Full target | 22.31 tok/s | A small HTML click-counter, 287 tokens, completed; HTML structure and static JS syntax checked |

The 20-prompt comparison produced identical text and native finish reasons to the **earlier approximate** Stable on 20/20 prompts; 17/20 finished naturally (their rates were 60.64 → 65.47/66.42 tok/s). It does not establish equivalence to the full target or a guaranteed rate on other hardware. The fast external Stable Max module is **not distributed in this source-only release**. No 120+ tok/s claim. The 16K context result used 15,888 actual input tokens and about 479 seconds of prefill. [Full methodology and limitations](docs/verification.md).

## Verify / develop

Run `python -B -m unittest discover -s tests -p 'test_*.py'` in the same environment, then `python -B tests/release_gate.py`. The UI mock is `python -B tests/ui_progress_brand_mock.py` (requires locally installed Google Chrome, no Internet). `tests/e2e.py --idle` and `--live` are explicitly isolated loopback integration checks requiring the optional stable module; live also requires an empty disposable test data dir. `tests/live_portable.py` verifies extra live profiles and continuation; `tests/ui_live_passive.py` verifies actual local HTTP in Chrome using only the stopped synthetic final test history. Never point live tests at a personal history.

The measured performance methodology, compatibility gates and limitations are in `docs/verification.md`. Dependency evidence, unresolved rights, and exact component separation are in `docs/dependencies-and-publication.md`. The original Volt controller/UI source, documentation and tests in this repository are licensed under MIT (see [LICENSE](LICENSE)). External components are not covered by this grant.

## Publication name

Use the visible name **Volt** and subtitle **Local Inference**. There are already unrelated products using Volt in AI/workspace/inference categories (for example https://getvolt.dev/about and https://fromvolt.com/platform/inference); no affiliation or trademark clearance is claimed. A distinctive repository slug such as `volt-local-inference` is preferable to a collision-prone bare `volt`. This repository ships only original controller/UI source, documentation and tests; no backend, CUDA libraries, GGUF, optional native modules or chat data. Redistribution of those external components remains outside this release and needs separate clearance.
