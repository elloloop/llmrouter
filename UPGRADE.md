# Upgrade Notes

## v1.2.0 — Opt-in OpenTelemetry Observability

`llmrouter` remains an API-only library: telemetry defaults to no-op and never initializes an SDK, starts exporters, emits logs, or reads `OTEL_*` environment variables on its own. Callers opt in by configuring OpenTelemetry in their application or passing explicit providers.

### Additive API & Settings

All existing constructors, options, types, and behavior are unchanged. The following additive API members are introduced:

| Symbol | Default | Description |
|---|---|---|
| `llmrouter.Config.TracerProvider` | `nil` (falls back to `otel.GetTracerProvider()`, no-op unless configured) | Custom `trace.TracerProvider` for client spans. |
| `llmrouter.Config.MeterProvider` | `nil` (falls back to `otel.GetMeterProvider()`, no-op unless configured) | Custom `metric.MeterProvider` for client metrics. |
| `llmrouter.WithTracerProvider(tp)` | — | Functional option setting `Config.TracerProvider`. |
| `llmrouter.WithMeterProvider(mp)` | — | Functional option setting `Config.MeterProvider`. |
| `(*llmrouter.Config).TracerProviderOrDefault()` | `otel.GetTracerProvider()` | Resolves effective tracer provider. |
| `(*llmrouter.Config).MeterProviderOrDefault()` | `otel.GetMeterProvider()` | Resolves effective meter provider. |
| `llmrouter.InstrumentationScope` | `"github.com/elloloop/llmrouter"` | Tracer and meter instrumentation scope name. |
| `router.Request.TracerProvider` | `nil` | Optional `trace.TracerProvider` forwarded by `router.Resolve`. |
| `router.Request.MeterProvider` | `nil` | Optional `metric.MeterProvider` forwarded by `router.Resolve`. |

### Spans & Metrics Emitted When Enabled

Every provider operation (`chat`, `embeddings`, `rerank`, `tts`, `stt`, `realtime`) creates a client span and records metrics using OpenTelemetry GenAI semantic conventions:

- **Spans**: `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.response.model`, `gen_ai.client.time_to_first_chunk` (seconds, streaming calls), `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, and coarse `error.type` (`rate_limited`, `upstream_4xx`, `upstream_5xx`, `stream_error`, `timeout`, `cancelled`, `network_error`, `invalid_config`, `client_error`).
- **Metrics**: `gen_ai.client.operation.duration` (`s` histogram) and `gen_ai.client.token.usage` (`{token}` counter, split by `gen_ai.token.type`).

### Privacy Guarantees

`llmrouter` never records prompts, completions, transcripts, audio payloads, API keys, raw HTTP bodies, end-user IDs, tenant IDs, or upstream error messages in span attributes, span statuses, or metric labels.

### Upgrading

No breaking changes. Applications that do not configure OpenTelemetry incur no-op overhead. Applications using an OpenTelemetry SDK can either register global providers (`otel.SetTracerProvider`, `otel.SetMeterProvider`) or pass explicit providers:

```go
p, err := openai.New(
    llmrouter.WithAPIKey(os.Getenv("OPENAI_API_KEY")),
    llmrouter.WithTracerProvider(tp),
    llmrouter.WithMeterProvider(mp),
)
```
