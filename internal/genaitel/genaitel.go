// Package genaitel provides OpenTelemetry API-only client span and metric
// instrumentation for llmrouter providers. It never imports an OpenTelemetry
// SDK or exporter, never emits logs, and never records prompts, completions,
// audio, raw payloads, credentials, or upstream error bodies.
package genaitel

import (
	"context"
	"errors"
	"net"
	"sync"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/metric"
	semconv "go.opentelemetry.io/otel/semconv/v1.40.0"
	"go.opentelemetry.io/otel/trace"

	"github.com/elloloop/llmrouter"
)

const (
	// Operation names recorded on gen_ai.operation.name and span names.
	OpChat       = "chat"
	OpEmbeddings = "embeddings"
	OpRerank     = "rerank"
	OpTTS        = "tts"
	OpSTT        = "stt"
	OpRealtime   = "realtime"

	attrTimeToFirstChunk = attribute.Key("gen_ai.client.time_to_first_chunk")
	metricOpDuration     = "gen_ai.client.operation.duration"
	metricTokenUsage     = "gen_ai.client.token.usage"
)

type providerKey struct{}

// WithProvider attaches an explicit logical provider name (for example "groq"
// or "openrouter") to ctx so OpenAI-compatible delegates record themselves
// instead of "openai".
func WithProvider(ctx context.Context, provider string) context.Context {
	if provider == "" {
		return ctx
	}
	return context.WithValue(ctx, providerKey{}, provider)
}

// ProviderName resolves the provider attribute from ctx or falls back to
// defaultProvider.
func ProviderName(ctx context.Context, defaultProvider string) string {
	if ctx != nil {
		if v, ok := ctx.Value(providerKey{}).(string); ok && v != "" {
			return v
		}
	}
	return defaultProvider
}

// Span tracks an in-flight GenAI client call or stream until completion or
// failure, emitting a client span and OpenTelemetry GenAI client metrics.
type Span struct {
	ctx      context.Context
	cfg      *llmrouter.Config
	span     trace.Span
	op       string
	provider string
	reqModel string
	start    time.Time

	firstOnce sync.Once
	endOnce   sync.Once

	mu           sync.Mutex
	respModel    string
	inputTokens  int
	outputTokens int
}

// Start begins a GenAI client span for op against defaultProvider (honoring
// any WithProvider override in ctx) and returns the derived context and Span.
func Start(ctx context.Context, cfg *llmrouter.Config, op, defaultProvider, model string) (context.Context, *Span) {
	provider := ProviderName(ctx, defaultProvider)
	tracer := cfg.TracerProviderOrDefault().Tracer(llmrouter.InstrumentationScope)

	attrs := []attribute.KeyValue{
		semconv.GenAIOperationNameKey.String(op),
		semconv.GenAIProviderNameKey.String(provider),
	}
	name := op
	if model != "" {
		name = op + " " + model
		attrs = append(attrs, semconv.GenAIRequestModel(model))
	}

	ctx, sp := tracer.Start(ctx, name,
		trace.WithSpanKind(trace.SpanKindClient),
		trace.WithAttributes(attrs...),
	)
	return ctx, &Span{
		ctx:      ctx,
		cfg:      cfg,
		span:     sp,
		op:       op,
		provider: provider,
		reqModel: model,
		start:    time.Now(),
	}
}

// Fail records an early failure (before streaming begins or on a synchronous
// call), ends the span, records duration metrics, and returns err unchanged.
func (s *Span) Fail(err error) error {
	if s != nil {
		s.Finish("", nil, err)
	}
	return err
}

// MarkFirstChunk records time-to-first-chunk once for streaming operations.
func (s *Span) MarkFirstChunk() {
	if s == nil {
		return
	}
	s.firstOnce.Do(func() {
		s.span.SetAttributes(attrTimeToFirstChunk.Float64(time.Since(s.start).Seconds()))
	})
}

// RecordChunk records first-chunk timing plus non-empty response model and
// token usage metadata from a streaming chunk.
func (s *Span) RecordChunk(model string, usage *llmrouter.Usage) {
	if s == nil {
		return
	}
	s.MarkFirstChunk()
	if model == "" && usage == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if model != "" {
		s.respModel = model
	}
	if usage != nil {
		s.inputTokens = usage.PromptTokens
		s.outputTokens = usage.CompletionTokens
	}
}

// WrapChatHooks decorates hooks so the span captures time-to-first-chunk on the
// first chunk, token usage from chunks, and stays open until Finish is called.
func (s *Span) WrapChatHooks(hooks llmrouter.ProducerHooks) llmrouter.ProducerHooks {
	if s == nil {
		return hooks
	}
	return llmrouter.ProducerHooks{
		Send: func(c llmrouter.Chunk) bool {
			s.RecordChunk(c.Model, c.Usage)
			return hooks.Send(c)
		},
		Finish: func(err error) {
			hooks.Finish(err)
			s.Finish("", nil, err)
		},
	}
}

// WrapAudioHooks decorates audio stream hooks so TTFT and end-of-stream
// duration are captured until Finish runs.
func (s *Span) WrapAudioHooks(hooks llmrouter.AudioProducerHooks) llmrouter.AudioProducerHooks {
	if s == nil {
		return hooks
	}
	return llmrouter.AudioProducerHooks{
		Send: func(c llmrouter.AudioChunk) bool {
			s.MarkFirstChunk()
			return hooks.Send(c)
		},
		Finish: func(err error) {
			hooks.Finish(err)
			s.Finish("", nil, err)
		},
	}
}

// WrapTranscriptHooks decorates transcript stream hooks so TTFT and
// end-of-stream duration are captured until Finish runs.
func (s *Span) WrapTranscriptHooks(hooks llmrouter.TranscriptProducerHooks) llmrouter.TranscriptProducerHooks {
	if s == nil {
		return hooks
	}
	return llmrouter.TranscriptProducerHooks{
		Send: func(seg llmrouter.TranscriptSegment) bool {
			s.MarkFirstChunk()
			return hooks.Send(seg)
		},
		Finish: func(err error) {
			hooks.Finish(err)
			s.Finish("", nil, err)
		},
	}
}

// Finish closes the span and records duration and token metrics once. Explicit
// non-empty respModel/usage arguments override chunk-accumulated values.
func (s *Span) Finish(respModel string, usage *llmrouter.Usage, err error) {
	if s == nil {
		return
	}
	s.endOnce.Do(func() {
		dur := time.Since(s.start).Seconds()

		s.mu.Lock()
		finalModel := s.respModel
		inTok := s.inputTokens
		outTok := s.outputTokens
		s.mu.Unlock()

		if respModel != "" {
			finalModel = respModel
		}
		if usage != nil {
			inTok = usage.PromptTokens
			outTok = usage.CompletionTokens
		}

		if finalModel != "" {
			s.span.SetAttributes(semconv.GenAIResponseModel(finalModel))
		}
		if inTok > 0 {
			s.span.SetAttributes(semconv.GenAIUsageInputTokens(inTok))
		}
		if outTok > 0 {
			s.span.SetAttributes(semconv.GenAIUsageOutputTokens(outTok))
		}

		errType := ClassifyError(err)
		if errType != "" {
			s.span.SetAttributes(semconv.ErrorTypeKey.String(errType))
			s.span.SetStatus(codes.Error, errType)
		}
		s.span.End()

		s.recordMetrics(dur, finalModel, inTok, outTok, errType)
	})
}

func (s *Span) recordMetrics(dur float64, respModel string, inTok, outTok int, errType string) {
	meter := s.cfg.MeterProviderOrDefault().Meter(llmrouter.InstrumentationScope)

	attrs := []attribute.KeyValue{
		semconv.GenAIOperationNameKey.String(s.op),
		semconv.GenAIProviderNameKey.String(s.provider),
	}
	if s.reqModel != "" {
		attrs = append(attrs, semconv.GenAIRequestModel(s.reqModel))
	}
	if respModel != "" {
		attrs = append(attrs, semconv.GenAIResponseModel(respModel))
	}

	durAttrs := attrs
	if errType != "" {
		durAttrs = append(append([]attribute.KeyValue(nil), attrs...), semconv.ErrorTypeKey.String(errType))
	}

	if h, err := meter.Float64Histogram(metricOpDuration,
		metric.WithDescription("Duration of GenAI client operations."),
		metric.WithUnit("s"),
	); err == nil {
		h.Record(s.ctx, dur, metric.WithAttributes(durAttrs...))
	} else {
		otel.Handle(err)
	}

	if inTok <= 0 && outTok <= 0 {
		return
	}
	c, err := meter.Int64Counter(metricTokenUsage,
		metric.WithDescription("Number of input and output tokens used."),
		metric.WithUnit("{token}"),
	)
	if err != nil {
		otel.Handle(err)
		return
	}
	if inTok > 0 {
		inAttrs := append(append([]attribute.KeyValue(nil), attrs...), semconv.GenAITokenTypeInput)
		c.Add(s.ctx, int64(inTok), metric.WithAttributes(inAttrs...))
	}
	if outTok > 0 {
		outAttrs := append(append([]attribute.KeyValue(nil), attrs...), semconv.GenAITokenTypeOutput)
		c.Add(s.ctx, int64(outTok), metric.WithAttributes(outAttrs...))
	}
}

// ClassifyError maps err into a low-cardinality, privacy-safe error.type
// string without ever capturing request/response bodies or secrets.
func ClassifyError(err error) string {
	if err == nil {
		return ""
	}
	if errors.Is(err, context.Canceled) {
		return "cancelled"
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return "timeout"
	}
	var ue *llmrouter.ErrUpstream
	if errors.As(err, &ue) {
		switch {
		case ue.StatusCode == 429:
			return "rate_limited"
		case ue.StatusCode >= 400 && ue.StatusCode < 500:
			return "upstream_4xx"
		case ue.StatusCode >= 500:
			return "upstream_5xx"
		default:
			return "stream_error"
		}
	}
	var ne net.Error
	if errors.As(err, &ne) {
		if ne.Timeout() {
			return "timeout"
		}
		return "network_error"
	}
	if errors.Is(err, llmrouter.ErrInvalidConfig) {
		return "invalid_config"
	}
	return "client_error"
}
