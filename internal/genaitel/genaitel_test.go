package genaitel_test

import (
	"context"
	"errors"
	"net"
	"testing"
	"time"

	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/elloloop/llmrouter"
	"github.com/elloloop/llmrouter/internal/genaitel"
)

type timeoutNetErr struct{}

func (timeoutNetErr) Error() string   { return "timed out" }
func (timeoutNetErr) Timeout() bool   { return true }
func (timeoutNetErr) Temporary() bool { return true }

type otherNetErr struct{}

func (otherNetErr) Error() string   { return "reset" }
func (otherNetErr) Timeout() bool   { return false }
func (otherNetErr) Temporary() bool { return false }

func TestClassifyError(t *testing.T) {
	cases := []struct {
		name string
		err  error
		want string
	}{
		{"nil", nil, ""},
		{"cancelled", context.Canceled, "cancelled"},
		{"deadline", context.DeadlineExceeded, "timeout"},
		{"rate_limited", &llmrouter.ErrUpstream{Provider: "openai", StatusCode: 429, Body: "secret body"}, "rate_limited"},
		{"4xx", &llmrouter.ErrUpstream{Provider: "openai", StatusCode: 401, Body: "secret key sk-123"}, "upstream_4xx"},
		{"5xx", &llmrouter.ErrUpstream{Provider: "openai", StatusCode: 503, Body: "upstream down"}, "upstream_5xx"},
		{"stream_err", &llmrouter.ErrUpstream{Provider: "openai", StatusCode: 0, Body: "overloaded"}, "stream_error"},
		{"net_timeout", timeoutNetErr{}, "timeout"},
		{"net_other", otherNetErr{}, "network_error"},
		{"invalid_cfg", llmrouter.ErrInvalidConfig, "invalid_config"},
		{"client_err", errors.New("boom"), "client_error"},
	}
	for _, tc := range cases {
		if got := genaitel.ClassifyError(tc.err); got != tc.want {
			t.Errorf("%s: ClassifyError = %q, want %q", tc.name, got, tc.want)
		}
	}
}

func TestStreamSpanRecordsTTFTUsageAndMetrics(t *testing.T) {
	sr := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(sr))
	reader := sdkmetric.NewManualReader()
	mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
	t.Cleanup(func() {
		_ = tp.Shutdown(context.Background())
		_ = mp.Shutdown(context.Background())
	})

	cfg, err := llmrouter.NewConfig(
		llmrouter.WithTracerProvider(tp),
		llmrouter.WithMeterProvider(mp),
	)
	if err != nil {
		t.Fatalf("NewConfig: %v", err)
	}

	ctx := genaitel.WithProvider(context.Background(), "groq")
	sctx, spanTel := genaitel.Start(ctx, cfg, genaitel.OpChat, "openai", "llama-3.3-70b")
	stream, _, hooks := llmrouter.NewStream(sctx)
	hooks = spanTel.WrapChatHooks(hooks)

	time.Sleep(2 * time.Millisecond)
	if ok := hooks.Send(llmrouter.Chunk{
		Model: "llama-3.3-70b-versatile",
		Usage: &llmrouter.Usage{PromptTokens: 12, CompletionTokens: 8, TotalTokens: 20},
	}); !ok {
		t.Fatal("Send returned false")
	}
	if len(sr.Ended()) != 0 {
		t.Fatal("span ended before Finish")
	}
	hooks.Finish(nil)
	for range stream.Chunks() {
	}
	if err := stream.Err(); err != nil {
		t.Fatalf("stream.Err: %v", err)
	}

	ended := sr.Ended()
	if len(ended) != 1 {
		t.Fatalf("ended spans = %d, want 1", len(ended))
	}
	attrs := map[string]any{}
	for _, kv := range ended[0].Attributes() {
		attrs[string(kv.Key)] = kv.Value.AsInterface()
	}
	if attrs["gen_ai.provider.name"] != "groq" {
		t.Fatalf("provider = %v, want groq", attrs["gen_ai.provider.name"])
	}
	if attrs["gen_ai.response.model"] != "llama-3.3-70b-versatile" {
		t.Fatalf("response model = %v", attrs["gen_ai.response.model"])
	}
	if _, ok := attrs["gen_ai.client.time_to_first_chunk"]; !ok {
		t.Fatal("missing gen_ai.client.time_to_first_chunk attribute")
	}
	if attrs["gen_ai.usage.input_tokens"] != int64(12) || attrs["gen_ai.usage.output_tokens"] != int64(8) {
		t.Fatalf("unexpected token usage attrs: %+v", attrs)
	}

	var rm metricdata.ResourceMetrics
	if err := reader.Collect(context.Background(), &rm); err != nil {
		t.Fatalf("Collect: %v", err)
	}
	seenMetrics := map[string]bool{}
	for _, sm := range rm.ScopeMetrics {
		for _, m := range sm.Metrics {
			seenMetrics[m.Name] = true
		}
	}
	if !seenMetrics["gen_ai.client.operation.duration"] || !seenMetrics["gen_ai.client.token.usage"] {
		t.Fatalf("missing GenAI metrics: %+v", seenMetrics)
	}
}

var _ net.Error = timeoutNetErr{}
