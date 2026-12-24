package llmrouter_test

import (
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"go.opentelemetry.io/otel/exporters/otlp/otlpmetric/otlpmetrichttp"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracehttp"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	colmetricspb "go.opentelemetry.io/proto/otlp/collector/metrics/v1"
	coltracepb "go.opentelemetry.io/proto/otlp/collector/trace/v1"
	commonpb "go.opentelemetry.io/proto/otlp/common/v1"
	metricspb "go.opentelemetry.io/proto/otlp/metrics/v1"
	tracepb "go.opentelemetry.io/proto/otlp/trace/v1"
	"google.golang.org/protobuf/proto"

	"github.com/elloloop/llmrouter"
	"github.com/elloloop/llmrouter/providers/openai"
	"github.com/elloloop/llmrouter/router"
)

type fakeOTLPCollector struct {
	server *httptest.Server

	mu         sync.Mutex
	rawBytes   [][]byte
	traceReqs  []*coltracepb.ExportTraceServiceRequest
	metricReqs []*colmetricspb.ExportMetricsServiceRequest
}

func newFakeOTLPCollector(t *testing.T) *fakeOTLPCollector {
	t.Helper()
	c := &fakeOTLPCollector{}
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/traces", func(w http.ResponseWriter, r *http.Request) {
		body, err := readCollectorBody(r)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		var req coltracepb.ExportTraceServiceRequest
		if err := proto.Unmarshal(body, &req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		c.mu.Lock()
		c.rawBytes = append(c.rawBytes, body)
		c.traceReqs = append(c.traceReqs, &req)
		c.mu.Unlock()
		resp, _ := proto.Marshal(&coltracepb.ExportTraceServiceResponse{})
		w.Header().Set("Content-Type", "application/x-protobuf")
		_, _ = w.Write(resp)
	})
	mux.HandleFunc("/v1/metrics", func(w http.ResponseWriter, r *http.Request) {
		body, err := readCollectorBody(r)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		var req colmetricspb.ExportMetricsServiceRequest
		if err := proto.Unmarshal(body, &req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		c.mu.Lock()
		c.rawBytes = append(c.rawBytes, body)
		c.metricReqs = append(c.metricReqs, &req)
		c.mu.Unlock()
		resp, _ := proto.Marshal(&colmetricspb.ExportMetricsServiceResponse{})
		w.Header().Set("Content-Type", "application/x-protobuf")
		_, _ = w.Write(resp)
	})
	c.server = httptest.NewServer(mux)
	t.Cleanup(c.server.Close)
	return c
}

func readCollectorBody(r *http.Request) ([]byte, error) {
	defer r.Body.Close()
	if strings.EqualFold(r.Header.Get("Content-Encoding"), "gzip") {
		gz, err := gzip.NewReader(r.Body)
		if err != nil {
			return nil, err
		}
		defer gz.Close()
		return io.ReadAll(gz)
	}
	return io.ReadAll(r.Body)
}

func (c *fakeOTLPCollector) spans() []*tracepb.Span {
	c.mu.Lock()
	defer c.mu.Unlock()
	var out []*tracepb.Span
	for _, req := range c.traceReqs {
		for _, rs := range req.GetResourceSpans() {
			for _, ss := range rs.GetScopeSpans() {
				out = append(out, ss.GetSpans()...)
			}
		}
	}
	return out
}

func (c *fakeOTLPCollector) metrics() []*metricspb.Metric {
	c.mu.Lock()
	defer c.mu.Unlock()
	var out []*metricspb.Metric
	for _, req := range c.metricReqs {
		for _, rm := range req.GetResourceMetrics() {
			for _, sm := range rm.GetScopeMetrics() {
				out = append(out, sm.GetMetrics()...)
			}
		}
	}
	return out
}

func (c *fakeOTLPCollector) allRawText() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	var buf bytes.Buffer
	for _, b := range c.rawBytes {
		buf.Write(b)
		buf.WriteByte('\n')
	}
	return buf.String()
}

func spanAttr(sp *tracepb.Span, key string) (*commonpb.AnyValue, bool) {
	for _, kv := range sp.GetAttributes() {
		if kv.GetKey() == key {
			return kv.GetValue(), true
		}
	}
	return nil, false
}

func hasDPAttr(attrs []*commonpb.KeyValue, key, want string) bool {
	for _, kv := range attrs {
		if kv.GetKey() == key && kv.GetValue().GetStringValue() == want {
			return true
		}
	}
	return false
}

// roundTripFunc lets router.Resolve hit our fake upstream server using
// standard production base URLs.
type rewriteHostTransport struct {
	targetBase string
	base       http.RoundTripper
}

func (rt *rewriteHostTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	clone := req.Clone(req.Context())
	clone.URL.Scheme = "http"
	clone.URL.Host = strings.TrimPrefix(rt.targetBase, "http://")
	return rt.base.RoundTrip(clone)
}

func TestOTLPEndToEnd(t *testing.T) {
	collector := newFakeOTLPCollector(t)
	endpoint := strings.TrimPrefix(collector.server.URL, "http://")

	ctx := context.Background()
	traceExp, err := otlptracehttp.New(ctx,
		otlptracehttp.WithEndpoint(endpoint),
		otlptracehttp.WithInsecure(),
	)
	if err != nil {
		t.Fatalf("otlptracehttp.New: %v", err)
	}
	tp := sdktrace.NewTracerProvider(sdktrace.WithSyncer(traceExp))

	metricExp, err := otlpmetrichttp.New(ctx,
		otlpmetrichttp.WithEndpoint(endpoint),
		otlpmetrichttp.WithInsecure(),
	)
	if err != nil {
		t.Fatalf("otlpmetrichttp.New: %v", err)
	}
	mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(sdkmetric.NewPeriodicReader(metricExp)))

	upstreamMux := http.NewServeMux()
	upstreamMux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		sbody := string(body)
		switch {
		case strings.Contains(sbody, `"gpt-4o-refused"`):
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"message":"invalid model secret-upstream-detail"}}`))
		case strings.Contains(sbody, `"gpt-4o-fail"`):
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadGateway)
			_, _ = w.Write([]byte(`{"error":{"message":"bad gateway secret-upstream-502"}}`))
		default:
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"id\":\"1\",\"model\":\"gpt-4o-mini-2026-01-01\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello \"}}]}\n\n"))
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}
			_, _ = w.Write([]byte("data: {\"id\":\"1\",\"model\":\"gpt-4o-mini-2026-01-01\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world\"}}],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":7,\"total_tokens\":18}}\n\n"))
			_, _ = w.Write([]byte("data: [DONE]\n\n"))
		}
	})
	upstreamMux.HandleFunc("/openai/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"id\":\"g1\",\"model\":\"llama-3.3-70b-versatile\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi from groq\"}}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":3,\"total_tokens\":7}}\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	})
	upstreamMux.HandleFunc("/v1/embeddings", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"text-embedding-3-small","data":[{"index":0,"embedding":[0.1,0.2]}],"usage":{"prompt_tokens":5,"total_tokens":5}}`))
	})
	llmSrv := httptest.NewServer(upstreamMux)
	defer llmSrv.Close()

	client, err := openai.New(
		llmrouter.WithAPIKey("sk-secret-api-key-do-not-leak"),
		llmrouter.WithBaseURL(llmSrv.URL+"/v1"),
		llmrouter.WithTracerProvider(tp),
		llmrouter.WithMeterProvider(mp),
	)
	if err != nil {
		t.Fatalf("openai.New: %v", err)
	}

	// 1. Succeeding streamed chat completion.
	stream, err := client.CompletionStream(ctx, llmrouter.ChatRequest{
		Model: "gpt-4o-mini",
		Messages: []llmrouter.Message{
			llmrouter.TextMessage("user", "sensitive prompt alice@example.com 555-0199"),
		},
	})
	if err != nil {
		t.Fatalf("succeed CompletionStream: %v", err)
	}
	var got strings.Builder
	for chunk := range stream.Chunks() {
		for _, c := range chunk.Choices {
			got.WriteString(c.Delta.Content)
		}
	}
	if err := stream.Err(); err != nil {
		t.Fatalf("succeed stream.Err: %v", err)
	}
	if got.String() != "Hello world" {
		t.Fatalf("got stream %q, want %q", got.String(), "Hello world")
	}

	// 2. Succeeding embeddings call.
	embResp, err := client.Embed(ctx, llmrouter.EmbedRequest{
		Model:  "text-embedding-3-small",
		Inputs: []string{"secret embedding text alice@example.com"},
	})
	if err != nil {
		t.Fatalf("Embed: %v", err)
	}
	if len(embResp.Embeddings) != 1 {
		t.Fatalf("got %d embeddings, want 1", len(embResp.Embeddings))
	}

	// 3. Router resolution forwarding TracerProvider + MeterProvider to Groq.
	routed, err := router.Resolve(router.Request{
		Model:    "llama-3.3-70b-versatile",
		Platform: router.PlatformGroq,
		Credentials: router.Credentials{
			APIKey: "sk-secret-groq-key",
		},
		HTTPClient: &http.Client{
			Timeout:   5 * time.Second,
			Transport: &rewriteHostTransport{targetBase: llmSrv.URL, base: http.DefaultTransport},
		},
		TracerProvider: tp,
		MeterProvider:  mp,
	})
	if err != nil {
		t.Fatalf("router.Resolve: %v", err)
	}
	gStream, err := routed.CompletionStream(ctx, llmrouter.ChatRequest{
		Model:    "llama-3.3-70b-versatile",
		Messages: []llmrouter.Message{llmrouter.TextMessage("user", "sensitive prompt")},
	})
	if err != nil {
		t.Fatalf("groq CompletionStream: %v", err)
	}
	for range gStream.Chunks() {
	}
	if err := gStream.Err(); err != nil {
		t.Fatalf("groq stream.Err: %v", err)
	}

	// 4. Refused (400).
	_, err = client.CompletionStream(ctx, llmrouter.ChatRequest{
		Model:    "gpt-4o-refused",
		Messages: []llmrouter.Message{llmrouter.TextMessage("user", "hello")},
	})
	var upErr *llmrouter.ErrUpstream
	if !errors.As(err, &upErr) || upErr.StatusCode != http.StatusBadRequest {
		t.Fatalf("refused err = %v, want *ErrUpstream 400", err)
	}

	// 5. Upstream failure (502) nested under a caller parent span.
	parentCtx, parentSpan := tp.Tracer("example.com/caller").Start(ctx, "gateway.call")
	_, err = client.CompletionStream(parentCtx, llmrouter.ChatRequest{
		Model:    "gpt-4o-fail",
		Messages: []llmrouter.Message{llmrouter.TextMessage("user", "hello")},
	})
	parentSpan.End()
	if !errors.As(err, &upErr) || upErr.StatusCode != http.StatusBadGateway {
		t.Fatalf("fail err = %v, want *ErrUpstream 502", err)
	}

	if err := tp.Shutdown(ctx); err != nil {
		t.Fatalf("tp.Shutdown: %v", err)
	}
	if err := mp.Shutdown(ctx); err != nil {
		t.Fatalf("mp.Shutdown: %v", err)
	}

	spans := collector.spans()
	byName := make(map[string]*tracepb.Span, len(spans))
	for _, sp := range spans {
		byName[sp.GetName()] = sp
	}

	// Check succeed chat span.
	okSpan, ok := byName["chat gpt-4o-mini"]
	if !ok {
		t.Fatalf("missing span 'chat gpt-4o-mini'; got %v", spanNames(spans))
	}
	if v, ok := spanAttr(okSpan, "gen_ai.operation.name"); !ok || v.GetStringValue() != "chat" {
		t.Fatalf("gen_ai.operation.name = %v, want chat", v)
	}
	if v, ok := spanAttr(okSpan, "gen_ai.provider.name"); !ok || v.GetStringValue() != "openai" {
		t.Fatalf("gen_ai.provider.name = %v, want openai", v)
	}
	if v, ok := spanAttr(okSpan, "gen_ai.response.model"); !ok || v.GetStringValue() != "gpt-4o-mini-2026-01-01" {
		t.Fatalf("gen_ai.response.model = %v", v)
	}
	if v, ok := spanAttr(okSpan, "gen_ai.usage.input_tokens"); !ok || v.GetIntValue() != 11 {
		t.Fatalf("gen_ai.usage.input_tokens = %v, want 11", v)
	}
	if v, ok := spanAttr(okSpan, "gen_ai.usage.output_tokens"); !ok || v.GetIntValue() != 7 {
		t.Fatalf("gen_ai.usage.output_tokens = %v, want 7", v)
	}
	if v, ok := spanAttr(okSpan, "gen_ai.client.time_to_first_chunk"); !ok || v.GetDoubleValue() <= 0 {
		t.Fatalf("gen_ai.client.time_to_first_chunk = %v, want > 0", v)
	}

	// Check embeddings span.
	if _, ok := byName["embeddings text-embedding-3-small"]; !ok {
		t.Fatalf("missing embeddings span; got %v", spanNames(spans))
	}

	// Check groq provider attribution via router.Resolve.
	groqSpan, ok := byName["chat llama-3.3-70b-versatile"]
	if !ok {
		t.Fatalf("missing groq span; got %v", spanNames(spans))
	}
	if v, ok := spanAttr(groqSpan, "gen_ai.provider.name"); !ok || v.GetStringValue() != "groq" {
		t.Fatalf("groq span provider = %v, want groq", v)
	}

	// Check refused span.
	refusedSpan, ok := byName["chat gpt-4o-refused"]
	if !ok {
		t.Fatalf("missing refused span")
	}
	if refusedSpan.GetStatus().GetCode() != tracepb.Status_STATUS_CODE_ERROR {
		t.Fatalf("refused span status = %v, want ERROR", refusedSpan.GetStatus())
	}
	if v, ok := spanAttr(refusedSpan, "error.type"); !ok || v.GetStringValue() != "upstream_4xx" {
		t.Fatalf("refused error.type = %v, want upstream_4xx", v)
	}

	// Check fail span inherits trace ID from caller parent span.
	parentSpanProto, ok := byName["gateway.call"]
	if !ok {
		t.Fatalf("missing parent span gateway.call")
	}
	failSpan, ok := byName["chat gpt-4o-fail"]
	if !ok {
		t.Fatalf("missing fail span")
	}
	if !bytes.Equal(failSpan.GetTraceId(), parentSpanProto.GetTraceId()) {
		t.Fatalf("fail span did not inherit parent trace id")
	}
	if !bytes.Equal(failSpan.GetParentSpanId(), parentSpanProto.GetSpanId()) {
		t.Fatalf("fail span parent_span_id mismatch")
	}
	if v, ok := spanAttr(failSpan, "error.type"); !ok || v.GetStringValue() != "upstream_5xx" {
		t.Fatalf("fail error.type = %v, want upstream_5xx", v)
	}

	// Check exported OTLP metrics.
	metrics := collector.metrics()
	var sawDur, sawTokens, sawInput, sawOutput, sawErrDur bool
	for _, m := range metrics {
		switch m.GetName() {
		case "gen_ai.client.operation.duration":
			sawDur = true
			for _, dp := range m.GetHistogram().GetDataPoints() {
				if hasDPAttr(dp.GetAttributes(), "error.type", "upstream_5xx") {
					sawErrDur = true
				}
			}
		case "gen_ai.client.token.usage":
			sawTokens = true
			for _, dp := range m.GetSum().GetDataPoints() {
				if hasDPAttr(dp.GetAttributes(), "gen_ai.token.type", "input") {
					sawInput = true
				}
				if hasDPAttr(dp.GetAttributes(), "gen_ai.token.type", "output") {
					sawOutput = true
				}
			}
		}
	}
	if !sawDur || !sawErrDur {
		t.Fatalf("missing gen_ai.client.operation.duration metrics: sawDur=%v sawErrDur=%v", sawDur, sawErrDur)
	}
	if !sawTokens || !sawInput || !sawOutput {
		t.Fatalf("missing gen_ai.client.token.usage metrics: sawTokens=%v sawInput=%v sawOutput=%v", sawTokens, sawInput, sawOutput)
	}

	// Privacy: no secret, prompt, completion, or upstream body leaks.
	raw := collector.allRawText()
	for _, forbidden := range []string{
		"sk-secret",
		"sensitive prompt",
		"alice@example.com",
		"555-0199",
		"Hello world",
		"Hi from groq",
		"secret embedding",
		"secret-upstream-detail",
		"secret-upstream-502",
	} {
		if strings.Contains(raw, forbidden) {
			t.Fatalf("OTLP payload leaked forbidden string %q", forbidden)
		}
	}
}

func TestOptInDisabledNoop(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"id\":\"1\",\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer srv.Close()

	p, err := openai.New(
		llmrouter.WithAPIKey("sk-example"),
		llmrouter.WithBaseURL(srv.URL),
	)
	if err != nil {
		t.Fatalf("openai.New: %v", err)
	}
	stream, err := p.CompletionStream(context.Background(), llmrouter.ChatRequest{
		Model:    "gpt-4o-mini",
		Messages: []llmrouter.Message{llmrouter.TextMessage("user", "hi")},
	})
	if err != nil {
		t.Fatalf("CompletionStream: %v", err)
	}
	for range stream.Chunks() {
	}
	if err := stream.Err(); err != nil {
		t.Fatalf("stream.Err: %v", err)
	}
}

func spanNames(spans []*tracepb.Span) []string {
	out := make([]string, 0, len(spans))
	for _, s := range spans {
		out = append(out, s.GetName())
	}
	return out
}
