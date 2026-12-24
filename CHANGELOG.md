# Changelog

## [1.2.0](https://github.com/elloloop/llmrouter/compare/v1.1.0...v1.2.0) (2026-12-24)


### Features

* **otel:** add WithTracerProvider and WithMeterProvider API options ([#21](https://github.com/elloloop/llmrouter/issues/21)) ([055f163](https://github.com/elloloop/llmrouter/commit/055f163dcf9032bb26076e0f4d93f4445fa4603f))
* **otel:** instrument GenAI client spans, TTFT, and metrics across providers ([#23](https://github.com/elloloop/llmrouter/issues/23)) ([d177620](https://github.com/elloloop/llmrouter/commit/d177620de852adf3b4a6c970a2720be712a51d74))

## [1.1.0](https://github.com/elloloop/llmrouter/compare/v1.0.1...v1.1.0) (2026-10-12)


### Features

* **anthropic:** add bounded native message completion ([19e3fbb](https://github.com/elloloop/llmrouter/commit/19e3fbb61752c00648af3053ee793aaaa2b8eb72))


### Bug Fixes

* **geminilive:** preserve context errors during blocked reads ([96de13f](https://github.com/elloloop/llmrouter/commit/96de13faf2ead72ea61fd6c51aae4a1e8bb1bba9))

## [1.0.1](https://github.com/elloloop/llmrouter/compare/v1.0.0...v1.0.1) (2026-09-24)


### Bug Fixes

* **azureopenai:** send structured output as response_format and the limit as max_completion_tokens ([#14](https://github.com/elloloop/llmrouter/issues/14)) ([acf9642](https://github.com/elloloop/llmrouter/commit/acf9642d94c7f313eac371ec22ab8a82e13d4aff))

## [1.0.0](https://github.com/elloloop/llmrouter/compare/v0.8.0...v1.0.0) (2026-05-17)


### Documentation

* add COMPATIBILITY.md — declare v1.0 API stability ([054fa38](https://github.com/elloloop/llmrouter/commit/054fa384453737bb4433622406d9bedf0bc0b009))

## [0.8.0](https://github.com/elloloop/llmrouter/compare/v0.7.0...v0.8.0) (2026-05-17)


### Features

* providers/vertexanthropic + providers/azureserverless ([cb04731](https://github.com/elloloop/llmrouter/commit/cb04731944af1b13f4c6047ee0d2c5c294f0ab87))
* **router:** magic model x platform resolution ([63dde6d](https://github.com/elloloop/llmrouter/commit/63dde6dafcf4572024a0ea4cbd5f19bc355cc895))


### Bug Fixes

* **azureanthropic:** drop unused fmt import + lint issues ([a238f58](https://github.com/elloloop/llmrouter/commit/a238f58603ea1e307da1f11011d3b89fbccc28b1))
* **deepgram:** tolerate variant channel shapes (closes [#9](https://github.com/elloloop/llmrouter/issues/9)) ([dbfe592](https://github.com/elloloop/llmrouter/commit/dbfe592547aad412e44cb1ecabe2e6b1692d210e))

## [0.7.0](https://github.com/elloloop/llmrouter/compare/v0.6.0...v0.7.0) (2026-05-16)


### Features

* **azureanthropic:** Claude on Azure AI Foundry ([0b90b4a](https://github.com/elloloop/llmrouter/commit/0b90b4afd881b92eda14743d2e19da9c5ab08af4))

## [0.6.0](https://github.com/elloloop/llmrouter/compare/v0.5.0...v0.6.0) (2026-05-16)


### ⚠ BREAKING CHANGES

* forward non-transcript STT events; add Type + SpeechFinal

### Features

* forward non-transcript STT events; add Type + SpeechFinal ([7fc0b30](https://github.com/elloloop/llmrouter/commit/7fc0b307bc2a8627e12a8fa075949c02652c8427))

## [0.5.0](https://github.com/elloloop/llmrouter/compare/v0.4.0...v0.5.0) (2026-05-16)


### Features

* **cohere,voyage,together:** Rerank for RAG retrieval refinement ([e0a0e81](https://github.com/elloloop/llmrouter/commit/e0a0e818aae2e0c552bf7e8fee6a11f6f25487d7))
* **fireworks,deepseek:** embeddings via OpenAI-compatible delegation ([eba469b](https://github.com/elloloop/llmrouter/commit/eba469bd0b3078d5b9f2d438d16bd5dcbe0d06f4))
* foundation for v0.5 — Reranker, ResponseSchema, Realtime tool use ([e4833ba](https://github.com/elloloop/llmrouter/commit/e4833baf2c7ec95a754f907c857439830b89a10d))
* **geminilive:** Gemini Live — bidirectional WS for low-latency voice agents ([eea620a](https://github.com/elloloop/llmrouter/commit/eea620ab7a738d1e05fdfdb438b0c55682ca3dfd))
* **openai,anthropic,vertex:** structured outputs via ChatRequest.ResponseSchema ([065433d](https://github.com/elloloop/llmrouter/commit/065433df17544cb7d1d89c0f637d960df5dfcc70))

## [0.4.0](https://github.com/elloloop/llmrouter/compare/v0.3.0...v0.4.0) (2026-05-16)


### Features

* **anthropic:** NewRecommendedEmbedder — Voyage AI shim for Claude users ([7b3519b](https://github.com/elloloop/llmrouter/commit/7b3519bedadba457cbbedecde85e16cd793b08d2))
* **cartesia:** SpeakRealtime — WebSocket TTS with multi-turn context ([e087263](https://github.com/elloloop/llmrouter/commit/e087263f83099ed48784d55e0ed135696959d170))
* **deepgram:** WebSocket streaming STT via wss://api.deepgram.com/v1/listen ([3ef9c6d](https://github.com/elloloop/llmrouter/commit/3ef9c6db80e5558f61585a14ed532a918acdf9c5))
* **elevenlabs:** SpeakRealtime — WebSocket TTS via /stream-input ([1928f78](https://github.com/elloloop/llmrouter/commit/1928f789fd30cbd59dd7e91edaf8ed3abaf32f29))
* **openairealtime:** OpenAI Realtime API (gpt-4o-realtime, WebSocket) ([425b42a](https://github.com/elloloop/llmrouter/commit/425b42a7b2c3d72d294d7fc22574cbad88f4f102))
* typed tool-result message (Message.ToolCallID + ToolResultMessage helper) ([0594af0](https://github.com/elloloop/llmrouter/commit/0594af0d1cd9d7389bf4657e34e13908057db7aa))


### Bug Fixes

* drop unused struct fields flagged by staticcheck ([331c0eb](https://github.com/elloloop/llmrouter/commit/331c0eb0dd0b4e589ae42e5b8e732cd0f9e11e2f))

## [0.3.0](https://github.com/elloloop/llmrouter/compare/v0.2.0...v0.3.0) (2026-05-15)


### Features

* add Speaker, Transcriber, Embedder interfaces + root types ([a8482c3](https://github.com/elloloop/llmrouter/commit/a8482c3b0aeeaf44745df39588b4e878a27b271c))
* **bedrock:** embeddings via InvokeModel for Titan + Cohere ([de3ad80](https://github.com/elloloop/llmrouter/commit/de3ad80dee568f2db5cb132c8598a291ca38a05a))
* **cartesia:** TTS (Speaker) for real-time voice agents ([10d7301](https://github.com/elloloop/llmrouter/commit/10d73010d5412b843d9baf3c96395af15100b560))
* **cohere,mistral,together:** embeddings ([e28ba12](https://github.com/elloloop/llmrouter/commit/e28ba121c5c675ecc4a20e6263acd22370cf80d3))
* **deepgram:** STT via Nova-3 (Transcriber) ([db17bed](https://github.com/elloloop/llmrouter/commit/db17bedd790329a3d23a4f9d20c0828aa3cc1185))
* **elevenlabs:** TTS (Speaker) + STT (Transcriber) ([91ebbf7](https://github.com/elloloop/llmrouter/commit/91ebbf7669f44aef3a09f798813f5097c2e26e32))
* **gemini,vertex:** audio (TTS+STT) + embeddings ([1228a66](https://github.com/elloloop/llmrouter/commit/1228a660fd283b2fee4de14a5eb313afea1b3e47))
* **groq:** Whisper STT via OpenAI-compatible audio endpoint ([0881281](https://github.com/elloloop/llmrouter/commit/08812817c142d1a7f9868a5e4eb3cfbf4c1620d3))
* **openai,azureopenai:** audio (TTS+STT) + embeddings ([2af970e](https://github.com/elloloop/llmrouter/commit/2af970e8e8188decec5ff4f16ea22db82a3323ad))
* **voyage:** Voyage AI embeddings (Embedder) ([a4a3f6a](https://github.com/elloloop/llmrouter/commit/a4a3f6a0ddeded4fad13dac0f6a14390531a0573))

## [0.2.0](https://github.com/elloloop/llmrouter/compare/v0.1.1...v0.2.0) (2026-05-15)


### Features

* **azureopenai:** Azure OpenAI Service provider ([91bd56d](https://github.com/elloloop/llmrouter/commit/91bd56d38942de098da332d98a4bf8bf1f178609))
* **bedrock:** AWS Bedrock provider via Converse Stream API ([ce26369](https://github.com/elloloop/llmrouter/commit/ce2636937336e44f8c89c255c233def87f88f538))
* **cohere:** Cohere v2 Chat provider ([4fbe4b0](https://github.com/elloloop/llmrouter/commit/4fbe4b0968e1f3fcbaca4919667efe81e6032811))
* **gemini:** Google AI Studio Gemini provider (HTTP, no SDK) ([f6a8a02](https://github.com/elloloop/llmrouter/commit/f6a8a022472850b302be48e2eb73ec168818295a))
* **mistral:** Mistral AI chat provider ([8db32aa](https://github.com/elloloop/llmrouter/commit/8db32aafd1c61422495a3013c5f8c4e120d87dc4))
* **openrouter:** OpenRouter provider with attribution headers ([1fbca4b](https://github.com/elloloop/llmrouter/commit/1fbca4bf50895f1a8d660fbc477f61d9f97efcb7))
* **providers:** thin OpenAI-compatible helpers for 7 vendors ([3917dec](https://github.com/elloloop/llmrouter/commit/3917dec46b070e107a5b2a103725fd9d19ff3b63))
* tool use, thinking output, prompt caching, multimodal helpers ([488f4b1](https://github.com/elloloop/llmrouter/commit/488f4b1e0d5c0cca15bc1f4c083af5005f44cde1))
* **vertex:** Google Vertex AI Gemini provider ([18d0711](https://github.com/elloloop/llmrouter/commit/18d07114b878c5d29d2cf33375f11fed9a568945))


### Bug Fixes

* **vertex:** skip TestNew_Succeeds when ADC unavailable ([5e3068e](https://github.com/elloloop/llmrouter/commit/5e3068e4404856660a2d29e5cf9bfe7c5757fd8a))
