# Ayaka reference (for agents)

What the server and the commands do, as the code does it. **Not stated here means unknown, not unsupported**: check
the code or ask before assuming either way.

## Endpoints

`ayaka serve` (the `serve` extra) listens on `127.0.0.1:8000` by default.

| Method and path | Protocol | Notes |
| --- | --- | --- |
| `GET /health` | | `{"status": "ready"}` with 200; `starting`, `draining`, `stalled` or `dead` with 503. `stalled`: the engine has had work and no progress for `--stall-timeout` seconds (60); it goes back to `ready` once a step finishes, and the server keeps serving meanwhile. No key needed. |
| `GET /metrics` | Prometheus text | counters, gauges and histograms; no per-request labels. `ayaka_engine_progress_age_seconds` is the seconds since the engine last made progress while it had work (0 when idle); memory & host-tier metrics expose `ayaka_engine_preemptions_total`, `ayaka_engine_kv_pressure_level`, `ayaka_engine_oom_recoveries_total`, `ayaka_kv_host_stored_blocks`, `ayaka_kv_host_offloads_total`, and `ayaka_kv_host_promotions_total` |
| `GET /v1/models` | OpenAI | each served name with `max_model_len`, `max_context_tokens` (what one request can hold on this machine), `prefix_cache` and, when detected from the chat template, `suggested_tool_call_parser` |
| `POST /v1/chat/completions` | OpenAI Chat Completions | streaming, tools, `n`, logprobs, `response_format` |
| `POST /v1/completions` | OpenAI Completions | streaming; several prompts, `echo` and `best_of`; 16 tokens without `max_tokens`; `suffix` and structured output are refused; `prompt_logprobs` (not with streaming); the text is what the model wrote, reasoning markers included |
| `POST /v1/responses` | OpenAI Responses | stateful via `previous_response_id` and `store` (bounded in-memory LRU/TTL by default, opt-in `--session-dir` on disk); `GET` and `DELETE /v1/responses/{response_id}` inspect or remove stored responses; `conversation` is refused; `n` must be 1 |
| `POST /v1/messages` | Anthropic Messages | streaming, tools, `system` messages inside `messages`; `n` must be 1 |
| `POST /v1/messages/count_tokens` | Anthropic | the prompt length of a Messages request |
| `POST /tokenize` | vLLM's shape | `prompt` or chat `messages` to `{count, max_model_len, tokens}`; `token_strs` with `return_token_strs` |
| `POST /detokenize` | vLLM's shape | `tokens` to `{prompt}` |
| `POST /generate` | Ayaka | token ids (`prompt_token_ids`) or text (`prompt`) in; the text and `token_ids` of every sequence out, nothing parsed out of the text; streaming, `n`, `logprobs`, `prompt_logprobs` |

With `--api-key` or `--api-key-file`, every path but `/health` needs `Authorization: Bearer KEY` or `x-api-key: KEY`.

## Streaming: the last events

| Protocol | The stream ends with |
| --- | --- |
| Chat Completions, Completions | a chunk with `finish_reason`, then `data: [DONE]` (a usage chunk before it with `stream_options.include_usage`) |
| `/generate` | a frame with each sequence's `finish_reason` and the `usage`, then `data: [DONE]` |
| Responses | `event: response.completed`, or `response.incomplete` when `max_output_tokens` cut it |
| Messages | `event: message_stop` |

`ayaka connect TOOL --check` checks these on a running server, in the tool's protocol.

Usage and the prefix cache: Chat Completions, Completions and Responses report the prompt tokens read from the
prefix cache as `cached_tokens`; Responses also reports the prompt tokens this request registered in it as
`cache_write_tokens`. Messages splits the prompt three ways that add up to it: `cache_read_input_tokens` (read
from the cache), `cache_creation_input_tokens` (computed and registered, whole cache blocks only) and
`input_tokens` (the rest). A streamed Messages answer reports `input_tokens` alone in `message_start` and the whole
usage, cumulatively, in `message_delta`, so the SDK's final message has the same usage as an unstreamed answer.

## Errors

| Cause | Status | Notes |
| --- | --- | --- |
| an invalid field | 400 | names the field |
| a feature this server does not have | 400 | names the feature |
| a prompt that leaves no room in the model's context for one output token | 400 | code `context_length_exceeded`; the message gives the prompt tokens, the requested output tokens and the model's limit, and starts with `the prompt is too long` |
| a prompt that needs more KV than one request can get | 400 | |
| no key or a wrong key | 401 | |
| too many requests waiting | 429 | `Retry-After` |
| with `--slo-admission`: the first token is predicted to be late because of the requests ahead, or a request of negative priority meets a full KV cache | 429 | `Retry-After`, 1 to 30 seconds from the prediction |
| a request that timed out | 408 | |
| a preempted request waited past `preemption_timeout` | 408 | code `preempted_timeout`; retryable |
| step-level device out-of-memory could not shrink further | 503 | code `out_of_memory`, `Retry-After`; retryable |
| not ready, draining, or the engine stopped | 503 | `Retry-After`; no internal detail, the request id only |
| anything else | 500 | logged with its traceback |

Shapes: OpenAI endpoints answer `{"error": {"message", "type", "param", "code"}}`; Anthropic endpoints answer
`{"type": "error", "error": {"type", "message"}, "request_id"}` with the same id in a `request-id` header. A
Responses stream that fails ends with `response.failed`, whose `error.code` is `context_length_exceeded`,
`rate_limit_exceeded`, `invalid_prompt` or `server_error`. Every code comes from one fixed table; a failure with no
row in it is answered as `internal_error`. A request that asks for more output than its context leaves is not an
error: `max_tokens` is capped to the room. Unknown request fields are ignored (with a debug log line naming
them); a known field that would change the answer and is not available is refused with 400.

## Request fields

Every top-level field of each endpoint has one rule: **read** (used; a value the server cannot serve is refused
with the reason given), **hint** (accepted, does not change the answer, logged at debug), **ignore** (accepted,
unused), **refuse** (400 `unsupported_feature`) or **invalid** (400 `invalid_request`). A field with no rule is
ignored with a debug log line. The tables below are generated from the table the server applies
(`ayaka.entrypoints.wire.policy`); the fields inside a top-level field are checked by each protocol's reader.

<!-- wire-policy:begin (generated by tools/generate_wire_reference.py) -->

`POST /v1/chat/completions`

| Field | Rule | Why |
| --- | --- | --- |
| `messages` | read | the conversation |
| `model` | read | the model the request is for; another name is 404 |
| `stream` | read | answer with server-sent events |
| `stream_options` | read | include_usage adds a usage chunk at the end |
| `n` | read | sampling |
| `temperature` | read | sampling |
| `top_p` | read | sampling |
| `stop` | read | sampling |
| `logprobs` | read | sampling |
| `top_k` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `min_p` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `presence_penalty` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `frequency_penalty` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `repetition_penalty` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `seed` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `stop_token_ids` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `logit_bias` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `min_tokens` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `ignore_eos` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `include_stop_str_in_output` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `allowed_token_ids` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `priority` | read | higher first: orders the queue under --scheduling-policy priority, and the lowest priority is preempted first under any policy |
| `ttft_slo_ms` | read | milliseconds to the first token the caller aims for: orders the queue under --scheduling-policy slo_slack, and with --slo-admission the request is answered 429 when the work ahead of it is predicted to make it late; missing it ends nothing |
| `tbt_slo_ms` | read | milliseconds between generated tokens the caller aims for: with --step-composer mixed_budget, steps are kept that short while the request decodes; missing it ends nothing |
| `timeout_s` | read | seconds after which the request ends with a timeout, whether it was queued or running |
| `prompt_logprobs` | read | alternatives per prompt token (0 to 20): adds prompt_logprobs to the answer and skips the prefix cache; refused with stream |
| `max_tokens` | read | capped by the room the prompt leaves |
| `max_completion_tokens` | read | the output limit; wins over max_tokens |
| `top_logprobs` | read | alternatives per token, with logprobs |
| `tools` | read | function tools; a call needs --tool-call-parser |
| `tool_choice` | read | function tools; a call needs --tool-call-parser |
| `parallel_tool_calls` | read | function tools; a call needs --tool-call-parser |
| `response_format` | read | structured answer format: text, json_object, json_schema, regex, choice, grammar, or structural_tag |
| `guided_regex` | read | structured output constraints (regex, choice, grammar, structural tag) |
| `guided_choice` | read | structured output constraints (regex, choice, grammar, structural tag) |
| `guided_grammar` | read | structured output constraints (regex, choice, grammar, structural tag) |
| `structural_tag` | read | structured output constraints (regex, choice, grammar, structural tag) |
| `modalities` | read | only text output is available |
| `reasoning_effort` | read | request-scoped thinking: none disables it, minimal..max sets effort and, with --reasoning-parser, a reasoning token budget |
| `chat_template_kwargs` | read | extra keyword arguments passed to the model's chat template |
| `continue_final_message` | read | continue the trailing assistant message instead of opening a new turn |
| `prediction` | read | predicted output hint for speculative decoding |
| `user` | ignore | accounting and storage fields; nothing is stored |
| `metadata` | ignore | accounting and storage fields; nothing is stored |
| `store` | ignore | accounting and storage fields; nothing is stored |
| `service_tier` | ignore | accounting and storage fields; nothing is stored |
| `functions` | refuse | the deprecated function fields are not served; use tools |
| `function_call` | refuse | the deprecated function fields are not served; use tools |
| `audio` | refuse | not available on this server |
| `web_search_options` | refuse | not available on this server |

`POST /v1/completions`

| Field | Rule | Why |
| --- | --- | --- |
| `prompt` | read | a string, an array of token ids, or an array of up to 2048 of either; the choices of prompt p start at index p * n |
| `model` | read | the model the request is for; another name is 404 |
| `stream` | read | answer with server-sent events |
| `stream_options` | read | include_usage adds a usage chunk at the end |
| `n` | read | sampling |
| `temperature` | read | sampling |
| `top_p` | read | sampling |
| `stop` | read | sampling |
| `logprobs` | read | sampling |
| `top_k` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `min_p` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `presence_penalty` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `frequency_penalty` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `repetition_penalty` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `seed` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `stop_token_ids` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `logit_bias` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `min_tokens` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `ignore_eos` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `include_stop_str_in_output` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `allowed_token_ids` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `priority` | read | higher first: orders the queue under --scheduling-policy priority, and the lowest priority is preempted first under any policy |
| `ttft_slo_ms` | read | milliseconds to the first token the caller aims for: orders the queue under --scheduling-policy slo_slack, and with --slo-admission the request is answered 429 when the work ahead of it is predicted to make it late; missing it ends nothing |
| `tbt_slo_ms` | read | milliseconds between generated tokens the caller aims for: with --step-composer mixed_budget, steps are kept that short while the request decodes; missing it ends nothing |
| `timeout_s` | read | seconds after which the request ends with a timeout, whether it was queued or running |
| `prompt_logprobs` | read | alternatives per prompt token (0 to 20): adds prompt_logprobs to the answer and skips the prefix cache; refused with stream |
| `max_tokens` | read | the output limit (default: 16), capped by the room the prompt leaves; 0 returns no generated text, to score a prompt with echo and logprobs |
| `echo` | read | start each choice with its prompt; with logprobs the prompt's tokens are covered too, which skips the prefix cache and is refused with stream |
| `best_of` | read | candidates drawn per prompt (at least n), of which the n with the highest mean logprob are returned; above n it is refused with stream |
| `user` | ignore | accounting and storage fields; nothing is stored |
| `metadata` | ignore | accounting and storage fields; nothing is stored |
| `store` | ignore | accounting and storage fields; nothing is stored |
| `service_tier` | ignore | accounting and storage fields; nothing is stored |
| `suffix` | refuse | fill-in-the-middle is not available |
| `response_format` | refuse | structured output is not available here; use /v1/chat/completions |
| `guided_regex` | refuse | structured output is not available here; use /v1/chat/completions |
| `guided_choice` | refuse | structured output is not available here; use /v1/chat/completions |
| `guided_grammar` | refuse | structured output is not available here; use /v1/chat/completions |
| `structural_tag` | refuse | structured output is not available here; use /v1/chat/completions |

`POST /v1/responses`

| Field | Rule | Why |
| --- | --- | --- |
| `model` | read | the model the request is for; another name is 404 |
| `input` | read | the conversation and the system prompt |
| `instructions` | read | the conversation and the system prompt |
| `tools` | read | function tools; a call needs --tool-call-parser |
| `tool_choice` | read | function tools; a call needs --tool-call-parser |
| `parallel_tool_calls` | read | function tools; a call needs --tool-call-parser |
| `max_output_tokens` | read | capped by the room the prompt leaves |
| `temperature` | read | sampling |
| `top_p` | read | sampling |
| `stop` | read | sampling |
| `top_k` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `min_p` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `presence_penalty` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `frequency_penalty` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `repetition_penalty` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `seed` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `stop_token_ids` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `logit_bias` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `min_tokens` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `ignore_eos` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `include_stop_str_in_output` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `allowed_token_ids` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `priority` | read | higher first: orders the queue under --scheduling-policy priority, and the lowest priority is preempted first under any policy |
| `ttft_slo_ms` | read | milliseconds to the first token the caller aims for: orders the queue under --scheduling-policy slo_slack, and with --slo-admission the request is answered 429 when the work ahead of it is predicted to make it late; missing it ends nothing |
| `tbt_slo_ms` | read | milliseconds between generated tokens the caller aims for: with --step-composer mixed_budget, steps are kept that short while the request decodes; missing it ends nothing |
| `timeout_s` | read | seconds after which the request ends with a timeout, whether it was queued or running |
| `top_logprobs` | read | alternatives per token; adds token logprobs to every output_text part |
| `include` | read | message.output_text.logprobs adds token logprobs; other values have no effect |
| `stream` | read | answer with server-sent events |
| `text` | read | text.format: json_object or json_schema, enforced |
| `truncation` | read | disabled (default) or auto to drop oldest turns to fit context |
| `n` | read | one answer per request; 1 only |
| `store` | read | retain response in the session store for previous_response_id (false by default for standalone requests) |
| `previous_response_id` | read | continue a stored response without resending prior conversation turns |
| `metadata` | read | echoed in the response object |
| `reasoning` | read | reasoning.effort or reasoning.enabled controls request-scoped thinking; effort sets a reasoning token budget with --reasoning-parser |
| `stream_options` | ignore | accounting, caching and output-selection fields with no effect here |
| `user` | ignore | accounting, caching and output-selection fields with no effect here |
| `prompt_cache_key` | ignore | accounting, caching and output-selection fields with no effect here |
| `safety_identifier` | ignore | accounting, caching and output-selection fields with no effect here |
| `service_tier` | ignore | accounting, caching and output-selection fields with no effect here |
| `client_metadata` | ignore | accounting, caching and output-selection fields with no effect here |
| `background` | refuse | not available on this server |
| `prompt` | refuse | not available on this server |
| `max_tool_calls` | refuse | not available on this server |
| `conversation` | invalid | named conversation objects are not supported; use previous_response_id |

`POST /v1/messages`

| Field | Rule | Why |
| --- | --- | --- |
| `model` | read | the model the request is for; another name is 404 |
| `messages` | read | the conversation and the system prompt |
| `system` | read | the conversation and the system prompt |
| `tools` | read | client tools; a call needs --tool-call-parser |
| `tool_choice` | read | client tools; a call needs --tool-call-parser |
| `thinking` | read | type disabled, enabled, or adaptive controls request-scoped thinking; budget_tokens caps the reasoning when --reasoning-parser is set |
| `n` | read | one answer per request; 1 only |
| `max_tokens` | read | required; capped by the room the prompt leaves |
| `stop_sequences` | read | sampling |
| `temperature` | read | sampling |
| `top_p` | read | sampling |
| `top_k` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `min_p` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `presence_penalty` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `frequency_penalty` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `repetition_penalty` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `seed` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `stop_token_ids` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `logit_bias` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `min_tokens` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `ignore_eos` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `include_stop_str_in_output` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `allowed_token_ids` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `priority` | read | higher first: orders the queue under --scheduling-policy priority, and the lowest priority is preempted first under any policy |
| `ttft_slo_ms` | read | milliseconds to the first token the caller aims for: orders the queue under --scheduling-policy slo_slack, and with --slo-admission the request is answered 429 when the work ahead of it is predicted to make it late; missing it ends nothing |
| `tbt_slo_ms` | read | milliseconds between generated tokens the caller aims for: with --step-composer mixed_budget, steps are kept that short while the request decodes; missing it ends nothing |
| `timeout_s` | read | seconds after which the request ends with a timeout, whether it was queued or running |
| `stream` | read | answer with server-sent events |
| `output_format` | read | json_schema output, enforced |
| `output_config` | read | json_schema output, enforced |
| `metadata` | ignore | accounting fields; the prefix cache works without cache_control |
| `service_tier` | ignore | accounting fields; the prefix cache works without cache_control |
| `cache_control` | ignore | accounting fields; the prefix cache works without cache_control |
| `context_management` | ignore | server-side context editing is not available; the prompt is used as sent |
| `container` | refuse | not available on this server |
| `mcp_servers` | refuse | not available on this server |

`POST /v1/messages/count_tokens`

| Field | Rule | Why |
| --- | --- | --- |
| `model` | read | the model the request is for; another name is 404 |
| `messages` | read | the conversation and the system prompt |
| `system` | read | the conversation and the system prompt |
| `tools` | read | client tools; a call needs --tool-call-parser |
| `tool_choice` | read | client tools; a call needs --tool-call-parser |
| `thinking` | read | type disabled, enabled, or adaptive controls request-scoped thinking; budget_tokens caps the reasoning when --reasoning-parser is set |
| `n` | read | one answer per request; 1 only |
| `max_tokens` | ignore | counting reads only the prompt |
| `stop_sequences` | ignore | counting reads only the prompt |
| `temperature` | ignore | counting reads only the prompt |
| `top_p` | ignore | counting reads only the prompt |
| `top_k` | ignore | counting reads only the prompt |
| `min_p` | ignore | counting reads only the prompt |
| `presence_penalty` | ignore | counting reads only the prompt |
| `frequency_penalty` | ignore | counting reads only the prompt |
| `repetition_penalty` | ignore | counting reads only the prompt |
| `seed` | ignore | counting reads only the prompt |
| `stop_token_ids` | ignore | counting reads only the prompt |
| `logit_bias` | ignore | counting reads only the prompt |
| `min_tokens` | ignore | counting reads only the prompt |
| `ignore_eos` | ignore | counting reads only the prompt |
| `include_stop_str_in_output` | ignore | counting reads only the prompt |
| `allowed_token_ids` | ignore | counting reads only the prompt |
| `priority` | ignore | counting reads only the prompt |
| `ttft_slo_ms` | ignore | counting reads only the prompt |
| `tbt_slo_ms` | ignore | counting reads only the prompt |
| `timeout_s` | ignore | counting reads only the prompt |
| `stream` | ignore | counting reads only the prompt |
| `output_format` | ignore | counting reads only the prompt |
| `output_config` | ignore | counting reads only the prompt |
| `metadata` | ignore | accounting fields; the prefix cache works without cache_control |
| `service_tier` | ignore | accounting fields; the prefix cache works without cache_control |
| `cache_control` | ignore | accounting fields; the prefix cache works without cache_control |
| `context_management` | ignore | server-side context editing is not available; the prompt is used as sent |
| `container` | refuse | not available on this server |
| `mcp_servers` | refuse | not available on this server |

`POST /tokenize`

| Field | Rule | Why |
| --- | --- | --- |
| `model` | read | the model the request is for; another name is 404 |
| `prompt` | read | text to tokenize; give it or messages |
| `add_special_tokens` | read | BOS/EOS around prompt (true) |
| `messages` | read | a Chat Completions conversation, rendered as a chat request would be |
| `tools` | read | a Chat Completions conversation, rendered as a chat request would be |
| `tool_choice` | read | a Chat Completions conversation, rendered as a chat request would be |
| `chat_template_kwargs` | read | a Chat Completions conversation, rendered as a chat request would be |
| `continue_final_message` | read | a Chat Completions conversation, rendered as a chat request would be |
| `return_token_strs` | read | also answer each token's string |

`POST /detokenize`

| Field | Rule | Why |
| --- | --- | --- |
| `model` | read | the model the request is for; another name is 404 |
| `tokens` | read | token ids to turn into text |

`POST /generate`

| Field | Rule | Why |
| --- | --- | --- |
| `model` | read | the model the request is for; another name is 404 |
| `prompt_token_ids` | read | token ids of the prompt; give them or prompt |
| `prompt` | read | text of the prompt, tokenized as a Completions prompt |
| `max_tokens` | read | the output limit (default: what the context leaves) |
| `stream` | read | answer with server-sent events |
| `n` | read | sampling |
| `temperature` | read | sampling |
| `top_p` | read | sampling |
| `stop` | read | sampling |
| `logprobs` | read | alternatives per output token (0 to 20) |
| `prompt_logprobs` | read | alternatives per prompt token (0 to 20); skips the prefix cache |
| `top_k` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `min_p` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `presence_penalty` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `frequency_penalty` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `repetition_penalty` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `seed` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `stop_token_ids` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `logit_bias` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `min_tokens` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `ignore_eos` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `include_stop_str_in_output` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `allowed_token_ids` | read | sampling, read by every generation endpoint (send it in extra_body) |
| `priority` | read | higher first: orders the queue under --scheduling-policy priority, and the lowest priority is preempted first under any policy |
| `ttft_slo_ms` | read | milliseconds to the first token the caller aims for: orders the queue under --scheduling-policy slo_slack, and with --slo-admission the request is answered 429 when the work ahead of it is predicted to make it late; missing it ends nothing |
| `tbt_slo_ms` | read | milliseconds between generated tokens the caller aims for: with --step-composer mixed_budget, steps are kept that short while the request decodes; missing it ends nothing |
| `timeout_s` | read | seconds after which the request ends with a timeout, whether it was queued or running |

<!-- wire-policy:end -->

## Tool calls and structured output

- Tool calls need `--tool-call-parser` (`hermes`, `llama3_json`, `inkling`). Reasoning blocks need
  `--reasoning-parser` (`think`, `deepseek_r1`, `inkling`). With `think` the block counts only when it is the first thing
  the model writes; a `<think>` after answer text is text. With `deepseek_r1` the prompt opened the block.
  A grammar starts where the parser starts reading: after the block, or at once when the model does not open one.
- `llama3_json` reads the Llama 3.x layout: a bare JSON object `{"name": ..., "parameters": {...}}` at the start of
  the answer, and more calls separated by `;`. A string `function` next to `"type": "function"` counts as the name,
  because Llama-3.2-1B writes that when the tools are shown wrapped that way. With no marker to wait for, a forced
  call (`tool_choice`) is constrained from the first token of the answer. With the `structured` extra, an optional
  call is constrained from the `{` that opens the answer (blank and special tokens such as `<|python_tag|>` before
  it are skipped), and its arguments follow each tool's schema even when the request is not strict; an answer
  that starts with anything else stays free text. A tool schema the grammar cannot build leaves a non-strict
  request unconstrained, and fails a strict one. Checked against recorded answers of Llama-3.2-1B-Instruct
  (`tests/entrypoints/parsers/fixtures/`), and with Llama-3.1-8B-Instruct driving Claude Code, Codex and OpenCode.
- `inkling` (both options) reads Inkling 2, which writes reasoning, answer and calls as separate messages between
  special tokens. The server keeps special tokens in the text of these requests and takes them out of what it returns.
  The two options go together: `inkling` next to another format is refused. A JSON answer is constrained from the
  token that starts the answer message, after any reasoning. A forced call (`tool_choice`) starts with the call, without
  reasoning before it.
- With the `structured` extra: JSON answers (`response_format`, `text.format`, `output_format`), forced tool calls
  (`tool_choice`) and strict arguments are enforced by a grammar; a request that offers tools gets its calls checked
  while the rest of the answer stays free. Without the extra, a request that needs a grammar is refused.
- `tool_choice: "none"` (OpenAI) and `{"type": "none"}` (Anthropic) keep the tools in the prompt, so a session that
  switches from `auto` to `none` reads the same prompt from the prefix cache; no call is parsed from the answer. With
  a parser whose opening marker is one token (`hermes`, as Qwen's `<tool_call>`), the answer ends at that token, with
  `finish_reason` `stop`, if the model starts a call anyway. With `llama3_json`, whose call has no marker, a call the
  model writes anyway is returned as text.

## Commands

| Command | What it does | Exit codes |
| --- | --- | --- |
| `ayaka run MODEL -p TEXT` | generate for one prompt, print the text | the common codes below |
| `ayaka serve MODEL` | the HTTP server above | the common codes below |
| `ayaka plan MODEL [--for TOOL]` | the memory plan, without loading weights | 0 fits, 5 does not fit (or one request cannot hold TOOL's prompt) |
| `ayaka info` | version, devices, backends, extras, directories | 0 |
| `ayaka doctor [--output text\|json]` | preflight checks for CUDA/NVML gap, pinned host RAM, nvcc, cache disk, startup profiles | 0 no failure, 1 a check failed |
| `ayaka config show` | the server settings and where each comes from | 0 |
| `ayaka connect TOOL [--write\|--check\|--observe]` | configure and check a coding tool | `--check`: 0 no step failed, 1 a step failed, 2 could not run |
| `ayaka bench MODEL` | measure prompt read, generation, first token, an agent session, sanity | 0 done, 1 the benchmark failed, 2 a sanity check failed (results written, marked invalid) |
| `ayaka replay SESSION --model MODEL` | replay a recorded `ayaka.session/1` JSONL trace, checking token parity, cache hits, and latencies | 0 all matched, 6 parity mismatch |

The common exit codes: 0 done; 1 an unexpected error (a bug; `-v` prints the traceback); 2 wrong arguments or a
wrong request; 3 the model or the tokenizer cannot be loaded; 4 something needed is not installed or available (torch,
a tokenizer package, a GPU); 5 the memory plan does not fit; 6 the engine failed while generating; 130 interrupted.
A problem the user can fix is one line, `ayaka: error: ...`, never a traceback.

Flags shared by `run`, `serve`, `plan`, `bench` and `replay`: `--device`, `--dtype`, `--backends`, `--cuda-graph`
(on by default with `--device cuda`; `--no-cuda-graph` runs every decode step eagerly), `--memory-ratio`,
`--kv-reserve-tokens`, `--no-prefix-cache`, `--revision`, `--tokenizer`, `--offline`, `--host-kv` (off by default),
`--ram-keep` (0.20), and `--host-kv-max-mb`. `--pruned-head` (off by default) builds a 4-bit index of the output head
and verifies in full only the vocabulary rows that can win. The tokens stay exact across eager steps, CUDA graphs, and
speculative verify windows for greedy, `top_k <= 64`, exact `min_p`, structured token bitmasks, and float or quantized
heads. It needs `--device cuda` and the native CUDA kernels, caches the index under `$AYAKA_CACHE_DIR/pruned_head`, and
automatically offloads an untied head to pinned Host-UVA RAM when weight offloading or `--weight-placement auto` is active.
`--share-prefix-reads` (off by default) lets 8 or more decoding requests that begin with the same cached blocks read them
together, which is faster for long prompts that many requests share. A request is then rounded differently than on its
own, so a greedy answer can change where two tokens are about equally likely. It needs the `cuda` backend and a raw or
FP8 KV cache.
`serve` and `bench` also take `--record DIR` (token ids of every request, owner-only). `ayaka COMMAND --help` lists
every flag with its default.

## Coding tools

`ayaka connect` knows `claude-code` (Anthropic Messages), `codex` (OpenAI Responses) and `opencode` (OpenAI Chat
Completions), each verified against one installed version (in the record's `verified` field). Any other tool gets the
generic OpenAI and Anthropic settings. OpenCode's file layout depends on its major version: 1.x (what
`npm i -g opencode-ai` installs) reads `provider`, 2.x reads `providers`; `ayaka connect opencode` writes the layout
of the installed `opencode --version`, and the 1.x layout when OpenCode is not installed. Each record carries the tool's measured fixed prompt in tokens, with the
version and tokenizer that measured it; `--check` step 7 and `ayaka plan --for` compare it with the context one
request can hold.
