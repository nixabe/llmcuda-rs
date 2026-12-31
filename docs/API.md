# HTTP API

`llmcuda-rs` serves four generation endpoints in three request dialects, all
backed by one engine and one shared prefix cache:

| Endpoint | Dialect | Streaming |
| --- | --- | --- |
| `POST /v1/completions` | OpenAI text completions | yes |
| `POST /v1/chat/completions` | OpenAI chat completions | yes |
| `POST /v1/responses` | OpenAI Responses | yes |
| `POST /v1/messages` | Anthropic Messages | yes |
| `POST /v1/messages/count_tokens` | Anthropic | — |
| `GET /v1/models`, `GET /v1/models/{id}` | both | — |
| `GET /v1/status` | this engine's own | — |
| `GET /health` | — | — |

`/health` is the only endpoint outside authentication, so a load balancer can
probe the server without holding a key.

## Authentication

Set a key with `--api-key`, or with the `LLMCUDA_API_KEY` environment
variable:

```sh
llmcuda --api-key sk-my-key
LLMCUDA_API_KEY=sk-my-key llmcuda
```

Callers may present it either way, on any endpoint:

```
Authorization: Bearer sk-my-key
x-api-key: sk-my-key
```

OpenAI clients send the first, Anthropic clients send the second, and a server
that speaks both dialects should not make the caller care which one it
guessed. `x-api-key` wins if both are present.

**With no key configured the server is open** — every caller is accepted. That
is what it did before a key could be set, and what `llama-server` does without
`--api-key`. The startup log says which mode it is in; if it says
`no API key configured — every caller is accepted`, do not put the port on a
network you do not control.

A request with a missing or wrong key gets `401` in the dialect its endpoint
speaks:

```jsonc
// OpenAI endpoints
{"error": {"message": "…", "type": "invalid_request_error",
           "param": null, "code": "invalid_api_key"}}

// /v1/messages
{"type": "error", "error": {"type": "authentication_error", "message": "…"}}
```

An error's `code` is `context_length_exceeded` where the request can never
fit this server, and `model_not_found` where `/v1/models/{id}` names another
model; Anthropic's clients know the first by a message that begins `prompt is
too long`. Both kinds are 4xx, because clients send a 5xx again as it is. A
full queue is a `503`.

Every response has its request's id in `x-request-id` (OpenAI's header) and
`request-id` (Anthropic's), and an error on `/v1/messages` has it as
`request_id` in its body. A path with no route, a wrong method and a body over
75 MB are answered with an error body too.

Ids — of requests, replies and tool calls — begin with a random part of the
process's own, so a conversation that outlives a restart holds no id twice.

Comparison is constant-time in the key's bytes. The key is not logged, and
`--help` does not print the environment variable's value.

## Streaming

Every generation endpoint takes `"stream": true` and answers with
`text/event-stream` in its own dialect's event shape.

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'authorization: Bearer sk-my-key' -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":256,"stream":true}'
```

- **OpenAI completions and chat completions** emit `data:` frames and close
  with `data: [DONE]`. Chat sends the role in the first chunk and the finish
  reason in the last. `{"stream_options": {"include_usage": true}}` adds one
  more chunk before `[DONE]`, with `usage` and an empty `choices`; the chunks
  before it then have `"usage": null`.
- **Anthropic messages** emit named events: `message_start`,
  `content_block_start`, `content_block_delta`, `content_block_stop`,
  `message_delta`, `message_stop`; `ping` while there is nothing to send, and
  `error` where the reply failed. `message_delta` has the whole usage.
- **Responses** emit named events with a monotonic `sequence_number`:
  `response.created`, `response.in_progress`, `response.output_item.added`,
  `response.content_part.added`, `response.output_text.delta` (or
  `response.reasoning_text.delta`), the matching `.done` events, and a last
  one carrying the response object: `response.completed`,
  `response.incomplete` where the reply was cut off by its limit, or
  `response.failed`, after an `error` event, with the items finished by then.
  Items are in the order the model
  wrote them, each with its own id, and the one a cut-off reply ended in has
  the status `incomplete`.

Failures that happen *before* the response begins — a malformed body, a
refused parameter, a saturated engine — are ordinary HTTP status codes.
Failures after that arrive as a terminal event in the stream, because the
status line has already been sent.

Closing the connection cancels the request and releases its KV capacity.

### Text arrives as fast as it decodes, not as fast as it tokenizes

Deltas are detokenized incrementally, so a multi-byte character split across
two tokens is held back until it is complete rather than emitted as a
replacement character. A chunk can therefore be empty of new text even though
a token was produced.

## Reasoning

Qwen3.6 is a reasoning model, and its generation prompt opens a `<think>`
block. That reasoning is reported separately from the answer rather than
concatenated into it:

| Endpoint | Where the reasoning goes |
| --- | --- |
| `/v1/chat/completions` | `message.reasoning_content`, streamed as `delta.reasoning_content` |
| `/v1/messages` | a `thinking` content block, streamed as `thinking_delta` |
| `/v1/responses` | a `reasoning` output item, streamed as `response.reasoning_text.delta` |
| `/v1/completions` | nowhere — a raw completion is not a chat turn and opens no think block |

Reasoning is on by default, matching the model's own template. A deployment
that never wants it can flip the default with `--no-reasoning`; a request that
names a mode still wins, either way.

Turn it off per request:

```jsonc
// chat completions — vLLM's spelling
{"chat_template_kwargs": {"enable_thinking": false}}
// messages
{"thinking": {"type": "disabled"}}
// responses
{"reasoning": {"effort": "none"}}
```

With reasoning off the prompt hands the model a closed, empty think block, so
it answers directly. That is the model template's own mechanism, not a filter
over its output.

A request can also name how hard to think, where the model's
template has levels for it (`qwen4exp`'s are `xhigh`, `high`, `low` and
`off`, and `high` when a request names none; Hy4.1-flash's are `high` and
`no_think`, and `high` when a request names none; NemoChonk's are `low`,
`high` and `max`, and `high` when a request names none):

```jsonc
{"reasoning_effort": "xhigh"}                           // OpenAI's field
{"chat_template_kwargs": {"reasoning_effort": "xhigh"}} // vLLM's spelling
{"reasoning": {"effort": "xhigh"}}                      // responses
{"output_config": {"effort": "xhigh"}}                  // messages
```

`none`, `minimal`, `off` or `no_think` is no thinking, and any other level is
thinking whatever `--no-reasoning` says, unless the request's
`enable_thinking` says otherwise. On `/v1/messages` a level says only how
hard: whether to think is `thinking`'s alone, `enabled` or `adaptive` against
`disabled`, and another `type` is a `400`. Its `budget_tokens` and `display`
have no effect. A level the template does not know — OpenAI's `medium`, say —
is rendered at the template's default, with a warning in the log, so a
client that sends OpenAI's levels to every model is not refused. A template
with no named levels ignores the field. Where a template's way of not
thinking is a level called `no_think`, every way of turning reasoning off
above, in every dialect, renders that level. There is no server-wide default
level.

The `thinking` blocks this server emits carry a `signature` that says it is
unverified. The real Anthropic API signs them so they can be verified when
replayed; there is nothing to verify here, and clients that round-trip a block
still need the field to be present and not empty.

A chat completion's replayed turns may hold their reasoning as
`reasoning_content` or as `reasoning`; the first is read where both are there.

## Stop sequences

`stop` (OpenAI) and `stop_sequences` (Anthropic) are honoured in the HTTP
layer: output is cut at the first match, the sequence itself is not returned,
and the engine request is cancelled immediately rather than left to run to
`max_tokens`. Text that could still turn out to be the beginning of a stop
sequence is held back, so a sequence is never missed by falling across a chunk
boundary.

OpenAI reports this as `finish_reason: "stop"`, which is also what an
end-of-turn token reports. Anthropic distinguishes them: `stop_reason:
"stop_sequence"` plus the `stop_sequence` that matched.

## Sampling

Every generation endpoint honours `temperature`, `top_p`, and `min_p` (the
llama.cpp/vLLM extension: keep only tokens at least `min_p` times as likely
as the most likely one); `top_k` is honoured on `/v1/messages` (where it is
Anthropic's own) and on both OpenAI completions shapes (where it is the same
kind of extension); `seed` is honoured on the OpenAI shapes that carry it.

- `temperature: 0` is **greedy argmax**, decided on the device — the path
  every request took before the server had a sampler, at the same cost.
- A request that says nothing gets `--temperature` (alias `--temp`),
  `--top-p`, and `--min-p`, which ship as `1.0`, `1.0`, and `0` — the
  dialect-documented defaults, i.e. plain temperature-1 sampling. An
  operator who wants the old always-greedy behaviour sets the temperature
  default to `0`; one who wants llama-server's flavour sets, say,
  `--temp 0.8 --top-p 0.95 --min-p 0.05`.
- Filters run in the sequence llama.cpp's default chain uses: `top_k`
  keeps the k most likely, `top_p` keeps the
  smallest set of the survivors whose cumulative probability reaches `p`,
  `min_p` drops survivors below `min_p` times the most likely token's
  probability, then temperature scales the surviving logits and the draw
  renormalizes over what is left. `top_k: 1`,
  `top_p: 0`, and `min_p: 1` all degenerate to greedy and are served as
  such.
- Equal `seed`s with equal parameters replay equal outputs. Without a seed,
  each request draws fresh entropy. RNG algorithms differ from llama.cpp,
  so equal seeds across the two engines do not promise identical text.
- `temperature` outside `[0, 2]`, and `top_p` or `min_p` outside `[0, 1]`,
  are refused with `400`.

A sampling request pays one logits-row copy to the host (~1 MB) plus an
`O(vocab)` host pass per generated token; greedy requests are untouched.
Speculative decoding stays exact under sampling — a draft is accepted only
when it equals the token the target model drew — it just accepts fewer
drafts as temperature rises.

Still *accepted and ignored*: `presence_penalty`, `frequency_penalty`,
`repetition_penalty` and `logit_bias`, with a warning in the log where one
would have done something. They do not change this server's output
distribution. The warning is the completions endpoints', whose fields these
are; so is a `top_k` of `-1` for no limit, as vLLM and llama.cpp read it.
Comparisons
against llama.cpp must leave these disabled; in particular, a caller's repetition
penalties do not currently suppress repetition here.

## Tool calling

For opt-in server-owned MCP discovery, execution, and the bounded Responses
loop, see [Server-side MCP](MCP.md). Ordinary requests continue returning calls
for the harness to execute.

For harness-owned sandbox execution, including AgentENV, see
[Sandbox tool calls](SANDBOX.md) and the `llmcuda_server::sandbox::Sandbox` trait.

All three chat dialects take tool definitions and return structured calls:

| Dialect | Definitions | Calls come back as |
| --- | --- | --- |
| `/v1/chat/completions` | `tools: [{type:"function", function:{name, description, parameters}}]` | `message.tool_calls`, finish reason `tool_calls`; streamed as one `delta.tool_calls` entry per call |
| `/v1/messages` | `tools: [{name, description, input_schema}]` | `tool_use` content blocks, stop reason `tool_use`; streamed as a `tool_use` block with one `input_json_delta` |
| `/v1/responses` | `tools: [{type:"function", name, description, parameters}]`, and `namespace` groups of them | `function_call` output items; streamed with `response.function_call_arguments.delta` / `.done` |

A `/v1/responses` tool may also be a **`namespace`** group —
`{type:"namespace", name, description, tools:[…]}` — which harnesses use to
keep a large tool surface from spending its whole prompt budget on schemas.
The group is flattened into its members, whose prompt names become
`group.member` so two namespaces may each hold a `search`. A served call
splits them back apart, because the wire format carries the namespace as its
own field beside the name rather than as a prefix on it:

```json
{ "type": "function_call", "name": "list_orders", "namespace": "crm",
  "call_id": "call_1", "arguments": "{}" }
```

**An unrecognized content part is skipped, not refused.** The parts a
provider invents are overwhelmingly its own artifacts — a redacted or signed
reasoning block, a trace of a search it ran — and failing the request over one
throws away a conversation this server could have served. `refusal` is read as
the assistant turn's text, since that is what it is.

The exception is content belonging to the *caller* rather than the provider:
`input_file` (but for an [uploaded](#files) image or video), `document`,
`input_audio`, `video` and their spellings are refused by name, and so is an image or video part that names nothing to look
at. A `document` whose source is `text` or `content` blocks of text is read,
as is a `search_result`: title, source and context go before the text. On
`/v1/messages` a `tool_use` block in a user message is refused as well. This server cannot read any of them, and skipping one means
answering about something it never saw — a wrong answer, where the 400 is
merely an unsupported one. A video is read only as a `video_url` or
`input_video` part, and only by a model that takes video
([Video input](#video-input)); any other refuses it.

**A `reasoning` input item is accepted and replayed.** Continuing a reasoning
conversation means handing the previous `output` back as `input`, reasoning
items included, so refusing them broke every agentic loop that replayed what
this server had just emitted. The text is read from the item's `content`
(`reasoning_text`) or its `summary` (`summary_text`) and folded into the
assistant turn rather than dropped — `Conversation::render` replays the
reasoning that came after the caller's last question, which is exactly a
tool-calling loop's, and is the chain the model needs to keep across the call.

Items recording work a provider did on the model's behalf — `web_search_call`,
`mcp_call`, anything ending `_call` — are skipped with a warning. This server
executed none of it and cannot replay a result it never produced, but the
turns around them are still a conversation. A `custom_tool_call` and its
output are not among them: the caller ran that tool, and both are replayed. An `item_reference` remains a 400:
it names content held server-side and this server stores nothing, so skipping
it would silently drop conversation rather than a trace.

**Hosted tools are dropped, not refused.** `web_search`, `file_search`,
`code_interpreter`, an `mcp` server, Anthropic's dated `web_search_*` — all
of these are executed by the provider, and there is no provider here. Failing the request over one used to take the caller's own function
tools down with it, so a harness offering `web_search` alongside six functions
got nothing served at all. They are now dropped and the rest are served, in
every dialect. The drop is not silent: a `warn!` names the types that went
missing and how many function tools were served instead, so a harness that
genuinely needed one can be diagnosed from the log rather than from a worse
answer. Anything unrecognized is dropped the same way, which keeps a tool type
invented next year from taking a working request down with it. A *malformed*
function tool — no name, an unrenderable name — is still a 400, because that
is the caller's bug rather than a missing capability.

Three kinds of tool that the caller runs itself are worth telling apart.
Anthropic's `bash_*` and `text_editor_*` are served, with the schemas this
server knows for them. Its `computer_*` is dropped, as no request says what
its schema is, and so are OpenAI's `custom` tools, whose calls are free text.

A member's `defer_loading` is accepted and ignored: it exists so a schema can
be fetched later by tool search, which this server does not implement. Every
schema is offered up front instead — it costs prompt tokens and leaves the
tool callable, which is the better failure.

Results go back in the dialect's own shape — the `tool` role with
`tool_call_id`, a `tool_result` content block, a `function_call_output`
item — and render into the model's template as `<tool_response>` blocks. A
result is content, not just text; one with `is_error` reaches the model under
a line that says the call failed. It may carry images as well (see
[Image input](#image-input)), which is how a tool that took a screenshot
hands one back.
`POST /v1/messages/count_tokens` accepts tools and prices the same prompt the
request itself would render.

The model emits calls in its template's XML form
(`<tool_call><function=name><parameter=key>…`); the server parses that back
out, typing each argument by its declared schema: a parameter that admits
only strings (or `null`) takes the text verbatim, everything else parses as
JSON where it can. These are llama.cpp's rules for this format, except that
one which admits a string beside something else, a number say, is always a
string there. A block that does not parse is returned as plain
text rather than dropped. Because a call only parses once its closing tag
arrives, streamed calls arrive as one complete delta each, not
token-by-token.

Hy4.1-flash's template writes its calls another way, every tag ending in
the same suffix:

```
<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>KEY</arg_key:opensource><arg_value:opensource>VALUE</arg_value:opensource></tool_call:opensource></tool_calls:opensource>
```

A server whose template renders a call in that shape, whatever the suffix,
parses and constrains it instead; the model's name is not asked. Values are
typed by the same rules. Three more things follow from such a template:

- Reasoning ends at its own closing tag alone. A call written inside it is
  reasoning, as llama.cpp and vLLM read it.
- Text, reasoning and tool results reach the template, and the reply reaches
  the client, with the whitespace they came with: the template trims
  nothing.
- The ids of calls and their results (`tool_call_id`, `tool_use_id`,
  `call_id`) are passed on, because the template puts the results in the
  order of the calls by them. They are left out for a turn where one is
  missing or a result holds an image, and its results stay in the order
  they were sent.

NemoChonk's template is Mistral's, and its calls hold one JSON object:

```
[TOOL_CALLS]NAME[ARGS]{"KEY": VALUE}
```

Reasoning, `[THINK]…[/THINK]`, and calls are told apart by those tokens, not
by their spelling in the text. The grammar holds a call to an offered name, its
declared parameters and each one's own type; what is inside an object or an
array has to be valid JSON and is not held to the schema. Such a template too
gets text and gives it with the whitespace it came with.

**Offering tools constrains decoding.** A request that carries `tools` gets a
grammar built from those tools' own schemas, and from the trigger onward the
model can only emit tokens that grammar admits: a tool name it was offered, a
parameter name the schema declares, no repeats, every required parameter
before `</function>`, and the closing `</tool_call>`. This is what llama.cpp's
server does for the same format — `grammar_type = "tool_calls"`, attached to
every request with tools — and it is not optional there either. (llama.cpp
picks that format from the template's own contents, not from the model name:
a template holding `<tool_call>`, `<function=` and `<parameter=` takes the
XML-parameter path, and Qwen3.6-35B-A3B's does.) Without it the
model invents: a `file_path` where the schema said `filePath` reaches the
client as a call the harness rejects, and a `</tool_call>` the model forgot
turns the whole call back into prose.

The grammar is *lazy*: nothing is masked until `<tool_call>` or a
`<function=…>` for an offered tool appears in the output, so ordinary prose
and reasoning cost nothing. For the tagged format above it is
`<tool_calls…>`, or a bare `<tool_call…>`, after the reasoning has ended.
While it is masking, a sequence picks its token on the host rather than from
the on-device argmax, at roughly 50 µs a step over Qwen3.6's 248K-token
vocabulary.

One thing is constrained less than llama.cpp constrains it: a parameter whose
schema is an object or an array is held to its surrounding markup but not
inside its own value, where llama.cpp runs the parameter's full schema through
`json_schema_to_grammar`. Scalars — strings, enums, booleans, numbers,
`null` — are constrained the same. In the tagged format the grammar takes
required parameters in any order, where llama.cpp's wants them first and in
the schema's order, and refuses to repeat an optional one, which llama.cpp's
allows.

`tool_choice` `"auto"` and `"none"` are honoured (`none` withholds the tools
from the prompt while still rendering tool history), and so is OpenAI's
`allowed_tools` in its `auto` mode, which offers the tools it lists and no
others. `"parallel_tool_calls": false`, or Anthropic's
`disable_parallel_tool_use`, ends a reply with its first call. Forcing a call —
`required`, `any`, or a named function — is refused with `400`: the grammar
above keeps a call *well-formed*, but nothing makes the model start one.

## Image input

With the server started with `--mmproj` (see [CLI.md](CLI.md#model-and-network)),
user messages and tool results may carry images in each dialect's own
spelling:

- **OpenAI chat**: `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`
- **Anthropic**: `{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "..."}}`
  (or a `"type": "url"` source, for any URL below)
- **Responses**: `{"type": "input_image", "image_url": "data:image/png;base64,..."}`

An image is inline, as a `data:` URI or base64; or it is an
[uploaded file](#files), `{"type": "input_image", "file_id": "file-image-..."}`;
or, on a server started with `--media-urls`, it is [behind a
URL](#media-by-url). PNG, JPEG,
and WebP decode; the container format is sniffed from the bytes, not from the
declared media type.

Images are only meaningful where the model's template has vision markup,
which is a user turn — so a user message, or a tool result, which renders
inside one. That covers a `tool_result` block's `content`, a `tool` role
message's own content, and a `function_call_output` whose `output` is a list
of content parts rather than a string. In a system or assistant message an
image is refused rather than dropped.

Each image renders into the prompt as the model's own markup at the position
of its content part (Qwen's is `<|vision_start|><|image_pad|><|vision_end|>`),
and occupies up to `--image-max-tokens` prompt tokens (default 1024) once
encoded — a 512×512 image costs 256. Two models end each line of an image with
a token of its own beside that bound: on `hy_v4_flash` a 512×512 image costs
272, and on `nemochonk`, whose cells are smaller, 28 pixels, 380, and one of
640×480 432. Those tokens count toward context and admission like any others,
and `/v1/messages/count_tokens` prices them by the size in their headers, without
decoding a pixel or running the encoder.

Without `--mmproj`, an image part is refused with a 400 that names the flag.
A model that takes video takes it [as a part of its own](#video-input).

A decision model (`clef`) takes images on `/v1/systemone` instead, as a
top-level `images` array of `data:` URLs:

```json
{"model": "clef-flash", "state": {"task": "Review the attached invoice."},
 "images": ["data:image/png;base64,..."],
 "questions": {"paid": {"type": "noul", "instructions": "Is the invoice paid?"}}}
```

They go where Cloudflare's `encode_record` puts them — after `STATE:`,
before the state, then a newline — and count toward `--decision-max-tokens`
and `usage.input_tokens`; the state is truncated to make room, the images
and schema never are. `videos` is refused, and so is `media_kwargs`
alongside images.

These images are sized as the reference's own processor sizes them, not as
chat images are: transformers' `smart_resize`, which grows anything under 64
tokens, then a stretch with PyTorch's antialiased bicubic, ported
bit-for-bit. The processor allows 16,384 tokens per image; this server stops
at `--image-max-tokens` (default 1024, at most 4096) and shrinks a larger
image to fit, so raise the flag to cover the images you send. JPEGs are
decoded by the `image` crate rather than PIL, so their pixels can differ
slightly. See [TESTING.md](TESTING.md#images-against-the-reference).

## Video input

`muse-glimmer` and `qwen4exp` on CUDA, started with `--mmproj`, also take video,
wherever a message may carry an image. `/v1/models` lists `video` among the
input modalities of a server that does. All chat endpoints read the same parts:

- **OpenAI chat**, as vLLM and llama.cpp have it:
  `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`
- **Responses**, as Meta's API has it:
  `{"type": "input_video", "video_url": "data:video/mp4;base64,..."}`
- llama.cpp's other form:
  `{"type": "input_video", "input_video": {"data": "data:video/mp4;base64,..."}}`

Instead of a `data:` URI each may hold the [URL](#media-by-url) of a clip, and
in place of its URL an `input_video` part may name an [uploaded
file](#files): `{"type": "input_video", "file_id": "file-video-..."}`.

| The clip is | It may hold |
| --- | --- |
| inside the request | 50 MB, and 75 MB the whole request in its base64 |
| uploaded, or behind a URL | 1 GiB |

The first two are one limit: a request has room for one clip of 50 MB, which is
67 MB of base64, and 8 MB of conversation. While such a request is read it is
in the server's memory two or three times over; an uploaded or fetched clip is
only ever on its disk.

The container is one that holds its own pictures — MP4, MOV, MKV, WebM, AVI,
MPEG, FLV, Ogg, WMV, GIF and a few more — and the codec whatever the server's
`ffmpeg` reads, whatever media type is declared. A playlist is none: it would
have the server open other files. Without `ffmpeg` and `ffprobe` on its `PATH`
a video is a 400. Two frames a second are looked at, at most 600 of a clip on
`muse-glimmer` and 768 on `qwen4exp`, and its sound is not. A minute at 720p is
some 15,700 prompt tokens on the first and 11,900 on the second.
[MODEL.md](MODEL.md) has how each takes the frames and what they cost:
[`muse-glimmer`](MODEL.md#images-and-video---mmproj),
[`qwen4exp`](MODEL.md#video).

## Files

`/v1/files` keeps an image or a clip on the server, to be named in as many
requests as need it instead of sent with each. It has the shape of Meta's and
OpenAI's, is behind the same API key as every other route, and is there on a
server that takes images.

```sh
curl localhost:8000/v1/files -F purpose=user_data -F file=@clip.mp4
```

```json
{"id": "file-video-5f0c...", "object": "file", "bytes": 2317045,
 "created_at": 1798713600, "filename": "clip.mp4", "purpose": "user_data",
 "status": "uploaded"}
```

| Request | Answer |
| --- | --- |
| `POST /v1/files` | multipart, with `purpose` (`user_data`, or OpenAI's `vision`) and `file`; the file's object |
| `GET /v1/files` | the files, newest first; `limit`, `after`, `order` and `purpose` as in OpenAI's |
| `GET /v1/files/{id}` | its object |
| `DELETE /v1/files/{id}` | `{"id": ..., "object": "file", "deleted": true}` |

A request names it as `{"type": "input_file", "file_id": ...}`, whichever it is,
or by the part of its kind, `input_image` or `input_video`. These are the
Responses API's parts, and every chat endpoint reads them.

- Only what a request can use is taken: an image of up to 50 MB, or, where the
  model takes video, a clip of up to 1 GiB. Anything else is refused when it is
  uploaded, a PDF among it.
- All files together, with the clips being fetched, take at most `--media-disk`
  (4 GiB). An upload that does not fit is a 400, and nothing is deleted to make
  room.
- A file is kept until it is deleted or **the server ends**: a restart forgets
  them all. Every caller with the key sees, uses and can delete every file.
- `expires_after` is ignored, with a warning in the log.

## Media by URL

With `--media-urls` ([CLI.md](CLI.md#model-and-network)) an image or a video may
be named by an `http` or `https` URL wherever a `data:` URI may stand, but on
`/v1/systemone`. Without the flag such a request is a 400: the server would
connect to where a caller says, from inside the network it stands in.

So it is careful with it. A name is resolved once, every address it has must be
one of the public internet, and the connection goes to those addresses; private,
loopback, link-local, shared (100.64.0.0/10, which overlay networks use) and
reserved ranges are refused, in IPv4 and in IPv6, and with them the metadata
services of cloud machines. A redirect is followed up to five times and checked
the same each time. No proxy is used, whatever the environment says.

An image may be 50 MB and a video 1 GiB, four transfers run at once, and all a
request names must arrive within two minutes. Nothing is kept: a conversation
that names a URL has it fetched again with every turn, for which an uploaded
file is the better way.

## What is refused

*Refused with `400`*, because honouring them halfway would answer a different
question than the one asked:

| Parameter | Why |
| --- | --- |
| `n`, `best_of` above 1 | One completion per request; returning one where four were asked for is a wrong answer, not an approximate one. |
| A forcing `tool_choice` | See above. |
| `previous_response_id` | Responses are not stored, so the reference cannot be resolved; the model would answer without context the caller believed it had sent. |
| `conversation`, `prompt`, `background` in `/v1/responses` | They too are about what a server has stored. |
| `logprobs`, `top_logprobs` | Token probabilities are not reported. |
| `functions` | The older spelling of `tools`, which is served. |
| `modalities` with `audio`, `moderation` | Nothing here writes audio or moderates. |
| A batch of prompts in `/v1/completions` | One prompt per request, as text or as token ids. |
| `suffix` in `/v1/completions` | Nothing here writes towards a text that follows. |

A field that asks for nothing — `null`, `false`, `0`, an empty list — is not
refused. (`"logprobs": 0` in `/v1/completions` does ask: for the chosen
token's own.)

*Accepted, not done, and said in the log*: `response_format`, `text.format` and
`output_config.format` of a kind other than `text`. **Nothing holds a reply to
the JSON or the schema asked for**; the model has only what the prompt says, so
check what comes back. The same goes for `store`, `web_search_options`,
`truncation: "auto"`, `mcp_servers`, `container` and `context_management`. A
tool's `strict` is accepted too: calls are held to their schemas as far as the
grammar above goes, whether it is there or not.

Video is refused by every model but `muse-glimmer` and `qwen4exp` on CUDA
([Video input](#video-input)), and images are refused whenever the rules in
[Image input](#image-input) are not met — no `--mmproj`, a remote URL without
`--media-urls`, or an image in a system or assistant message.

## Conversation rendering

Chat requests in all three dialects fold into one conversation and render to
the ChatML markup Qwen3.6 expects:

```
<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{content}<|im_end|>
<|im_start|>assistant
<think>
```

Details that follow the model's own template:

- Leading system messages merge into one, joined with a newline. Anthropic's
  top-level `system` and the Responses API's `instructions` land in the same
  place.
- An assistant turn replays its `<think>` block **only** if it came after the
  last user message. Earlier reasoning is dropped, which is what keeps a long
  conversation's prompt from growing with every past reasoning span.
- The generation prompt ends with an open `<think>` block, or with a closed
  empty one when reasoning is off.
**A system message after the first turn is accepted, and the model's own
template discards it.** Its message loop skips every `system`/`developer` past
the leading ones, so under the default rendering the text does not reach the
model — the server logs a `WARN` naming that rather than letting it go
silently. `--no-jinja` renders it as its own `system` turn. (An earlier
version of this document said such a message was refused with `400`; it has
not been since late system turns were accepted.)

The prompt is rendered with the model's own `tokenizer.chat_template`, as
llama.cpp does by default, or with the one `--chat-template-file` names;
`--no-jinja` (see [CLI.md](CLI.md#model-and-network)) switches to the
hand-written renderer described below, which is a copy of that template. A test renders the same
conversation both ways against the served model's own template and requires
them byte-identical.

- With tools, the system turn opens with the template's `# Tools` section —
  the definitions inside `<tools>` tags and the call-format instructions —
  and the caller's own system text follows it. Replayed assistant calls
  render as `<tool_call><function=…><parameter=…>` blocks; tool results
  render as `<tool_response>` blocks inside user turns, consecutive results
  sharing one turn. A user turn that is only a tool response does not count
  as "the last user message" for reasoning replay, so reasoning survives
  across an agentic loop's intermediate steps — all exactly as the Jinja
  template does it.

The hand-written markup is pinned by unit tests in
`crates/llmcuda-server/src/http/chat/tests.rs`.

## Token accounting

`prompt_tokens` / `input_tokens` counts the rendered prompt after templating,
which is larger than the caller's raw text by the ChatML markup — and, for
requests with images, by the expanded `<|image_pad|>` spans.
`completion_tokens` / `output_tokens` counts every token the model produced,
including the reasoning span and the `</think>` that closes it, and excluding
the end-of-turn token.

| | Prompt tokens computed for an earlier request | Tokens inside the reasoning |
| --- | --- | --- |
| Chat and text completions | `prompt_tokens_details.cached_tokens` | `completion_tokens_details.reasoning_tokens` |
| Responses | `input_tokens_details.cached_tokens` | `output_tokens_details.reasoning_tokens` |
| Messages | `cache_read_input_tokens` | `output_tokens_details.thinking_tokens` |

In OpenAI's dialects the cached tokens are among the prompt's. In Anthropic's
they are not: **`input_tokens` there is what had to be computed, and the prompt
is the sum of the two.** The count is the worker's own, from when the request
began to run; `message_start` is sent before that and has the router's estimate,
which `message_delta` corrects.

A reply is cut off by the caller's limit or by the end of its slot's context,
whichever is first. `/v1/messages` tells them apart, `max_tokens` against
`model_context_window_exceeded`; OpenAI's dialects have one word for both.

`POST /v1/messages/count_tokens` returns `{"input_tokens": N}` for a request
body, doing the same templating and tokenization the request itself would do
and nothing else. It needs no `max_tokens`.

## Model name

`GET /v1/models` reports one model, `Qwen3.6-35B-A3B` unless
`--alias` says otherwise. Responses echo back whatever `model` the
request named, or that name if the request named none. The engine serves one
model per process; the field is not a selector.

The card has the fields of OpenAI's and Anthropic's lists, and `max_model_len`
(vLLM's name): the tokens one slot of the smallest worker has room for, prompt
and reply together. `architecture.input_modalities` has `image` with `--mmproj`,
and `video` too where the model takes it ([Video input](#video-input)).

## Status

`GET /v1/status` says what the host and the engine on it are doing now. It
takes the engine's key like every endpoint but `/health`.

```jsonc
{
  "object": "status",
  "sampled_at": 1798502400,            // seconds since the epoch
  "os": {"name": "…", "kernel": "…", "arch": "x86_64", "uptime_seconds": 86400},
  "cpu": {"name": "…", "physical_cores": 16, "logical_cores": 32, "usage_percent": 12.5},
  "memory": {"total_bytes": 0, "used_bytes": 0, "available_bytes": 0,
             "swap_total_bytes": 0, "swap_used_bytes": 0},
  "gpus": [{
    "name": "…", "source": "NVML", "usage_percent": 97,
    "memory_total_bytes": 0, "memory_used_bytes": 0,
    "engine_memory_bytes": 0,          // what the engine's process holds of it
    "temperature_celsius": 71, "power_watts": 243.1, "power_limit_watts": 260,
    "core_clock_mhz": 1725, "memory_clock_mhz": 7000, "fan_percent": 60
  }],
  "engine": {
    "name": "llmcuda-rs", "version": "0.1.0", "uptime_seconds": 3600,
    "process": {"id": 4242, "memory_bytes": 0,
                "cpu_percent": 130},   // of one core, so it may pass 100
    "model": "Qwen3.6-35B-A3B",
    "context_length": 65536,           // as max_model_len in /v1/models
    "requests": {"running": 2, "waiting": 0, "total": 118},
    "tokens": {"prompt": 0, "cached_prompt": 0, "generated": 0},
    "workers": [{
      "id": 0, "state": "ok",          // or "failing": its last step failed
      "backend": "cuda", "devices": [0], "card": "Quadro RTX 8000",
      "slots": 3,                      // requests it runs at once
      "requests": {"running": 2, "waiting": 0, "total": 118},
      "tokens": {"prompt": 0, "cached_prompt": 0, "generated": 0},
      "context": {"total_tokens": 196608, "reserved_tokens": 131072}
    }]
  }
}
```

A number the host does not give is `null`, never 0. Which there are depends on
the card and the system: [GUI.md](GUI.md#where-the-gpu-numbers-come-from) has
the table, and the numbers are the same ones. On Windows a card that is not
NVIDIA's has no temperature, power, clocks or fan.

- `gpus` are the host's, whether the engine uses them or not, less the cards
  that `CUDA_VISIBLE_DEVICES` or `HIP_VISIBLE_DEVICES` hides from the engine.
  AMD's runtime goes by `CUDA_VISIBLE_DEVICES` too where
  `HIP_VISIBLE_DEVICES` is not set, and on Linux by `ROCR_VISIBLE_DEVICES`.
  Cards of other makers are always listed. A worker's `devices` are its
  backend's own numbers for its cards and are not places in that list.
- `requests.total` and `tokens` count from the engine's start, so a rate is the
  difference between two answers. `cached_prompt` is the part of `prompt` that
  an earlier request had computed.
- `context` is the room a worker's requests share. A request reserves its
  whole length when it starts, prompt and reply; prefixes kept for later are
  not in `reserved_tokens`, because they give way.
- The engine's numbers are of the moment, and asking does not wait for a step.
  The host is looked at only when somebody asks and at most once a second; the
  percentages of the processor are since the look before, or over a quarter of
  a second where that was over 15 seconds ago.

## Defaults an operator can move

These request defaults are set at startup rather than compiled in, so a
deployment can suit its clients without changing every one of them. All are
overridable per request.

| Default | Flag | Ships as |
| --- | --- | --- |
| Output limit when a request sets none | `--max-tokens` | none; `16` on `/v1/completions` |
| Extended thinking when a request says nothing | `--no-reasoning` | on |
| Sampling temperature when a request sets none | `--temperature` (alias `--temp`) | `1.0` |
| Nucleus cutoff when a request sets none | `--top-p` | `1.0` |
| Relative-probability floor when a request sets none | `--min-p` | `0` |
| Top-k candidates when a request sets none | `--top-k` | `0` |
| Model name reported and echoed | `--alias` | `Qwen3.6-35B-A3B` |

Without a limit a chat completion or a response goes on until the model ends it
or its slot's context is full, as in OpenAI's API. `16` is what that API
documents for `/v1/completions` alone, where there is no turn for the model to
end. `--max-tokens` sets one limit for all three; `/v1/messages` always names
its own. See [CLI.md](CLI.md#serving-defaults).
