"""The server's API as one OpenAPI 3.1 document, and the /docs and /redoc pages that render it.

The document is written to the routes the server answers; serve/tests/test_openapi.py holds the set of paths and
operations it must cover, so a route added without a word here fails a test. A request's schema says what a client
may send; the fields Xolotl adds beyond OpenAI's own (the reasoning effort tiers, the thinking switches, the
penalties) are described in each request's text and kept by `additionalProperties`, where the model takes them.
The pages load Swagger UI and ReDoc from a CDN and ask them for `openapi.json` by a relative URL, so a server
behind a proxy prefix serves all three; the spec itself is answered by this process, and an offline server still
serves /openapi.json.
"""
from __future__ import annotations

OPENAPI = "3.1.0"


def _ref(name: str) -> dict:
    return {"$ref": f"#/components/schemas/{name}"}


def _err():
    return {"description": "the refusal, in the format of the route", "content": {"application/json": {
        "schema": _ref("Error")}}}


def _schemas() -> dict:
    text_part = {"type": "object", "properties": {"type": {"type": "string"}, "text": {"type": "string"}},
                 "required": ["type"]}
    image_part = {"type": "object", "properties": {"type": {"type": "string"},
                                                   "image_url": {"oneOf": [{"type": "string"},
                                                                           {"type": "object", "properties": {
                                                                               "url": {"type": "string"},
                                                                               "detail": {"type": "string"}}}]}},
                  "required": ["type", "image_url"]}
    return {
        "Error": {"type": "object", "properties": {"error": {"type": "object", "properties": {
            "message": {"type": "string"}, "type": {"type": "string"}, "param": {"type": "string"},
            "code": {"type": "string"}}}}},
        "Usage": {"type": "object", "properties": {
            "prompt_tokens": {"type": "integer"}, "completion_tokens": {"type": "integer"},
            "total_tokens": {"type": "integer"},
            "prompt_tokens_details": {"type": "object", "properties": {"cached_tokens": {"type": "integer"}}},
            "completion_tokens_details": {"type": "object",
                                          "properties": {"reasoning_tokens": {"type": "integer"}}}}},
        "TextPart": text_part,
        "ImagePart": image_part,
        # anyOf, not oneOf: a text part matches the text variant and the permissive object alike, and oneOf would
        # refuse it for matching twice
        "ContentPart": {"anyOf": [text_part, image_part, {"type": "object", "properties": {
            "type": {"type": "string"},
            "video_url": {"oneOf": [{"type": "string"},
                                    {"type": "object", "properties": {"url": {"type": "string"}}}]},
            "file_data": {"type": "string"}, "file_url": {"type": "string"}}}]},
        "ChatMessage": {"type": "object", "properties": {
            "role": {"type": "string", "enum": ["system", "developer", "user", "assistant", "tool"]},
            "content": {"oneOf": [{"type": "string"}, {"type": "array", "items": _ref("ContentPart")},
                                  {"type": "null"}]},
            "name": {"type": "string"}, "tool_call_id": {"type": "string"},
            "tool_calls": {"type": "array", "items": {"type": "object"}},
            "reasoning_content": {"type": "string"}}, "required": ["role"]},
        "Tool": {"type": "object", "properties": {
            "type": {"type": "string", "enum": ["function", "custom"]},
            "name": {"type": "string"}, "description": {"type": "string"},
            "parameters": {"type": "object"}, "strict": {"type": "boolean"},
            "format": {"type": "object"}}, "required": ["type", "name"]},
        # Chat Completions names a function tool's shape inside "function"; Responses and the custom tools name
        # it on the tool itself
        "ChatTool": {"anyOf": [
            {"type": "object", "properties": {
                "type": {"const": "function"},
                "function": {"type": "object", "properties": {
                    "name": {"type": "string"}, "description": {"type": "string"},
                    "parameters": {"type": "object"}, "strict": {"type": "boolean"}},
                    "required": ["name"]}},
                "required": ["type", "function"]},
            {"type": "object", "properties": {
                "type": {"type": "string", "enum": ["function", "custom"]},
                "name": {"type": "string"}, "description": {"type": "string"},
                "parameters": {"type": "object"}, "strict": {"type": "boolean"},
                "format": {"type": "object"}},
                "required": ["name"]}],
            "additionalProperties": True},
        "CompletionRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "prompt": {"oneOf": [{"type": "string"},
                                 {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 1}],
                       "description": "the raw prompt the model continues: a string, or a list of exactly one"},
            "suffix": {"type": "string", "description": "the text the model reads after the prompt"},
            "echo": {"type": "boolean"},
            "stream": {"type": "boolean"},
            "stream_options": {"type": "object"},
            "max_tokens": {"type": "integer"}, "max_completion_tokens": {"type": "integer"},
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "min_p": {"type": "number"}, "seed": {"type": "integer"},
            "presence_penalty": {"type": "number"}, "frequency_penalty": {"type": "number"},
            "repetition_penalty": {"type": "number"}, "penalty_last_n": {"type": "integer"},
            "logprobs": {"type": "boolean"}, "top_logprobs": {"type": "integer", "maximum": 20},
            "grammar": {"type": "string"}, "grammar_schema": {"type": "object"}},
            "required": ["prompt"], "additionalProperties": True},
        "ChatRequest": {"type": "object", "properties": {
            "model": {"type": "string", "description": "the loaded model's alias; one model loaded: any name"},
            "messages": {"type": "array", "items": _ref("ChatMessage")},
            "stream": {"type": "boolean", "description": "the reply as server-sent events: one `chat.completion.chunk` per step, a final `usage` chunk under `stream_options`"},
            "stream_options": {"type": "object", "properties": {"include_usage": {"type": "boolean"}}},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "min_p": {"type": "number"}, "seed": {"type": "integer"},
            "max_tokens": {"type": "integer"}, "max_completion_tokens": {"type": "integer"},
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
            "presence_penalty": {"type": "number"}, "frequency_penalty": {"type": "number"},
            "repetition_penalty": {"type": "number", "description": "Xolotl's own: the multiplier on the last `penalty_last_n` tokens' picks"},
            "penalty_last_n": {"type": "integer", "description": "Xolotl's own: the window `repetition_penalty` reads"},
            "logprobs": {"type": "boolean"}, "top_logprobs": {"type": "integer", "maximum": 20},
            "tools": {"type": "array", "items": _ref("ChatTool")},
            "tool_choice": {"description": "\"auto\", \"none\", \"required\", one tool, or `{\"type\": \"allowed_tools\", \"mode\": ..., \"tools\": [...]}`"},
            "parallel_tool_calls": {"type": "boolean"},
            "response_format": {"type": "object", "properties": {
                "type": {"type": "string", "enum": ["text", "json_object", "json_schema"]},
                "json_schema": {"type": "object"}},
                "description": "`json_object` and `json_schema` are held to their schema by the engine's grammar"},
            "reasoning_effort": {"type": "string", "description": "the model's effort tiers, highest first in `/v1/models`' `reasoning.supported_efforts`; `none` or `minimal` leaves thinking off"},
            "reasoning_budget_tokens": {"type": "integer", "description": "Thinking token limit. Omit to use the server settings. An explicit value of zero or less removes the thinking limit and opts out of the answer reserve."},
            "thinking": {"type": "boolean", "description": "Xolotl's own: the thinking switch a request names"},
            "thinking_temperature": {"type": "number", "description": "Xolotl's own: the thinking block's sampling"},
            "session_id": {"type": "string", "description": "Xolotl's own: the conversation the request continues"},
            "enable_thinking": {"type": "boolean", "description": "llama.cpp's name for `thinking`"}},
            "required": ["messages"], "additionalProperties": True},
        "ChatCompletion": {"type": "object", "properties": {
            "id": {"type": "string"}, "object": {"type": "string"}, "created": {"type": "integer"},
            "model": {"type": "string"},
            "choices": {"type": "array", "items": {"type": "object", "properties": {
                "index": {"type": "integer"},
                "message": {"type": "object", "properties": {
                    "role": {"type": "string"}, "content": {"type": ["string", "null"]},
                    "tool_calls": {"type": "array"}, "reasoning_content": {"type": ["string", "null"]}}},
                "finish_reason": {"type": ["string", "null"]}}}},
            "usage": _ref("Usage")}},
        "ChatChunk": {"type": "object", "properties": {
            "id": {"type": "string"}, "object": {"type": "string"}, "created": {"type": "integer"},
            "model": {"type": "string"},
            "choices": {"type": "array", "items": {"type": "object", "properties": {
                "index": {"type": "integer"},
                "delta": {"type": "object", "properties": {
                    "role": {"type": "string"}, "content": {"type": ["string", "null"]},
                    "tool_calls": {"type": "array"}, "reasoning_content": {"type": ["string", "null"]}}},
                "finish_reason": {"type": ["string", "null"]}}}},
            "usage": _ref("Usage")}},
        "ResponsesInputItem": {"oneOf": [
            {"type": "object", "properties": {"type": {"const": "message"}, "role": {"type": "string"},
                                              "content": {"oneOf": [{"type": "string"},
                                                                    {"type": "array", "items": _ref("ContentPart")}]}}},
            {"type": "object", "properties": {"type": {"const": "reasoning"}, "summary": {"type": "array"},
                                              "content": {"type": "array"}}},
            {"type": "object", "properties": {"type": {"const": "function_call"}, "call_id": {"type": "string"},
                                              "name": {"type": "string"}, "arguments": {"type": "string"}}},
            {"type": "object", "properties": {"type": {"const": "function_call_output"}, "call_id": {"type": "string"},
                                              "output": {}}}]},
        "ResponsesRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "input": {"oneOf": [{"type": "string"}, {"type": "array", "items": _ref("ResponsesInputItem")}]},
            "instructions": {"type": "string"},
            "stream": {"type": "boolean", "description": "the reply as server-sent events of typed `response.*` events; a reasoning item's thinking rides one channel: `reasoning_summary_text` when `reasoning.summary` asks for a summary, else `reasoning_text`"},
            "stream_options": {"type": "object"},
            "tools": {"type": "array", "items": _ref("Tool")},
            "tool_choice": {"description": "as on Chat Completions"},
            "reasoning": {"type": "object", "properties": {
                "effort": {"description": "the model's effort tiers; `none` leaves thinking off"},
                "summary": {"type": ["string", "null"], "enum": ["auto", "concise", "detailed", "none", None], "description": "`auto`, `concise` or `detailed` sends the thinking only on the summary channel (the item's `summary`, the `response.reasoning_summary_*` events), the raw thinking whatever the level; omitted, `null` or `none` sends it only as `reasoning_text` (the item's `content`, the `response.reasoning_text.*` events)"}}},
            "text": {"type": "object", "properties": {"format": {"type": "object"}}},
            "max_output_tokens": {"type": "integer"},
            "include": {"type": "array", "items": {"type": "string"},
                        "description": "`message.output_text.logprobs` and `reasoning.encrypted_content`"},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "seed": {"type": "integer"},
            "store": {"type": "boolean", "description": "the server keeps nothing: a `store: true` is answered and not retrievable"},
            "parallel_tool_calls": {"type": "boolean"},
            "previous_response_id": {"type": "string", "description": "refused: the server is stateless, send the whole conversation"},
            "background": {"type": "boolean", "description": "refused: use `stream` or wait for the answer"}},
            "required": ["input"], "additionalProperties": True},
        "ResponseObject": {"type": "object", "properties": {
            "id": {"type": "string"}, "object": {"const": "response"}, "created_at": {"type": "integer"},
            "status": {"type": "string", "enum": ["completed", "failed", "in_progress"]},
            "error": {"type": ["object", "null"]}, "incomplete_details": {"type": ["object", "null"]},
            "model": {"type": "string"}, "output": {"type": "array", "items": {"type": "object"}},
            "usage": _ref("Usage"), "store": {"type": "boolean"}}},
        "MessagesBlock": {"oneOf": [
            {"type": "object", "properties": {"type": {"const": "text"}, "text": {"type": "string"}}},
            {"type": "object", "properties": {"type": {"const": "thinking"}, "thinking": {"type": "string"},
                                              "signature": {"type": "string"}}},
            {"type": "object", "properties": {"type": {"const": "tool_use"}, "id": {"type": "string"},
                                              "name": {"type": "string"}, "input": {"type": "object"}}},
            {"type": "object", "properties": {"type": {"const": "tool_result"}, "tool_use_id": {"type": "string"},
                                              "content": {}}}]},
        "MessagesRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "messages": {"type": "array", "items": {"type": "object", "properties": {
                "role": {"type": "string", "enum": ["user", "assistant"]},
                "content": {"oneOf": [{"type": "string"}, {"type": "array", "items": _ref("MessagesBlock")}]}}},
                "required": ["role"]},
            "max_tokens": {"type": "integer"},
            "stream": {"type": "boolean", "description": "server-sent events of Anthropic's `message_*` events"},
            "system": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "object"}}]},
            "tools": {"type": "array", "items": {"type": "object"}},
            "tool_choice": {"type": "object"},
            "thinking": {"type": "object", "properties": {"type": {"type": "string", "enum": ["enabled", "disabled"]},
                                                          "budget_tokens": {"type": "integer"}}},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "stop_sequences": {"type": "array", "items": {"type": "string"}}},
            "required": ["model", "messages", "max_tokens"], "additionalProperties": True},
        "CountTokensRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "messages": {"type": "array", "items": {"type": "object", "properties": {
                "role": {"type": "string", "enum": ["user", "assistant"]},
                "content": {"oneOf": [{"type": "string"}, {"type": "array", "items": _ref("MessagesBlock")}]}}},
                "required": ["role"]},
            "system": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "object"}}]},
            "tools": {"type": "array", "items": {"type": "object"}},
            "tool_choice": {"type": "object"},
            "thinking": {"type": "object", "properties": {"type": {"type": "string", "enum": ["enabled", "disabled"]},
                                                          "budget_tokens": {"type": "integer"}}}},
            "required": ["model", "messages"], "additionalProperties": True},
        "CountTokensResponse": {"type": "object", "properties": {"input_tokens": {"type": "integer"}}},
        "MessagesResponse": {"type": "object", "properties": {
            "id": {"type": "string"}, "type": {"const": "message"}, "role": {"const": "assistant"},
            "content": {"type": "array", "items": _ref("MessagesBlock")},
            "stop_reason": {"type": ["string", "null"]},
            "stop_sequence": {"type": ["string", "null"]},
            "usage": {"type": "object", "properties": {"input_tokens": {"type": "integer"},
                                                       "output_tokens": {"type": "integer"}}}}},
        "Model": {"type": "object", "properties": {
            "id": {"type": "string"}, "object": {"const": "model"}, "created": {"type": "integer"},
            "owned_by": {"type": "string"}, "context_length": {"type": "integer"},
            "reasoning": {"type": "object", "properties": {
                "supported_efforts": {"type": "array", "items": {"type": "string"}},
                "default_effort": {"type": ["string", "null"], "description": "the level a request naming no effort gets, one of supported_efforts; null for a model with no effort levels"}}}}},
        "ModelList": {"type": "object", "properties": {
            "object": {"const": "list"}, "data": {"type": "array", "items": _ref("Model")},
            "models": {"type": "array", "items": _ref("Model")}}},
        "TokenizeRequest": {"type": "object", "properties": {
            "content": {"type": "string"},
            "parse_special": {"type": "boolean", "description": "special-token text read as its token (the default)"}},
            "required": ["content"]},
        "Tokens": {"type": "object", "properties": {"tokens": {"type": "array", "items": {"type": "integer"}}}},
        "DetokenizeRequest": {"type": "object", "properties": {
            "tokens": {"type": "array", "items": {"type": "integer"}}}, "required": ["tokens"]},
        "KoboldRequest": {"type": "object", "properties": {
            "prompt": {"type": "string"}, "token_count": {"type": "integer"}, "template": {"type": "string"},
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]}},
            "additionalProperties": True},
        "ControlRequest": {"type": "object", "properties": {
            "model": {"type": "string", "description": "the model the control names; one loaded: any name"}},
            "additionalProperties": True},
        "PauseRequest": {"type": "object", "properties": {
            "unload": {"type": "boolean",
                       "description": "unload loaded models too. Retry if busy while a request runs or waits"}},
            "additionalProperties": False},
        "Health": {"type": "object", "properties": {
            "status": {"type": "string"}, "model": {"type": "string"}, "max_context": {"type": "integer"},
            "images": {"type": "boolean"}, "api_key": {"type": "boolean"}, "loaded": {"type": "boolean"},
            "loading": {"type": "boolean"}, "percent": {"type": ["number", "null"]},
            "progress": {"type": ["number", "null"]}, "message": {"type": ["string", "null"]}}},
    }


def _paths() -> dict:
    def post(tag, op, desc, req, extra=None):
        out = {"tags": [tag], "summary": desc, "operationId": op,
               "requestBody": {"required": True, "content": {"application/json": {"schema": _ref(req)}}},
               "responses": {"200": {"description": "the answer"}, "400": _err(), "401": _err()}}
        if extra:
            out.update(extra)
        return out

    return {
        "/v1/chat/completions": {"post": post(
            "Chat", "createChatCompletion", "one answer, streamed or not", "ChatRequest",
            {"responses": {"200": {"description": "the completion, or `text/event-stream` chunks under `stream`",
                                   "content": {"application/json": {"schema": _ref("ChatCompletion")},
                                               "text/event-stream": {"schema": _ref("ChatChunk")}}},
                           "400": _err(), "401": _err()}})},
        "/v1/completions": {"post": post("Chat", "createCompletion", "the raw completion path", "CompletionRequest")},
        "/v1/messages": {"post": post("Messages", "createMessage", "one answer, streamed or not", "MessagesRequest",
                                      {"responses": {"200": {"description": "the message, or `text/event-stream` events under `stream`",
                                                             "content": {"application/json": {"schema": _ref("MessagesResponse")},
                                                                         "text/event-stream": {"schema": {"type": "string"}}}},
                                                     "400": _err(), "401": _err()}})},
        "/v1/messages/count_tokens": {"post": post(
            "Messages", "countTokens", "the prompt's token count", "CountTokensRequest",
            {"responses": {"200": {"description": "the token count",
                                   "content": {"application/json": {"schema": _ref("CountTokensResponse")}}},
                           "400": _err(), "401": _err()}})},
        "/v1/responses": {"post": post("Responses", "createResponse", "one stateless response, streamed or not",
                                       "ResponsesRequest",
                                       {"responses": {"200": {"description": "the response object, or `text/event-stream` events under `stream`",
                                                              "content": {"application/json": {"schema": _ref("ResponseObject")},
                                                                          "text/event-stream": {"schema": {"type": "string"}}}},
                                                      "400": _err(), "401": _err()}})},
        "/v1/models": {"get": {"tags": ["Models"], "summary": "the loaded models", "operationId": "listModels",
                               "responses": {"200": {"description": "the list",
                                                     "content": {"application/json": {"schema": _ref("ModelList")}}},
                                             "401": _err()}}},
        "/v1/models/{model}": {"get": {"tags": ["Models"], "summary": "one loaded model", "operationId": "getModel",
                                       "parameters": [{"name": "model", "in": "path", "required": True,
                                                       "schema": {"type": "string"}}],
                                       "responses": {"200": {"description": "the model",
                                                             "content": {"application/json": {"schema": _ref("Model")}}},
                                                     "401": _err(), "404": _err()}}},
        "/tokenize": {"post": post("Tokenization", "tokenize", "the model's token ids for a text", "TokenizeRequest",
                                   {"responses": {"200": {"description": "the token ids",
                                                          "content": {"application/json": {"schema": _ref("Tokens")}}},
                                                  "400": _err(), "401": _err()}})},
        "/detokenize": {"post": post("Tokenization", "detokenize", "the text of token ids", "DetokenizeRequest")},
        "/health": {"get": {"tags": ["Server"], "summary": "the server's health", "operationId": "health",
                            "security": [],
                            "responses": {"200": {"description": "ok, or the load in progress",
                                                  "content": {"application/json": {"schema": _ref("Health")}}},
                                          "503": _err()}}},
        "/metrics": {"get": {"tags": ["Server"], "summary": "the engine's figures, or Prometheus text under `Accept` or `?format=prometheus`",
                             "operationId": "metrics",
                             "parameters": [
                                 {"name": "model", "in": "query", "schema": {"type": "string"}},
                                 {"name": "format", "in": "query", "schema": {"type": "string", "enum": ["prometheus"]}}],
                             "responses": {"200": {"description": "the figures"}, "401": _err(), "404": _err()}}},
        "/props": {"get": {"tags": ["Server"], "summary": "llama.cpp's server properties", "operationId": "props",
                           "responses": {"200": {"description": "the properties"}, "404": _err(), "503": _err()}}},
        "/slots": {"get": {"tags": ["Server"], "summary": "the request slots' rows", "operationId": "slots",
                           "responses": {"200": {"description": "the rows"}}}},
        "/status": {"get": {"tags": ["Server"], "summary": "the newest request's state and rate", "operationId": "status",
                            "responses": {"200": {"description": "the state"}, "401": _err()}}},
        "/v1/status": {"get": {"tags": ["Server"], "summary": "the loaded models, queue and engine status",
                               "operationId": "v1Status",
                               "responses": {"200": {"description": "the status"}, "401": _err()}}},
        "/v1/live": {"get": {"tags": ["Live"], "summary": "a live conversation in sound and pictures over a WebSocket (MiniCPM-o 5.5, "
                             "started with `--live`); docs/models/minicpm-o-5.5.md has the messages", "operationId": "live",
                             "responses": {"101": {"description": "the WebSocket"}, "401": _err(), "409": _err(), "501": _err()}}},
        "/v1/load": {"post": post("Control", "loadModel", "load a model ahead of a request", "ControlRequest")},
        "/v1/unload": {"post": post("Control", "unloadModel", "unload a model", "ControlRequest")},
        "/sleep": {"post": post("Control", "sleep", "put the server or a model to sleep", "ControlRequest")},
        "/wake": {"post": post("Control", "wake", "wake the server or a model", "ControlRequest")},
        "/pause": {"post": post("Control", "pause", "pause the server: new requests are refused with 503 and "
                                                    "Retry-After until POST /wake", "PauseRequest",
                                {"requestBody": {"required": False,
                                                 "content": {"application/json": {"schema": _ref("PauseRequest")}}}})},
        "/v1/vram": {"post": post("Control", "setVramReserve", "resize the VRAM reserve", "ControlRequest")},
        "/v1/trace": {"post": post("Control", "traceDump", "write the flight recorder's dump", "ControlRequest")},
        "/v1/cache/clear": {"post": post("Control", "clearCache", "empty the conversation cache", "ControlRequest")},
        "/v1/answer_now": {"post": post("Control", "answerNow", "end a running reply's thinking and answer",
                                        "ControlRequest")},
        "/api/v1/generate": {"post": post("Compat", "koboldGenerate", "llama.cpp's generate", "KoboldRequest")},
        "/api/extra/generate/stream": {"post": post(
            "Compat", "koboldGenerateStream", "llama.cpp's streamed generate", "KoboldRequest")},
        "/api/extra/tokencount": {"post": post("Compat", "koboldTokenCount", "the token count of a text",
                                               "KoboldRequest")},
        "/apply-template": {"post": post("Compat", "applyTemplate", "render the chat template without generating",
                                         "ChatRequest")},
    }


def spec(version: str | None = None) -> dict:
    """The document. `version` is the engine's build when the server knows one, else None."""
    return {
        "openapi": OPENAPI,
        "info": {"title": "Xolotl", "version": version or "0",
                 "summary": "a local inference engine for NVIDIA Blackwell: one OpenAI-shaped server, three APIs",
                 "license": {"name": "MIT"}},
        "servers": [{"url": "./"}],   # the document's own place: a proxy prefix keeps every API call under it
        "security": [{"bearerAuth": []}, {"apiKey": []}],
        "tags": [{"name": t} for t in ("Chat", "Messages", "Responses", "Live", "Models", "Tokenization", "Server",
                                       "Control", "Compat")],
        "paths": _paths(),
        "components": {"schemas": _schemas(), "securitySchemes": {
            "bearerAuth": {"type": "http", "scheme": "bearer", "description": "`--api-key KEY`"},
            "apiKey": {"type": "apiKey", "in": "header", "name": "x-api-key", "description": "`--api-key KEY`"}}},
    }


_DOCS = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Xolotl API — {title}</title>
{head}
</head>
<body>
<div id="{dom}"></div>
{tail}
</body>
</html>
"""


def docs_page(kind: str) -> str:
    """The /docs and /redoc pages: the UI from a CDN, the spec by a relative URL."""
    spec_url = f'location.pathname.endsWith("{kind}/") ? "../openapi.json" : "openapi.json"'
    if kind == "/docs":
        return _DOCS.format(
            title="Swagger UI",
            head='<link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui.css" '
                 'integrity="sha384-z/AtSaOHGn5MJ5auAHXUypohywlIWLBZo1jeGmhdpVIbCnFhxAH92cwdV41oyINc" '
                 'crossorigin="anonymous">',
            dom="swagger",
            tail='<script src="https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui-bundle.js" '
                 'integrity="sha384-fUpRgC19yPykTqzdrUbdAg8NTiu16NEKf9U12J+IJWCg8/1mEI8f2+PEIz60Wyd+" '
                 'crossorigin="anonymous"></script>\n'
                 f'<script>SwaggerUIBundle({{url: {spec_url}, dom_id: "#swagger"}});</script>')
    return _DOCS.format(
        title="ReDoc",
        head="",
        dom="redoc",
        tail='<script src="https://unpkg.com/redoc@2.5.4/bundles/redoc.standalone.js" '
             'integrity="sha384-w447zOpYfw/1Tv/5AK9NfHTlQIqE3RVR6KY62jCyy9zNDgO64cMwGGP1Fj0zJVf5" '
             'crossorigin="anonymous"></script>\n'
             f'<script>Redoc.init({spec_url}, {{scrollingLimit: 600}}, document.getElementById("redoc"));</script>')
