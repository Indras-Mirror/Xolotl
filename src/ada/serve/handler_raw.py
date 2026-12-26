"""The raw routes: text completions, KoboldAI generate, tokenize, detokenize, templates and token counts."""
from __future__ import annotations

import json
import time
import uuid

from serve.engine.errors import ClientGone
from serve.api.grammar import GBNF_MAX_GROUP_DEPTH, REQUEST_KEY as GRAMMAR_KEY, gbnf_group_depth
from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY, checked as checked_bias
from serve.config import PENALTY_WINDOW_MAX, _num, checked_sampling
from serve.frontend import anthropic_to_messages, forced_call, media_of, openai_to_messages
from serve.api.openai import checked_n, finish_reason
from serve.api.structured import anthropic_format, check_format
from serve.prompt import CTX_SLACK, PromptText
from serve.util.text import stop_strings
from serve.handler_body import _checked_max_tokens


class RawRoutes:
    """The Handler methods behind /v1/completions, the KoboldAI routes and the token routes."""

    def _request_grammar(self, req) -> dict | None:
        """The request's own `grammar` (GBNF text) or `grammar_schema` (a JSON schema) as the engine's grammar
        request, its `think` left to the caller; None when the request has neither. Every generation API takes
        the two fields, with --gbnf-grammar on."""
        text, schema = req.get("grammar"), req.get("grammar_schema")
        if text is None and schema is None:
            return None
        if not self.svc.gbnf_grammar:
            raise ValueError("grammar, grammar_schema: start the server with --gbnf-grammar on")
        if text is not None:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("grammar: a GBNF string")
            if gbnf_group_depth(text) > GBNF_MAX_GROUP_DEPTH:
                raise ValueError(f"grammar: groups nested more than {GBNF_MAX_GROUP_DEPTH} deep")
            return {"kind": "gbnf", "bnf": text}
        if isinstance(schema, str):
            try:
                schema = json.loads(schema)
            except ValueError:
                raise ValueError("grammar_schema: a JSON object, or a string holding one") from None
        if not isinstance(schema, dict):
            raise ValueError("grammar_schema: a JSON object, or a string holding one")
        return {"kind": "json_schema", "schema": schema}

    def _explicit_grammar(self, req, own: dict | None, tools=None) -> dict | None:
        """A chat request's grammar for the engine: its own `grammar` / `grammar_schema` when it has one, in
        place of what its response format asks for; else `own`, the grammar its tools and response format
        ask for (Service.grammar_for). A request cannot hold tools and a grammar of its own."""
        explicit = self._request_grammar(req)
        if explicit is None:
            return own
        if tools or (isinstance(own, dict) and own.get("kind") == "tools"):
            raise ValueError("grammar, grammar_schema: a request cannot hold both tools and a grammar")
        return explicit

    def _sampling_from_raw(self, req, kobold: bool) -> dict:
        """The raw APIs' sampling fields into the engine's sampling dict; checked_sampling validates it.
        `kobold` adds the KoboldCpp/Horde field names (rep_pen, max_length as max_tokens elsewhere...)."""
        s = {}
        g = req.get
        for k in ("temperature", "top_p", "min_p", "top_k", "presence_penalty", "frequency_penalty",
                  "repetition_penalty", "penalty_last_n", "seed", "tfs", "typical", "top_a",
                  "xtc_threshold", "xtc_probability", "dynatemp_min", "dynatemp_max", "dynatemp_exponent",
                  "smoothing_factor", "smoothing_curve", "thinking_temperature", "focus"):
            v = g(k)
            if v is not None:
                s[k] = v
        if kobold:
            for k_src, k_dst in (("rep_pen", "repetition_penalty"), ("rep_pen_range", "penalty_last_n"),
                                 ("sampler_seed", "seed")):
                v = g(k_src)
                if v is not None:
                    s[k_dst] = v
            if (not isinstance(g("rep_pen_range"), bool) and g("rep_pen_range") == 0
                    and _num(g("rep_pen")) and float(g("rep_pen")) != 1.0):
                # koboldcpp reads a range of 0 as the whole context; the engine's cap is the window max
                s["penalty_last_n"] = PENALTY_WINDOW_MAX
            dr = g("dynatemp_range")
            if dr is not None and _num(dr) and float(dr) > 0 and "dynatemp_min" not in s:
                t = g("temperature")
                if t is None or _num(t):
                    temp = 1.0 if t is None else float(t)
                    s["dynatemp_min"] = max(0.0, temp - float(dr))
                    s["dynatemp_max"] = max(0.0, temp + float(dr))
        lo, hi = s.get("dynatemp_min"), s.get("dynatemp_max")
        if _num(lo) and _num(hi) and float(lo) > float(hi):
            raise ValueError("dynatemp_min must not exceed dynatemp_max")
        checked_sampling(s)
        self.svc.require_more_samplers(s)
        # koboldcpp's field is singular, the horde's plural; both name the same thing
        order = g("samplers_order")
        if order is None:
            order = g("sampler_order")
        checked_sampling({"mirostat": g("mirostat"), "samplers_order": order,
                          "rep_pen_slope": g("rep_pen_slope")})
        return s

    def _completions(self, req):
        """OpenAI's POST /v1/completions: the raw prompt continues as the model writes it - no chat
        template, no thinking, no tools.  The samplers are the chat path's plus the horde set (--more-samplers
        on); `grammar` or `grammar_schema` holds the text to a GBNF grammar (--gbnf-grammar on).
        `suffix` is the text that follows the completion: the model reads it after the prompt (an infill) and
        the reply holds the completion alone, or the prompt, the completion and the suffix with `echo`.
        `stop` strings end the completion and are left out of it."""
        prompt = req.get("prompt")
        if isinstance(prompt, list):
            if not all(isinstance(x, str) for x in prompt):
                raise ValueError("prompt: a string or a list of strings (one completion; a list of one is taken)")
            if len(prompt) != 1:
                raise ValueError("prompt: a list names exactly one prompt (n is not supported)")
            prompt = prompt[0]
        if not isinstance(prompt, str):
            raise ValueError("prompt: a string or a list of strings")
        checked_n(req)                                # and an n other than 1, as in _openai
        suffix = req.get("suffix")
        if suffix is not None and not isinstance(suffix, str):
            raise ValueError("suffix: a string")
        echo = bool(req.get("echo"))
        max_new = _checked_max_tokens(req, "max_tokens", "max_completion_tokens")   # 0/-1: the rest of the context
        stop = req.get("stop")
        stop_strings(req)                                 # a bad stop is a 400 before streaming, as in _openai
        sampling = self._sampling_from_raw(req, kobold=False)
        spec = self._request_grammar(req)
        if spec is not None:
            sampling[GRAMMAR_KEY] = dict(spec, think=False)      # held from the first generated token
        if stop is not None:
            sampling["stop"] = stop
        sampling[BIAS_KEY] = checked_bias(req, self.svc.engine)
        self._open_live("cmpl-" + uuid.uuid4().hex[:24], req)
        self._take_turn(bool(req.get("stream")), prompt=prompt)
        self.svc.load()
        ctx = self.svc.engine.max_context
        if ctx <= 0:
            ctx = getattr(self.svc.engine, "known_ctx", 0)
        unset = max_new <= 0
        if unset:
            max_new = max(0, ctx - CTX_SLACK) if ctx else 4096
        prompt_text = PromptText(self.svc.tok, prompt + suffix if suffix else prompt, (), tail=suffix or "",
                                 clip=unset or self.svc.fit_max_tokens)
        prompt_text.max_new = max_new
        cancel = self._client_cancel()
        stream = bool(req.get("stream"))

        def pieces():
            text = []
            for kind, x in self.svc.run_raw(prompt_text, max_new, sampling, cancel, session=self._session_id(req),
                                            live=self.live, pin_session=self._pin_session()):
                if kind == "piece":
                    text.append(x)
                    yield x, None
                elif kind == "ping":
                    yield None, None
                elif kind == "done":
                    yield None, (x, "".join(text))

        def chunk(text_piece, finish=None):
            return {"id": self.live.id, "object": "text_completion.chunk", "created": int(time.time()),
                    "model": self.svc.model,
                    "choices": [{"index": 0, "text": text_piece or "", "finish_reason": finish}]}

        if not stream:
            text, tail = [], None
            for piece, done in pieces():
                if piece:
                    text.append(piece)
                elif done is not None:
                    tail = done
            d, full = tail
            stop_hit = d.get("stop_sequence")
            body_text = prompt + full + suffix if echo and suffix else (prompt + full if echo else full)
            out = {"id": self.live.id, "object": "text_completion", "created": int(time.time()),
                   "model": self.svc.model,
                   "choices": [{"index": 0, "text": body_text, "finish_reason": finish_reason(d["finish"]),
                                "stop_reason": stop_hit}],
                   "usage": {"prompt_tokens": d["prompt_tokens"], "completion_tokens": d["completion_tokens"],
                             "total_tokens": d["prompt_tokens"] + d["completion_tokens"]}}
            return self._json(200, out)
        self._sse()
        head = prompt if echo else ""                  # with echo the prompt leads the stream and the suffix closes it
        tail = suffix if echo and suffix else ""
        try:
            for piece, done in pieces():
                if piece:
                    self.wfile.write(b"data: " + json.dumps(chunk(head + piece)).encode() + b"\n\n")
                    head = ""
                elif done is not None:
                    d, full = done
                    last = chunk(head + tail, finish=finish_reason(d["finish"]))
                    last["choices"][0]["stop_reason"] = d.get("stop_sequence")
                    last["usage"] = {"prompt_tokens": d["prompt_tokens"], "completion_tokens": d["completion_tokens"],
                                     "total_tokens": d["prompt_tokens"] + d["completion_tokens"]}
                    self.wfile.write(b"data: " + json.dumps(last).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    self.wfile.write(b": keep-alive\n\n")
                self.wfile.flush()
        except ClientGone:
            pass

    def _kobold_generate(self, req):
        """KoboldCpp's POST /api/v1/generate (sync) and /api/extra/generate/stream (SSE): the horde worker's
        text API.  The prompt continues raw; the samplers are the horde set (rep_pen, top_a, tfs, typical,
        dynatemp, smoothing, xtc; mirostat is refused).  `stop_sequence` strings end the generation and are
        left out of the text, as koboldcpp's `trim_stop` (its default, true) has them; with `trim_stop`
        false the stop string that ended the generation is the text's end."""
        kobold_stream = self.path.split("?")[0].rstrip("/") == "/api/extra/generate/stream"
        prompt = req.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("prompt: a string")
        max_new = _checked_max_tokens(req, "max_length")
        sampling = self._sampling_from_raw(req, kobold=True)
        spec = self._request_grammar(req)
        if spec is not None:
            sampling[GRAMMAR_KEY] = dict(spec, think=False)      # held from the first generated token
        stop = req.get("stop_sequence")
        if stop is not None and (not isinstance(stop, list) or not all(isinstance(x, str) for x in stop)):
            raise ValueError("stop_sequence: a list of strings")
        if stop:
            sampling["stop"] = stop
            stop_strings(sampling)
        trim_stop = req.get("trim_stop")
        if trim_stop is not None and not isinstance(trim_stop, bool):
            raise ValueError("trim_stop: true or false")
        self._open_live("kcpp-" + uuid.uuid4().hex[:24], req)
        self._take_turn(kobold_stream, prompt=prompt)
        self.svc.load()
        ctx = self.svc.engine.max_context
        if ctx <= 0:
            ctx = getattr(self.svc.engine, "known_ctx", 0)
        unset = max_new <= 0
        if unset:
            max_new = max(0, ctx - CTX_SLACK) if ctx else 4096
        prompt_text = PromptText(self.svc.tok, prompt, (), clip=unset or self.svc.fit_max_tokens)
        prompt_text.max_new = max_new
        cancel = self._client_cancel()

        pieces = []

        def kept_stop(done):
            """The stop string the text keeps: koboldcpp leaves it in only with trim_stop false."""
            return (done.get("stop_sequence") or "") if trim_stop is False else ""

        def collect():
            text, done = [], None
            for kind, x in self.svc.run_raw(prompt_text, max_new, sampling, cancel,
                                            session=self._session_id(req), live=self.live, pin_session=self._pin_session()):
                if kind == "piece":
                    text.append(x)
                elif kind == "done":
                    done = x
            return "".join(text), done

        if not kobold_stream:
            text, done = collect()
            return self._json(200, {"results": [{"text": text + kept_stop(done)}]})
        self._sse()
        try:
            for kind, x in self.svc.run_raw(prompt_text, max_new, sampling, cancel,
                                            session=self._session_id(req), live=self.live, pin_session=self._pin_session()):
                if kind == "piece":
                    pieces.append(x)
                    self.wfile.write(b"data: " + json.dumps({"token": x}).encode() + b"\n\n")
                elif kind == "ping":
                    self.wfile.write(b": keep-alive\n\n")
                elif kind == "done":
                    text = "".join(pieces) + kept_stop(x)
                    self.wfile.write(b"data: " + json.dumps({"text": text, "events": None,
                                                             "finish_reason": x["finish"]}).encode() + b"\n\n")
                self.wfile.flush()
        except ClientGone:
            pass

    def _tokenize(self, req):
        """llama.cpp's /tokenize: the model's token ids for `content`, special-token text read as its token unless
        `parse_special` is false."""
        content, parse = req.get("content"), req.get("parse_special", True)
        if not isinstance(content, str):
            raise ValueError("content: a string")
        if not isinstance(parse, bool):
            raise ValueError("parse_special: true or false")
        self._json(200, {"tokens": self.svc.tok.encode(content, parse_special=parse)})

    def _detokenize(self, req):
        """llama.cpp's /detokenize: the text of `tokens`, a list of the model's token ids."""
        ids = req.get("tokens")
        if not isinstance(ids, list) or not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in ids):
            raise ValueError("tokens: a list of token ids")
        try:
            text = self.svc.tok.decode(ids)
        except (IndexError, KeyError):
            raise ValueError("tokens: an id outside the model's vocabulary") from None
        self._json(200, {"content": text})

    def _apply_template(self, req):
        """llama.cpp's /apply-template: render the chat template for `messages` (and optional `tools`,
        `reasoning_effort`, `chat_template_kwargs`, etc.) without generating or taking a slot."""
        messages, tools, kw = openai_to_messages(req, self.svc.dialect.late_system)
        tools, _ = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)
        check_format(req.get("response_format"))
        kw.update(self.svc.dialect.format_kwargs(req.get("response_format")))
        prompt = self.svc.render_text(messages, tools, self.svc.thinking_kwargs(kw))[0]
        self._json(200, {"prompt": prompt})

    def _count_tokens(self, req):
        """Anthropic's token count: include visual rows without generating a reply."""
        messages, tools, kw = anthropic_to_messages(req, self.svc.anthropic_think_unasked, self.svc.dialect.late_system)
        tools, force = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)   # same 400 as the request itself ("none": no tools)
        stop_strings(req)                                 # same 400 as the request itself
        kw.update(self.svc.dialect.format_kwargs(anthropic_format(req)))   # a schema the prompt states is counted
        if media := media_of(messages):
            self._take_turn()
            count = self.svc.count_media_tokens(messages, tools, kw, force, self._image_access(), media)
        else:
            count = len(self.svc.encode_prompt(messages, tools, kw, force=force))
        self._json(200, {"input_tokens": count})
