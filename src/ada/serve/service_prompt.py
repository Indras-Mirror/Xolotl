"""A request's prompt: rendering, thinking switches, encoding, images and video, fitting, and its progress lines."""
from __future__ import annotations

import time
from pathlib import Path

from serve.engine.errors import EngineStarting, ModelBusy
from serve.frontend import EFFORT_TIERS, effort_kwargs, images_of, mark_think_literals, media_of, unmark_think_literals
from serve.prompt import CTX_SLACK, PromptText, log_shortening, overflow_error, room_error
from serve.engine.image_source import AUDIO as AUDIO_KIND, USAGE as IMAGE_USAGE, VIDEO as VIDEO_KIND, ImageRefused
from serve.engine.vision import IMAGE_WAITING_BYTES, VIDEO_REQUEST_BYTES, AudioRows, VideoRows
from serve.service_core import EFFORT_TEXT, LIVE_EVERY_S, LIVE_MIN_S, READ_PRINT_EVERY, _refuse_images, slot_tag


def continued_reply(messages, thinking: bool) -> tuple[list, str]:
    """(the messages to render, the begun reply): a conversation that ends with the assistant's own text, no calls in it,
    with thinking off, asks the model to go on writing that reply (llama.cpp's prefill), so the last message is no turn of
    its own but the start of the reply after its header.  Anything else renders as it is, with no begun reply.  Thinking
    on is left alone: the reply's header opens the thinking, and a begun answer has no place before it."""
    if not messages or thinking:
        return messages, ""
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "assistant" or last.get("tool_calls"):
        return messages, ""
    content = last.get("content")
    if isinstance(content, list):
        if not all(isinstance(p, dict) and p.get("type") in ("text", "output_text", None) for p in content):
            return messages, ""
        content = "".join(str(p.get("text") or "") for p in content)
    if not isinstance(content, str):
        return messages, ""
    return list(messages[:-1]), str(content)


class ServicePrompt:
    """Service's prompt work: render and encode a request, place its media, fit it, note it and report progress."""

    def template_args(self, kwargs) -> dict:
        """The request's template kwargs as the model's template takes them."""
        kwargs = self.minimal_off(kwargs)
        if kwargs.get("reasoning_effort") not in (None, ""):
            kwargs = dict(kwargs, reasoning_effort=self.dialect.effort_level(kwargs["reasoning_effort"]))
        return self.dialect.template_kwargs(kwargs)

    def effort_tiers(self) -> tuple[list[str], str | None]:
        """(supported efforts, default effort) of this model, read from what its template does with each. Every client
        tier (`EFFORT_TIERS`, highest first) and `none` takes the request's path (`effort_kwargs`, `thinking_kwargs`,
        `render_text`) on a probe conversation; tiers that render the same prompt are one level, named by the dialect's
        resolved tier name where it is a client tier (else the highest client tier that reaches it). `minimal` is
        thinking off, so not a level, where the template has no such level; a tier the template refuses is not listed,
        and `none` comes last. The default is the level a request naming no effort renders as (the server's
        `--reasoning-effort` when set): `none` when it is thinking off, `None` for a model with no effort levels."""
        if not self.dialect.caps["supports_reasoning_effort"]:
            return ["none"], None
        key = (self.template, self.dialect, self.reasoning_effort)
        if self._effort_probe is not None and self._effort_probe[0] == key:
            return self._effort_probe[1]
        probe = [{"role": "user", "content": "hi"}]

        def request(spelling) -> tuple[dict, str | None]:
            """The kwargs a request naming `spelling` renders with, and that prompt (None: the template refuses it)."""
            kwargs = self.thinking_kwargs(effort_kwargs(spelling) if spelling else {})
            try:
                return kwargs, self.render_text(probe, None, kwargs)[0]
            except ValueError:
                return kwargs, None
        levels: dict[str, str] = {}                  # rendered prompt -> the dialect's own tier name (highest first)
        for tier in EFFORT_TIERS:
            kwargs, rendered = request(tier)
            if rendered is not None and kwargs.get("enable_thinking") is not False:
                eff = kwargs.get("reasoning_effort")
                native = self.dialect.effort_level(eff) if eff not in (None, "") else tier
                label = native if isinstance(native, str) and native in EFFORT_TIERS else tier
                levels.setdefault(rendered, label)
        kwargs, rendered = request(None)
        default = "none" if kwargs.get("enable_thinking") is False else levels.get(rendered)
        # a template whose `none` still thinks (`none_effort`) and renders what a listed tier renders, as Mistral 5's does (it has no
        # switch: `none` asks for `low`), has no thinking-off level to list
        none_same = self.dialect.none_effort and request("none")[1] in levels
        if none_same and default == "none":
            default = levels[request("none")[1]]
        result = ([*levels.values(), *([] if none_same else ["none"])], default)
        self._effort_probe = (key, result)
        return result

    def supported_efforts(self) -> list[str]:
        return self.effort_tiers()[0]

    def default_effort(self) -> str | None:
        return self.effort_tiers()[1]

    def reasoning_entry(self) -> dict:
        """The `reasoning` object of this model's row in /v1/models."""
        supported, default = self.effort_tiers()
        return {"supported_efforts": supported, "default_effort": default}

    def render_prompt(self, messages, tools, kwargs) -> str:
        """Render the template. With `effort_end`, a non-default effort is rendered as the default up to the answer
        (same prefix, cache kept) and follows as a short system turn right before it."""
        kwargs = self.template_args(kwargs)
        effort = kwargs.get("reasoning_effort")
        off = kwargs.get("enable_thinking") is False
        if not self.effort_end or not self.dialect.effort_turn or (not off and effort in (None, "", "xhigh", "high")):
            return self.template.render(messages, tools=tools, **kwargs)
        base = {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
        history = self.template.render(messages, tools=tools, add_generation_prompt=False, **base)
        full = self.template.render(messages, tools=tools, add_generation_prompt=True, **kwargs)
        mine = self.template.render(messages, tools=tools, add_generation_prompt=False, **kwargs)
        if not full.startswith(mine):                  # a template that cannot be split: render as asked
            return full
        tail = "" if off else self.dialect.effort_turn.format(EFFORT_TEXT.get(effort, EFFORT_TEXT["medium"]))
        return history + tail + full[len(mine):]

    def render_text(self, messages, tools, kwargs) -> tuple[str, list, list]:
        """(prompt, plain, cuts): the rendered prompt, the character spans in it where special-token text stays plain
        text, and the offsets where tokenizing starts afresh. A template of segments (a model's own encoder) says both:
        its data segments are text, and each segment is tokenized on its own as the model's tokenizer does. Otherwise
        think tags and control-token text inside messages are text, only the template's own are special, and the
        prompt is tokenized whole.
        A reply the request has begun (continued_reply) follows the reply's header as plain text, tokenized afresh from
        its start as the model's own reply would be: the model goes on writing it."""
        messages, lead = continued_reply(messages, self.thinking_on(kwargs))
        segmented = getattr(self.template, "render_spans", None)
        if segmented is not None:
            prompt, plain, cuts = segmented(messages, tools=tools, **self.template_args(kwargs))
        else:
            marked, marked_tools, changed = mark_think_literals(messages, tools, self.literals)
            prompt = self.render_prompt(marked, marked_tools, kwargs)
            prompt, plain = unmark_think_literals(prompt, self.literals) if changed else (prompt, [])
            cuts = []
        if not lead:
            return prompt, plain, cuts
        start = len(prompt)
        return prompt + lead, list(plain) + [(start, start + len(lead))], list(cuts) + ([start] if start else [])

    def thinking_on(self, kwargs: dict, force=None) -> bool:
        """Whether the reply may open a thinking block. A request's thinking off bans it, except on a template with
        its own `none` level (Inkling 2): there the level turns thinking down and the model still opens a short block,
        so banning the block as well changes the reply (a call turn opens as text and ends, #980). When a forced tool
        call is already prefilled onto the prompt with thinking off, the reply starts inside that call, not thinking."""
        if kwargs.get("enable_thinking", True) is not False:
            return True
        if force:
            return False
        return self.dialect.none_effort

    def minimal_off(self, kwargs: dict) -> dict:
        """`minimal` as thinking off, for a template without that level."""
        if kwargs.get("reasoning_effort") != "minimal" or self.dialect.minimal_effort:
            return kwargs
        return {**{k: v for k, v in kwargs.items() if k != "reasoning_effort"}, "enable_thinking": False}

    def thinking_kwargs(self, kwargs: dict) -> dict:
        """The request's template kwargs, with the server's default effort when it names no effort and no thinking
        switch (a request's budget already named a level); `minimal` is thinking off for a template without that level."""
        kwargs = self.minimal_off(kwargs)
        if self.reasoning_effort is None or "reasoning_effort" in kwargs or "enable_thinking" in kwargs:
            return kwargs
        return {**kwargs, **effort_kwargs(self.reasoning_effort)}

    def encode_prompt(self, messages, tools, kwargs, videos=None, force=None, sounds=None) -> list[int]:
        """The rendered, tokenized prompt (see render_text). `videos`: the text standing for each video in prompt order, and
        `sounds`: the same for each sound clip, put in place of the template's markers before the prompt is tokenized, so its
        timestamps are tokenized with the text around them as the reference processor's are. `force` (frontend.forced_call):
        with thinking off, the forced call's opening ends the prompt, as a generation reads it."""
        kwargs = self.thinking_kwargs(kwargs)
        prompt, plain, cuts = self.render_text(messages, tools, kwargs)
        if videos is not None:
            prompt, plain, cuts = self._splice_videos(prompt, plain, cuts, videos)
        if sounds is not None:
            prompt, plain, cuts = self._splice_videos(prompt, plain, cuts, sounds, self.dialect.audio_marker)
        prompt += self.dialect.reply_tts_lead([*(videos or []), *(sounds or [])], kwargs)
        if not plain and not cuts:
            ids = self.tok.encode(prompt, parse_special=True)
        else:
            ids = self.tok.encode(prompt, parse_special=True, plain=plain, cuts=cuts)
        if force and kwargs.get("enable_thinking", True) is False:
            ids = ids + self.tok.encode(self.dialect.nothink_lead + force, parse_special=True)
        return ids

    def _splice_videos(self, prompt: str, plain: list, cuts: list, videos: list[str], marker: str | None = None) -> tuple[str, list, list]:
        """Each of the template's video (or sound clip) markers replaced by its video's text, in order; the plain spans and
        cuts after each move with it. A marker inside message text is plain text, not a video's (render_text marked it)."""
        marker = self.dialect.video_marker if marker is None else marker
        found, at = [], 0
        while (j := prompt.find(marker, at)) >= 0:
            if not any(a < j + len(marker) and j < b for a, b in plain):
                found.append(j)
            at = j + 1
        if len(found) != len(videos):
            _refuse_images("the prompt and its videos do not match")
        out, at = [], 0
        for j, text in zip(found, videos):
            out += [prompt[at:j], text]
            at = j + len(marker)
        out.append(prompt[at:])
        growth = [(j, len(text) - len(marker)) for j, text in zip(found, videos)]

        def moved(a):
            return a + sum(d for j, d in growth if j < a)
        return "".join(out), [(moved(a), b + moved(a) - a) for a, b in plain], [moved(c) for c in cuts]

    def video_on(self) -> bool:
        """Video input works: image input is on, the model reads video and its encoder found FFmpeg."""
        if self.vision is None or not self.dialect.video_pad:
            return False
        state = getattr(self.vision, "video_state", lambda: None)()
        return bool(state) and state.startswith("on")

    def _check_videos(self, items) -> None:
        """Refuse, before anything is read, a request whose videos cannot reach the prompt; the sampling a part asks
        for must be in range."""
        if self.vision is None:
            _refuse_images("this server was started without image input (--vision), so it cannot read videos")
        if not self.dialect.video_pad:
            _refuse_images("this model reads no video")
        for item in items:
            if item["role"] == "system":
                _refuse_images("a system prompt cannot hold a video")
            if item["role"] == "tool":
                _refuse_images("a tool result cannot hold a video")
            if not item.get("source"):
                _refuse_images(VIDEO_KIND.usage)
            fps, frames = item.get("fps"), item.get("max_frames")
            if fps is not None and (isinstance(fps, bool) or not isinstance(fps, (int, float)) or not 0 < fps <= 60):
                _refuse_images(f"a video's fps must be a number above 0 and at most 60, not {fps!r}")
            if frames is not None and (isinstance(frames, bool) or not isinstance(frames, int) or not 4 <= frames <= 768):
                _refuse_images(f"a video's max_frames must be a whole number from 4 to 768, not {frames!r}")

    def _video_state_check(self) -> None:
        """Refuse the video when the encoder process reads none (no FFmpeg found); the reason is its own."""
        state = getattr(self.vision, "video_state", lambda: None)() or "off its encoder has not said whether it reads video"
        if not state.startswith("on"):
            _refuse_images("this server cannot read video: " + state[4:].strip())

    def _check_audios(self, items) -> None:
        """Refuse, before anything is read, a request whose sound clips cannot reach the prompt."""
        if self.vision is None:
            _refuse_images("this server was started without image input (--vision), so it cannot read sound clips")
        if not self.dialect.audio_marker:
            _refuse_images("this model reads no sound clips")
        for item in items:
            if item["role"] == "system":
                _refuse_images("a system prompt cannot hold a sound clip")
            if item["role"] == "tool":
                _refuse_images("a tool result cannot hold a sound clip")
            if not item.get("source"):
                _refuse_images(AUDIO_KIND.usage)

    def prepare(self, messages, tools, kwargs, max_new=None, force=None, image_access=None):
        """Return (ids, thinking, max_new); an unset or non-positive max_new means the rest of the context.
        `force` (frontend.forced_call): the opening of the call the reply must make.  Without thinking it ends the
        prompt; with thinking, run() writes it once the thinking is over.  `image_access`: what this request's
        connection may name as an image; without one, the remote policy."""
        self.embeddings.path = None
        kwargs = self.thinking_kwargs(kwargs)
        try:
            return self._prepare(messages, tools, kwargs, max_new, force, image_access or self.image_sources)
        except BaseException:
            if self.embeddings.path:
                Path(self.embeddings.path).unlink(missing_ok=True)
                self.embeddings.path = None
            raise

    def _prepare_text(self, messages, tools, kwargs, max_new, force):
        """The text path: the engine tokenizes, so the server sends the rendered prompt as it is and settles the
        answer cap with the engine (clip: cut to the room the context leaves)."""
        text, plain, cuts = self.render_text(messages, tools, kwargs)
        tail = self.dialect.nothink_lead + force if force and kwargs.get("enable_thinking", True) is False else ""
        ctx = self.engine.max_context
        if ctx <= 0:
            if getattr(self.engine, "starting", False):
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
            ctx = getattr(self.engine, "known_ctx", 0)
            if ctx <= 0:
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
        unset = max_new is None or max_new <= 0
        if unset:
            max_new = ctx - CTX_SLACK
        prompt = PromptText(self.tok, text + tail, plain, tail, clip=unset or self.fit_max_tokens, cuts=cuts)
        prompt.max_new = max_new
        if self.fit_max_tokens and not unset:
            prompt.asked_max_new = max_new
        return prompt, self.thinking_on(kwargs, force), max_new

    def _check_images(self, messages, images) -> None:
        """Refuse, before rendering, a request whose images cannot reach the prompt."""
        if self.vision is None:
            _refuse_images("this server was started without image input (--vision), so it cannot read images")
        if images_of(m for m in messages if m.get("role") == "system"):
            _refuse_images("a system prompt cannot hold an image")
        if not all(images):
            _refuse_images(IMAGE_USAGE)

    def count_media_tokens(self, messages, tools, kwargs, force, image_access, media):
        """Count even an over-context prompt. No generation will consume the embeddings."""
        self.embeddings.path = None
        try:
            return len(self._prompt_ids(messages, tools, self.thinking_kwargs(kwargs), force, image_access, media))
        finally:
            if self.embeddings.path:
                Path(self.embeddings.path).unlink(missing_ok=True)
                self.embeddings.path = None

    def _prepare(self, messages, tools, kwargs, max_new, force, image_access):
        media = media_of(messages)
        if not media and getattr(self.engine, "takes_text", False):
            return self._prepare_text(messages, tools, kwargs, max_new, force)
        ids = self._prompt_ids(messages, tools, kwargs, force, image_access, media)
        return self._fit(ids, kwargs, max_new, force=force)

    def _prompt_ids(self, messages, tools, kwargs, force, image_access, media):
        images = [item["source"] for item in media if item["type"] == "image"]
        videos = [item for item in media if item["type"] == "video"]
        audios = [item for item in media if item["type"] == "audio"]
        if images:
            self._check_images(messages, images)
        if videos:
            self._check_videos(videos)
        if audios:
            self._check_audios(audios)
        results, spliced, sounds = [], None, None
        if media:
            results = self._encode_media(media, images, videos, image_access)
            # each video's (and sound clip's) marker becomes its groups' text before the prompt is tokenized
            spliced = [self.dialect.video_text(r.times, r.rows, **({"sound": r.sound} if r.sound else {})) for r in results if isinstance(r, VideoRows)] if videos else None
            sounds = [self.dialect.audio_text(r.rows) for r in results if isinstance(r, AudioRows)] if audios else None
        ids = self.encode_prompt(messages, tools, kwargs, spliced, force, sounds)
        if images:
            ids = self._expand_images(ids, [r for r in results if isinstance(r, int)])
        return ids

    def _expand_images(self, ids: list[int], counts: list[int]) -> list[int]:
        """Each image's pad expanded to one per image token; a pad not after <|vision_start|> is message text."""
        pad = self.tok.encode(self.dialect.image_pad, parse_special=True)[0]
        start = self.tok.encode(self.dialect.image_start, parse_special=True)[0] if self.dialect.image_start else None
        literal = self.tok.encode(self.dialect.image_pad, parse_special=False)
        out, k = [], 0
        for j, t in enumerate(ids):
            if t == pad and (start is None or (j > 0 and ids[j - 1] == start)):
                if k == len(counts):                    # more markers than images
                    _refuse_images("the prompt and its images do not match")
                out += self.dialect.image_ids(self.tok, pad, counts[k])
                k += 1
            elif t == pad:
                out += literal
            else:
                out.append(t)
        if k != len(counts):
            _refuse_images("the prompt and its images do not match")
        return out

    def _fit(self, ids, kwargs, max_new, force=None):
        """(ids, thinking, max_new) with the answer cap settled against the context."""
        ctx = self.engine.max_context
        if ctx <= 0:
            if getattr(self.engine, "starting", False):   # starting, not an oversized prompt
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
            # a failed restart leaves max_context 0: use the last known context so run() can restart the engine
            ctx = getattr(self.engine, "known_ctx", 0)
            if ctx <= 0:
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
        room = ctx - CTX_SLACK - len(ids)
        if max_new is None or max_new <= 0 or (self.fit_max_tokens and room < 1):
            if room < 1:
                raise room_error(len(ids), ctx)
            max_new = room
        elif max_new > room:
            if not self.fit_max_tokens:
                raise overflow_error(len(ids), max_new, ctx)
            log_shortening(max_new, room, len(ids), ctx)
            max_new = max(1, room)          # fit_max_tokens: shorten rather than 400
        return ids, self.thinking_on(kwargs, force), max_new

    def _note(self, n, evs, st=None, rate=None):
        with self.status_lock:
            s = self.status if st is None else st
            s["generated"] = n
            run_windows = getattr(self.engine, "window_stats", None)
            if run_windows is not None:                  # the run in progress: its windows are known at its end
                s["run_windows"], s["run_tokens"] = run_windows()
            if s.get("first_token") is None:
                s["first_token"] = time.time()
                # the read time as the engine's last progress line has it; its DONE line gives the exact one later
                progress = getattr(self.engine, "prompt_progress", None)
                pp = (progress() or {}) if callable(progress) else {}
                ms = pp.get("ms")
                s["prompt_ms"] = round(ms, 1) if isinstance(ms, (int, float)) else s.get("prompt_ms")
                # the reused prefix as the engine's RESUME line said it, until its DONE line gives it
                if s.get("reused") is None and isinstance(pp.get("cache"), int):
                    s["reused"] = min(pp["cache"], int(s.get("prompt_tokens") or pp["cache"]))
            (self.rate if rate is None else rate).append((time.time(), n))   # live rate window
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                s["tail"] = ((s.get("tail") or "") + (ev.text or ""))[-600:]

    def _slot_of(self, st) -> int | None:
        """The slot a running request holds, as the slot table shows it (the lowest free one, kept to its end).
        Call with status_lock held."""
        total = max(1, int(getattr(self.engine, "batch", 0) or 0))
        if st.get("slot") is None or st["slot"] >= total:
            taken = {o["slot"] for o, _ in self.live_reqs.values()
                     if o is not st and o.get("slot") is not None and o["slot"] < total}
            st["slot"] = next((i for i in range(total) if i not in taken), None)
        return st["slot"]

    def live_line(self, now: float) -> str | None:
        """One line for every request that is generating; None when none is."""
        with self.status_lock:
            reqs = [st for st, _ in self.live_reqs.values()] or ([self.status] if self.status.get("busy") else [])
            rows = []
            for st in sorted(reqs, key=lambda x: x.get("started") or 0):
                if not st.get("busy") or st.get("first_token") is None:
                    continue
                slot = self._slot_of(st)
                rows.append((-1 if slot is None else slot, dict(st)))
        if not rows:
            return None
        parts = []
        total: float | None = 0.0
        for slot, st in sorted(rows, key=lambda r: r[0]):
            seen = now - st["first_token"]
            rate = st["generated"] / seen if seen >= LIVE_MIN_S else None   # too soon after the first token for a rate
            # A partial sum would understate throughput while another slot warms up.
            total = total + rate if total is not None and rate is not None else None
            parts.append(f"{slot_tag(None if slot < 0 else slot)} tg={st['generated']}/{st.get('max_tokens')}"
                         + (f" {rate:.1f}t/s" if rate is not None else ""))
        speed = f"{total:.0f}t/s" if total is not None else "--"
        return "[server] live | " + " | ".join(parts) + f" | total {speed}"

    def _progress(self, last_print, every=1.0, st=None):
        """Print progress while a request runs: its prompt read, then the shared live line. The common case, nothing
        due, takes no lock and copies nothing: the two fields that decide it are plain scalar reads."""
        now = time.time()
        s = self.status if st is None else st
        if now - last_print < (READ_PRINT_EVERY if s.get("first_token") is None else every):
            return last_print
        if s.get("first_token") is None:
            with self.status_lock:
                cur = st if st is not None else self.status
                slot = self._slot_of(cur)
                prompt_tokens, started = cur.get("prompt_tokens", 0), cur.get("started", now)
            pr = getattr(self.engine, "progress", None)   # (position, prompt tokens); a reused prefix counts as read
            done = f"{pr[0]}/{pr[1]}" if pr and pr[1] else f"{prompt_tokens}"   # as read
            # the engine's average over the tokens it read for this request (a reused prefix is not in it)
            pp = getattr(self.engine, "prefill_tok_s_mean", None) if pr and pr[1] else None
            speed = f" {pp:.0f}t/s" if pp and pp > 0 else ""
            print(f"[server] {slot_tag(slot)} read  pp={done}{speed} {now - started:.0f}s", flush=True)
        else:
            with self.live_lock:
                due = now - self.live_at >= LIVE_EVERY_S
                if due:
                    self.live_at = now
            line = self.live_line(now) if due else None
            if line:
                print(line, flush=True)
        return now

    def _encode_media(self, media, images, videos, image_access) -> list:
        """The request's images, videos and sound clips read and encoded into one embeddings file in prompt order
        (self.embeddings.path); per item its result: an image's token count, a video's VideoRows, a clip's AudioRows."""
        if any(item["type"] in ("video", "audio") for item in media) and getattr(self.vision, "in_engine", False):   # the engine says whether it reads them
            with self.fifo:
                self.ensure_loaded()
        if videos:
            self._video_state_check()
        try:                                            # before the fifo: a slow source must not hold the turn
            read = iter(self.vision.read(images, image_access)) if images else iter(())
            datas, video_bytes = [], 0
            for item in media:
                if item["type"] == "image":
                    datas.append(next(read))
                elif item["type"] == "audio":
                    datas.append(self.vision.read_audio(item["source"], image_access))
                else:
                    data = self.vision.read_video(item["source"], image_access)
                    video_bytes += len(data)
                    if video_bytes > VIDEO_REQUEST_BYTES:
                        raise ValueError(f"the request's videos are larger than {VIDEO_REQUEST_BYTES >> 20} MiB")
                    datas.append(data)
        except ImageRefused as e:
            print(f"[server] error: {e.log_line}", flush=True)
            raise
        except ValueError as e:
            print(f"[server] error: {e}", flush=True)
            raise
        held = sum(len(d) for d in {id(d): d for d in datas}.values())
        with self.images_lock:
            if self.images_waiting + held > IMAGE_WAITING_BYTES:
                raise ModelBusy("too many images are waiting to be encoded; try again shortly")
            self.images_waiting += held
        try:
            # encode under the fifo: the encoder and a running engine must not use the GPU together
            with self.fifo:
                if getattr(self.vision, "in_engine", False) or self._vision_down():
                    self.ensure_loaded()
                try:
                    started = time.monotonic()
                    if not videos and not any(item["type"] == "audio" for item in media):
                        self.embeddings.path, results = self.vision.encode(datas)
                    else:
                        jobs = [(item["type"], data, {"max_tokens": self.video_max_tokens,
                                                      **{k: item[k] for k in ("fps", "max_frames") if k in item}}
                                 if item["type"] == "video" else None)
                                for item, data in zip(media, datas)]
                        self.embeddings.path, results = self.vision.encode_media(jobs)
                    ms = (time.monotonic() - started) * 1000
                except ValueError as e:                 # a refused image or video: the client gets the 400, the log says why
                    print(f"[server] error: {e}", flush=True)
                    raise
        finally:
            with self.images_lock:
                self.images_waiting -= held
        tokens = sum(r for r in results if isinstance(r, int))
        print(f"[server] images={len(images)} videos={len(videos)} image_tokens={tokens} "
              f"vision_mode={self.vision.mode} media_ms={ms:.1f}", flush=True)
        return results
