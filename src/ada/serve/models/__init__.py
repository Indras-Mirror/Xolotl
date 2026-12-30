"""Per-model chat dialects: how a model's prompt is rendered, its output parsed and its turn ended.

The server picks one from the model file's architecture; a file of an unknown architecture is refused.
"""
from __future__ import annotations

from serve import frontend


CHAT_PROTOCOL_KEY = "tokenizer.chat_protocol"      # the pack's gguf_kv key naming the protocol its chat is written in
PROTOCOL_PRETOKENIZERS = {"qwen4": "qwen4"}         # a pre-tokenizer only one chat protocol's models use -> that protocol


def chat_protocol(kv: dict) -> str | None:
    """The protocol a pack's chat is written in, from its gguf_kv: CHAT_PROTOCOL_KEY, else the one its pre-tokenizer
    implies (a pack converted without the key: Qwen4's tokenizer is only Qwen4's)."""
    return kv.get(CHAT_PROTOCOL_KEY) or PROTOCOL_PRETOKENIZERS.get(kv.get("tokenizer.ggml.pre"))


class Dialect:
    name = ""
    uses_template_source = True             # template() reads the supplied Jinja source
    stop_texts: tuple[str, ...] = ()        # texts that end the model's turn
    reasoning_close = ""                    # closes thinking the model left open, or that repeats one token
    reasoning_wrap_up = ""                  # closes thinking that reached its budget: a short wrap-up, then the close
    answer_lead = ""                        # opens the next block after reasoning_close when no tool call is forced
    reasoning_ban = ""                      # token text banned via logit_bias after a forced close so thinking cannot reopen
    forced_call_ends_reply = False          # a named tool_choice ends the reply after its one call
    nothink_lead = ""                       # text between a no-thinking prompt and a forced call's opening
    call_newlines = 2                       # newlines the model writes between its thinking and a call
    image_pad = "<|image_pad|>"             # the prompt token that stands for one row of an image's embeddings
    image_start = "<|vision_start|>"        # the token an image's pad run follows ("" : every pad is an image row)
    video_pad = ""                          # the prompt token for one row of a video group ("": the model reads no video)
    video_marker = ""                       # what the template writes for a video, replaced by video_text
    hears_video = False                     # the engine takes a video's sound beside its pictures (video_text gets its rows as `sound`)
    video_max_tokens = 0                    # one video's merged tokens when --video-max-tokens is not given (0: the server's)
    in_engine_vision = False                # the image encoder always lives in the engine (only --vision dynamic)
    vision_layers_key = ""                  # metadata for encoders stored with the text tensors instead of vision/mmproj
    effort_turn = ""                        # a trailing turn that states the reasoning effort ("{}" for its text)
    marked_controls: tuple[str, ...] = ()   # control tokens the reply parser reads by id, as the Detokenizer's marks
    thinks_in_blocks = False                # its thinking is a block of its reply: the grammar is told when it is off
    closes_message_for_call = False         # a reply of messages: a forced call after an open text message first closes it
    grammar_bans_thinking = False           # thinking off: a request's grammar is told, so its think tag never opens
    minimal_effort = False                  # the template has a `minimal` level (else minimal is thinking off)
    none_effort = False                     # the template has a `none` level that still opens a short thinking block
    late_system = False                     # a system message after the first keeps its role (else it is sent as the user's)
    # what the model's template does with a conversation, as llama.cpp's /props `chat_template_caps` names it
    caps = {"supports_tool_calls": False, "supports_parallel_tool_calls": False, "supports_reasoning_effort": False,
            "supports_system_role": False, "supports_preserve_reasoning": False}

    def template_kwargs(self, kwargs: dict) -> dict:
        """The frontend's template kwargs as this model's template names them: `preserve_reasoning` (keep earlier
        turns' thinking in the prompt) becomes the template's own switch."""
        if "preserve_reasoning" not in kwargs:
            return kwargs
        out = dict(kwargs)
        out["preserve_thinking"] = out.pop("preserve_reasoning")
        return out

    def format_kwargs(self, response_format) -> dict:
        """Template kwargs for a request's JSON response format (the chat path's shape; None for text): none, unless
        the model's prompt states the schema."""
        return {}

    def effort_level(self, level):
        """The frontend's reasoning level (low, medium, high, max or a number) as this model's template takes it."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return "xhigh" if level in ("high", "max") else level

    def template(self, source: str):
        """The prompt renderer: an object with `render(messages, tools=, add_generation_prompt=, **kwargs)` and
        `source`. `source` is the model's exported template text, which a dialect may ignore."""
        raise NotImplementedError

    def parser(self, thinking: bool, tools: list[dict] | None, stream_tools: bool = True):
        """An incremental output parser: `feed(text)` and `finish()` return events; `state` and `buf` tell the
        server where it is."""
        raise NotImplementedError

    def parser_for_prompt(self, prompt, tokenizer, thinking, tools, stream_tools=True, grammar=None):
        """Start a parser for a rendered prompt; some templates may have already opened the reasoning channel."""
        return self.parser(thinking, tools, stream_tools=stream_tools)

    def literal_tags(self, controls) -> dict[str, str]:
        """Texts that stay plain text inside a message, with the private-use mark standing for each while the
        prompt is rendered."""
        raise NotImplementedError

    def image_ids(self, tok, pad: int, rows: int) -> list[int]:
        """The prompt ids for one picture in place of its pad: by default its run of `rows` pads."""
        return [pad] * rows

    def video_text(self, times: list[float], rows: int) -> str:
        """The prompt text for a video in place of video_marker: per two-frame group its time (seconds) and its run of
        `rows` video pads."""
        raise NotImplementedError

    audio_marker = ""                       # what the template writes for a sound clip, replaced by audio_text

    def audio_text(self, rows: int) -> str:
        """The prompt text for a sound clip in place of audio_marker: its `rows` sound pads with the sound block's marks."""
        raise NotImplementedError

    def reply_tts_lead(self, media: list[str], kwargs: dict) -> str:
        """The template text that ends a reply's header when a message holds sound (MiniCPM-o's `<|tts_bos|>`, as its tts
        template writes it with thinking off); "" for a model without one. `media`: the text each video and sound clip was given."""
        return ""

    def forced_opening(self, name: str | None) -> str:
        """The text that opens a call to tool `name` (None: any tool), for a forced tool choice."""
        raise NotImplementedError


def dialect_for(arch: str | None, template: str | None = None, protocol: str | None = None) -> Dialect:
    """The dialect of a model file's architecture; None (no file: the mock engine) is the plain chat-template one. Qwen4's
    and Qwen3.5's are both architecture qwen4exp: the pack's chat `protocol` (its metadata, CHAT_PROTOCOL_KEY)
    says Qwen4's, else the model's own chat `template` does by what it writes."""
    if arch == "deepseek41":
        from serve.models.deepseek41 import DeepSeek41
        return DeepSeek41()
    if arch == "gemma4":
        from serve.models.gemma4 import Gemma4
        return Gemma4()
    if arch == "ernie55":
        from serve.models.ernie55 import Ernie55
        return Ernie55()
    if arch in ("glm5next", "glm5-next"):
        from serve.models.glm5next import Glm5Next
        return Glm5Next()
    if arch in ("hy4flash", "hy_v4_flash"):
        from serve.models.hy4flash import Hy4Flash
        return Hy4Flash()
    if arch == "mistral5":
        from serve.models.mistral5 import Mistral5
        return Mistral5()
    if arch == "museglimmer":
        from serve.models.museglimmer import MuseGlimmer
        return MuseGlimmer()
    if arch == "inkling2":
        from serve.models.inkling2 import Inkling2
        return Inkling2()
    if arch in ("qwen4exp", "qwen35", "qwen35moe", None):
        from serve.models.qwen import Qwen
        from serve.models.qwen4 import QWEN4_PROTOCOL, Qwen4, is_qwen4_template
        if protocol == QWEN4_PROTOCOL or (template is not None and is_qwen4_template(template)):
            return Qwen4()
        from serve.models.minicpmo import MiniCPMO, is_minicpmo_template
        return MiniCPMO() if template is not None and is_minicpmo_template(template) else Qwen()
    raise ValueError(f"no dialect for architecture {arch!r}")
