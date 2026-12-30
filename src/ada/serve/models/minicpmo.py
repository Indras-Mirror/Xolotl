"""The MiniCPM-o dialect: Qwen3.5's chat with a picture form of its own. Its template writes `(<image>./</image>)` for a picture; the release's processor
puts the picture's number and its rows there. An overview, the detail parts and the marks between them are one block of rows here (model/image_sheet.hpp),
which the engine fills in."""
from __future__ import annotations

from serve.models.qwen import Qwen, _Renderer as QwenRenderer

PICTURE = "(<image>./</image>)"
VIDEO = "\U000F0DF0"                     # stands for a video in the rendered text; the template itself refuses one
AUDIO = "\U000F0DF1"                     # stands for a sound clip in the rendered text


def is_minicpmo_template(source: str) -> bool:
    return PICTURE in source


class _Renderer(QwenRenderer):
    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        messages = [self._omni(m) for m in messages]
        text = super().render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)
        head, *rest = text.split(PICTURE)
        return head + "".join(f"<image_id>{i}</image_id>{MiniCPMO.image_pad}{part}" for i, part in enumerate(rest))

    @staticmethod
    def _omni(m):
        """A message with a video or a sound clip is written as the release's omni form: its parts with nothing between them (the template puts a
        newline between two parts). The video's frames, its sound, and a sound clip stand side by side with what follows them."""
        content = m.get("content")
        if not isinstance(content, list) or not any(isinstance(p, dict) and p.get("type") in ("video", "audio") for p in content):
            return m
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "video":
                parts.append(VIDEO)
            elif isinstance(p, dict) and p.get("type") == "audio":
                parts.append(AUDIO)
            elif isinstance(p, dict) and p.get("type") == "image":
                parts.append(PICTURE)
            elif isinstance(p, dict) and p.get("text") is not None:
                parts.append(p["text"])
        return {**m, "content": [{"type": "text", "text": "".join(parts)}]}


class MiniCPMO(Qwen):
    name = "minicpmo"
    image_start = ""                    # every pad the template writes is a picture's: the server expands it to its rows
    video_marker = VIDEO
    audio_marker = AUDIO
    hears_video = True                  # the engine takes a video's sound beside its pictures
    stop_texts = (*Qwen.stop_texts, "<|tts_eos|>")   # the release cuts a reply at this, the end of the spoken text

    def template(self, source):
        super().template(source)
        return _Renderer(source)

    def video_text(self, times, rows, sound=None):
        """As the release's omni form: each picture, then the sound from its moment to the next one's, nothing between them; without sound the pictures
        a line each. A picture's own marks are among its rows."""
        if not sound:
            return "\n".join([self.video_pad * rows] * len(times))
        return "".join(self.video_pad * rows + (f"<|audio_start|>{self.video_pad * n}<|audio_end|>" if n else "") for n in sound)

    def audio_text(self, rows):
        """A sound clip as the release's processor writes it: <|audio_start|>, a row's token each (the video pad stands for a sound row's
        embedding here, as in a video's sound), <|audio_end|>."""
        return f"<|audio_start|>{self.video_pad * rows}<|audio_end|>"

    def reply_tts_lead(self, media, kwargs):
        """The release's tts template: a message with sound and thinking off ends its reply header with <|tts_bos|> (its template's
        `use_tts_template`). With thinking on the header is the thinking's and the token does not come."""
        sound = any("<|audio_start|>" in text for text in media)
        return "<|tts_bos|>" if sound and kwargs.get("enable_thinking", True) is False else ""

    def template_kwargs(self, kwargs):
        """Its template closes the thinking unless `enable_thinking` is true; the server reads a request that says nothing, or names an effort, as one
        that thinks, and its parser waits for the thought. So it is always said."""
        kwargs = super().template_kwargs(kwargs)
        return {**kwargs, "enable_thinking": kwargs.get("enable_thinking", True) is not False}
