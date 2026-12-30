"""The MiniCPM-o dialect: Qwen3.5's chat with a picture form of its own. Its template writes `(<image>./</image>)` for a picture; the release's processor
puts the picture's number and its rows there. An overview, the detail parts and the marks between them are one block of rows here (model/image_sheet.hpp),
which the engine fills in."""
from __future__ import annotations

from serve.models.qwen import Qwen, _Renderer as QwenRenderer

PICTURE = "(<image>./</image>)"


def is_minicpmo_template(source: str) -> bool:
    return PICTURE in source


class _Renderer(QwenRenderer):
    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        text = super().render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)
        head, *rest = text.split(PICTURE)
        return head + "".join(f"<image_id>{i}</image_id>{MiniCPMO.image_pad}{part}" for i, part in enumerate(rest))


class MiniCPMO(Qwen):
    name = "minicpmo"
    image_start = ""                    # every pad the template writes is a picture's: the server expands it to its rows
    video_pad = video_marker = ""       # a video goes through the live conversation, or as pictures

    def template(self, source):
        super().template(source)
        return _Renderer(source)

    def template_kwargs(self, kwargs):
        """Its template closes the thinking unless `enable_thinking` is true; the server reads a request that says nothing, or names an effort, as one
        that thinks, and its parser waits for the thought. So it is always said."""
        kwargs = super().template_kwargs(kwargs)
        return {**kwargs, "enable_thinking": kwargs.get("enable_thinking", True) is not False}
