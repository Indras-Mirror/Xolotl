"""The Qwen dialect, every Qwen model's (the MoE Flash-Next and the dense hybrids): the model's Jinja chat template and
`<tool_call><function=...>` calls."""
from __future__ import annotations

from serve import frontend
from serve.models import Dialect
from serve.util.text import IM_END


class _Renderer(frontend.ChatTemplate):
    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        # The Qwen Jinja template serializes OpenAI tool objects; the frontend supplies bare functions.
        if tools:
            tools = [
                tool if tool.get("type") == "function" and isinstance(tool.get("function"), dict)
                else {"type": "function", "function": tool}
                for tool in tools
            ]
        return super().render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)


class Qwen(Dialect):
    name = "qwen"
    stop_texts = (IM_END, "<|endoftext|>")
    reasoning_close = "\n</think>\n\n"
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
    effort_turn = "<|im_start|>system\n{}<|im_end|>\n"
    video_pad = "<|video_pad|>"
    video_marker = "<|vision_start|><|video_pad|><|vision_end|>"
    grammar_bans_thinking = True        # a prompt with thinking off already holds its <think></think>
    # chat_template.jinja: tools and several calls per turn, the efforts xhigh/medium/low, a leading system turn,
    # and `preserve_thinking`
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def template(self, source):
        self._native_high = "'high'" in source or '"high"' in source
        self._native_medium = "'medium'" in source or '"medium"' in source
        return _Renderer(source)

    def effort_level(self, level):
        """Map frontend effort names to the loaded template's effort vocabulary."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        if getattr(self, "_native_high", False):
            if level == "max":
                return "xhigh"
            if level == "medium" and not getattr(self, "_native_medium", False):
                return "high"
            return level
        return super().effort_level(level)

    def parser(self, thinking, tools, stream_tools=True):
        return frontend.OutputParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def video_text(self, times, rows):
        # Qwen3-VL's processor at the model's release replaces the whole marker: per group "<t seconds>", then the
        # group's pads between its own start and end
        return "".join(f"<{t:.1f} seconds><|vision_start|>{self.video_pad * rows}<|vision_end|>" for t in times)

    def forced_opening(self, name):
        return frontend.CALL_START + (f"\n<function={name}>\n" if name else "\n")
