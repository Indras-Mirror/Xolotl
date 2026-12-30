"""A live conversation in sound and pictures with the loaded model (MiniCPM-o 5.5, --live): what its client may send, and what the engine is told.

The client's messages, text as JSON:
  {"type": "open", "voice", "prompt", "seed", "temperature", "above"}      a new conversation; everything may be left out
  {"type": "open", "agent": true, "task", "tools": [OpenAI functions], ..} one that calls tools while it talks
  {"type": "tool", "id": "call_1", "status": "started" | "result", "text"} of a call; the model hears of it with its next second
  {"type": "note", "text"}                                                 something that happened by itself
  {"type": "interrupt"}   {"type": "close"}
and binary: "a" and sound, FP32 mono at 16 kHz, any length; "p", i32 width, i32 height and 8-bit RGB, seen every second until the next one, 0 x 0 for
nothing to see any more. The conversation's time is the sound's: who is muted sends silence.
It gets the reply's sound as binary, FP32 mono at 24 kHz, and events as JSON: state, open, second, call, thought, refused, closed, error, busy,
reopened (the conversation filled its context: a new one went on with the last of the model's own words in its prompt).
"""
from __future__ import annotations

import base64
import json
import queue
import re
import struct
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from serve.engine.errors import EngineDied
from serve.omni.diarize import Diariser, event_line
from serve.tool_calls import _decode_param, _resolve_mixed_parameter

SETTINGS = {"seed": (0, 2**53), "temperature": (0.0, 2.0), "above": (0.0, 1.0), "detail": (1, 9), "motion": (0, 1)}   # what a client may set, and its bounds
MOST_TEXT = 100_000                                # characters of a prompt, a task or a tool's answer
USUAL_PROMPT = "Streaming Omni Conversation."
# The live conversation's memory is its own KV: when it fills its context the oldest talk is forgotten by opening a new conversation with the
# same settings and the last of the model's own words (what it said) in the prompt. The user's speech is not transcribed, so it is not kept.
RESTART_MEMORY = 2000                              # characters of the model's words kept
RESTART_MIN_S = 10.0                               # the least time between two restarts (a fill does not come back faster)
MEMORY_LEAD = "\nEarlier in this conversation, you said:\n"
PART, BEHIND_VOICE = "\x1e", "\f"                  # between parts that are tokenized apart; before what stands behind the voice's recording (live.hpp)

# The agent's prompt, word for word the release's (cap_fc_duplex.py), with and without its two sentences on pictures.
_EN = ("You are operating in duplex Agent mode. The timeline is organized into units of approximately one second. {see}In the user_audio_slot, you receive "
       "the user's speech for the current unit. When you need to speak, make a speak decision in the ai_spoken_slot and generate the text to be spoken "
       "during the current unit; otherwise, make a listen decision. In the ai_non_spoken_slot, you may generate tool_call content, but you must not "
       "generate think content; if no additional action is needed, generate no_action. In the input_event_slot, you receive tool results or other "
       "independent event information. Unless there are other special requirements, you must follow these interaction principles: you should not speak "
       "while the user is speaking. You should begin replying to the user in the unit where the user finishes expressing their intent. If the user's "
       "intent can be answered without any tool call, you should only generate the text to be spoken in the ai_spoken_slot. If the user's request "
       "requires a tool call to fulfill, then in that same unit you should begin generating a short filler sentence in the ai_spoken_slot to acknowledge "
       "the task, and at the same time begin generating the tool call content in the ai_non_spoken_slot of that unit. Speak using the voice in the "
       "following audio.")
_EN_SEE = "In the user_video_slot, you receive one frame of the user's video for the current unit. "
_ZH = ("你处于双工 Agent 模式，时间轴按约一秒一个的 unit 组织。{see}你在 user_audio_slot 中接收当前 unit 的用户语音。若你需要说话，则在 ai_spoken_slot 中作出 speak "
       "决策并生成当前 unit 要说的文本；否则作出 listen 决策。在 ai_non_spoken_slot 中，你可以生成 tool_call 内容；但不允许生成 think 内容；若无额外动作则生成 no_action。你在 "
       "input_event_slot 中接收工具返回结果或其他独立事件信息。若无其他特殊要求，你需要遵循以下交互原则：用户说话时你不应该 speak。你应该在用户意图表达完毕的那个 unit "
       "中开始回复用户；若用户意图无需工具调用即可回复，你应该仅在 ai_spoken_slot 中生成要说的文本；若用户的需求需要使用工具调用来实现，你在这个 unit 的 ai_spoken_slot "
       "中开始生成一句简短的填充句表明收到任务，同时开始在这个 unit 的 ai_non_spoken_slot 中开始生成工具调用内容。使用以下音频中的声音说话。")
_ZH_SEE = "你在 user_video_slot 中接收当前 unit 的一帧用户视频画面。"
_TOOLS = ("You are provided with function signatures within <tools></tools> XML tags:\n", "<tools>\n{}\n</tools>\n",
          "\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any "
          "<function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function "
          "name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or "
          "newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>")


def agent_prefix(sees: bool, chinese: bool = False) -> str:
    return (_ZH if chinese else _EN).format(see=(_ZH_SEE if chinese else _EN_SEE) if sees else "")


def checked_tools(tools) -> list[dict]:
    """OpenAI function definitions in the order of fields the model was trained on. ValueError says what is wrong."""
    if not isinstance(tools, list) or len(tools) > 64:
        raise ValueError("tools: a list of at most 64 functions")
    out, names = [], set()
    for t in tools:
        f = t.get("function") if isinstance(t, dict) and t.get("type", "function") == "function" else None
        name = f.get("name") if isinstance(f, dict) else None
        if not isinstance(name, str) or not re.fullmatch(r"[\w.-]{1,64}", name) or name in names:
            raise ValueError("tools: every one is {\"type\": \"function\", \"function\": {\"name\", ..}} with a name of its own")
        names.add(name)
        parameters = f.get("parameters") or {}
        if not isinstance(parameters, dict) or not isinstance(parameters.get("properties") or {}, dict):
            raise ValueError(f"tools: the parameters of {name} are no JSON schema of an object")
        out.append({"type": "function", "function": {"name": name, **({"description": str(f["description"])} if f.get("description") else {}),
                                                     "parameters": parameters}})
    return out


def tool_block(tools: list[dict]) -> str:
    return PART.join((_TOOLS[0], _TOOLS[1].format(json.dumps(tools, ensure_ascii=False)), _TOOLS[2]))


def read_call(text: str, tools: list[dict]) -> tuple[str, dict]:
    """(name, arguments) of `<function name=..><param name=..>..</param></function>`. ValueError with a sentence the model can act on."""
    try:
        root = ET.fromstring(text) if "<!DOCTYPE" not in text and "<!ENTITY" not in text else None
    except ET.ParseError as e:
        raise ValueError(f"the call is not valid XML ({e})") from None
    name = root.get("name") if root is not None and root.tag == "function" else None
    if not name:
        raise ValueError("a call is <function name=\"..\"><param name=\"..\">..</param></function>")
    tool = next((t["function"] for t in tools if t["function"]["name"] == name), None)
    if tool is None:
        raise ValueError(f"there is no function {name}; there are: {', '.join(t['function']['name'] for t in tools)}")
    schema, arguments = tool["parameters"], {}
    known = schema.get("properties") or {}
    for p in root:
        at = p.get("name")
        if p.tag != "param" or at not in known:
            raise ValueError(f"{name} has no parameter {at}; it has: {', '.join(known) or 'none'}")
        arguments[at] = _decode_param(p.text or "", _resolve_mixed_parameter(schema, known[at]))
    missing = [r for r in schema.get("required") or [] if r not in arguments]
    if missing:
        raise ValueError(f"{name} also needs: {', '.join(missing)}")
    return name, arguments


def voices_of(path: str) -> dict[str, str]:
    """The voice the server was started with, first, and the other voice-*.safetensors beside it, by name."""
    first = Path(path).resolve()
    files = [first, *(f for f in sorted(first.parent.glob("voice-*.safetensors")) if f != first)]
    return {f.stem.removeprefix("voice-"): str(f) for f in files}


def _plain(text, what: str) -> str:
    if not isinstance(text, str) or len(text) > MOST_TEXT:
        raise ValueError(f"{what}: text of at most {MOST_TEXT} characters")
    return re.sub(r"[\x00-\x08\x0b-\x1f]", " ", text.replace("\r\n", "\n"))


class Talk:
    """One client's place at the engine. Its lines come from the engine's reader thread into a queue and leave it in run_out(), so that a slow
    client holds up nobody else. `engine`: a ProcessEngine with a live session (live_send, live_to, info)."""

    def __init__(self, engine, voice: str):
        self.engine, self.voices, self.tools = engine, voices_of(voice), []
        self.out: queue.Queue = queue.Queue()
        self.over = threading.Event()
        self.opened: dict | None = None             # the client's last open message (a restart opens it again)
        self.spoken: list[str] = []                 # the live conversation's own words, for the memory a restart keeps
        self.restart_at, self.restarts = -1e9, 0
        self.diar = None                            # the ear for who is speaking, when the client asked for it
        engine.live_to(self.out.put)

    def leave(self) -> None:
        if self.diar is not None:
            self.diar.stop()
        self.engine.live_to(None)
        self.over.set()
        self.out.put(None)
        try:
            self.engine.live_send("c")
        except EngineDied:
            pass

    def state(self) -> dict:
        info = self.engine.info
        return {"event": "state", "ready": True, "context": int(info.get("live_context") or 0), "sees": bool(info.get("live_sees")),
                "rate": int(info.get("live_rate") or 24000), "voices": list(self.voices), "prompt": USUAL_PROMPT}

    def run_out(self, send, ping, beat: float = 20.0) -> None:
        """The engine's lines to the client through `send` (str or bytes) until the conversation's end; `ping` when nothing was said for `beat` s."""
        while not self.over.is_set():
            try:
                line = self.out.get(timeout=beat)
            except queue.Empty:
                ping()
                continue
            if line is None:
                if not self.over.is_set():
                    send(json.dumps({"event": "error", "text": "the engine ended"}))
                return
            kind, data = line[5:6], line[7:].strip()
            if kind == "s":
                send(base64.b64decode(data))
            elif kind == "j":
                message = json.loads(data, strict=False)
                if message.get("event") == "call":
                    message = self.called(message)
                send(json.dumps(self.after(message), ensure_ascii=False))

    def called(self, m: dict) -> dict:
        """The event of a call with its name and arguments; one that cannot be read goes back to the model as its result."""
        try:
            m["name"], m["arguments"] = read_call(m["text"], self.tools)
            return m
        except ValueError as e:
            self.engine.live_send("t", f"result {m['id']}\nerror: {e}".encode())
            return {"event": "refused", "id": m["id"], "text": f"{e}: {m['text']}"}

    def after(self, message: dict) -> dict:
        """The engine's event on its way to the client. A `second`'s words are kept for the memory; when the conversation is full,
        it is opened again with its settings and the last of its words, and a `reopened` event goes out in place of the error."""
        event = message.get("event")
        if event == "second":
            self.spoken.append(str(message.get("text") or ""))
            del self.spoken[:max(0, len(self.spoken) - 4000)]
            return message
        if (event == "error" and str(message.get("text") or "").startswith("the conversation is full") and self.opened is not None
                and time.monotonic() - self.restart_at >= RESTART_MIN_S):
            memory = "".join(self.spoken)[-RESTART_MEMORY:].strip()
            self.restart_at = time.monotonic()
            self.restarts += 1
            try:
                self.open(self.opened, memory=memory)
            except ValueError:
                return message
            return {"event": "reopened",
                    "text": f"the conversation was full: the oldest talk was forgotten and it goes on with the last {len(memory)} characters of what it said"}
        return message

    def take(self, message: str | bytes) -> None:
        """One message of the client. ValueError says what is wrong with it."""
        send = self.engine.live_send
        if isinstance(message, bytes):
            kind, body = message[:1], message[1:]
            if kind == b"a" and len(body) % 4 == 0:
                if self.diar is not None:
                    self.diar.feed(body)
                return send("a", body)
            if kind == b"p" and len(body) >= 8:
                w, h = struct.unpack("<ii", body[:8])
                if not (0 <= w <= 4096 and 0 <= h <= 4096 and len(body) == 8 + w * h * 3):
                    raise ValueError("a picture's size and bytes do not agree")
                return send("p", body)
            raise ValueError("unknown message")
        m = json.loads(message)
        kind = m.get("type") if isinstance(m, dict) else None
        if kind == "open":
            self.open(m)
        elif kind == "interrupt":
            send("i")
        elif kind == "close":
            send("c")
        elif kind == "note":
            send("t", ("note\n" + _plain(m.get("text"), "text")).encode())
        elif kind == "tool":
            if not re.fullmatch(r"call_\d{1,9}", str(m.get("id"))) or m.get("status") not in ("started", "result"):
                raise ValueError("tool: the id of a call, and the status started or result")
            text = _plain(m.get("text") or "", "text") if m["status"] == "result" else ""
            send("t", f"{m['status']} {m['id']}\n{text}".encode())
        else:
            raise ValueError("unknown message")

    def open(self, m: dict, memory: str = "") -> None:
        name = m.get("voice") or next(iter(self.voices))
        voice = self.voices.get(name) if isinstance(name, str) else None
        if voice is None:
            raise ValueError(f"no such voice; there are: {', '.join(self.voices)}")
        settings = {"voice": voice}
        for key, (low, high) in SETTINGS.items():
            if m.get(key) is not None:
                v = type(low)(m[key])
                if not low <= v <= high:
                    raise ValueError(f"{key}: {low} to {high}")
                settings[key] = v
        tools = checked_tools(m.get("tools") or [])
        if m.get("agent"):
            prompt = _plain(m.get("prompt") or agent_prefix(bool(self.engine.info.get("live_sees")), name.startswith("zh")), "prompt")
            if memory:
                prompt = _plain(prompt + MEMORY_LEAD + memory, "prompt")
            task = _plain(m.get("task") or "", "task")
            behind = PART.join(x for x in (task, tool_block(tools) if tools else "") if x)
            prompt, settings["agent"] = prompt + (BEHIND_VOICE + behind if behind else ""), 1
        elif tools:
            raise ValueError("tools: only with \"agent\": true")
        else:
            prompt = _plain((m.get("prompt") or USUAL_PROMPT) + (MEMORY_LEAD + memory if memory else ""), "prompt")
        self.tools = tools
        self.opened, self.spoken = m, []
        if m.get("diarise") and self.diar is None:      # who is speaking, beside the conversation (serve/omni/diarize.py)
            self.diar = Diariser(lambda ev: self.out.put(event_line(ev)))
        self.engine.live_send("o", ("\t".join(f"{k}={v}" for k, v in settings.items()) + "\n" + prompt).encode())
