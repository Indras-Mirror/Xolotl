// page.js - the microphone, the camera and the speakers in front of one conversation (serve/omni/talk.py says what goes over the socket).
"use strict";
const $ = (id) => document.getElementById(id);
const key = new URLSearchParams(location.hash.slice(1)).get("key") || "";
let ws = null, sound = null, mic = null, eye = null, state = null, live = false, line = null, retry = 0;

const show = (s, text) => { $("state").dataset.s = s; $("state").textContent = text || s; };
const notice = (text) => { $("notice").hidden = !text; $("notice").textContent = text || ""; };
const level = (id, peak) => { $(id).style.transform = `scaleX(${Math.min(1, Math.max(0, 1 + Math.log10(peak + 1e-4) / 2.5)).toFixed(3)})`; };
const send = (kind, bytes) => {                       // one letter, then the bytes
  if (!ws || ws.readyState !== 1) return;
  const m = new Uint8Array(1 + bytes.byteLength);
  m[0] = kind.charCodeAt(0);
  m.set(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength), 1);
  ws.send(m);
};
const ask = (m) => { if (ws && ws.readyState === 1) ws.send(JSON.stringify(m)); };

function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/v1/live${key ? "?key=" + encodeURIComponent(key) : ""}`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (e) => typeof e.data === "string" ? told(JSON.parse(e.data)) : live && sound && sound.mouth.port.postMessage(new Float32Array(e.data));
  ws.onclose = () => {
    const busy = $("state").dataset.s === "busy";
    ended();
    $("start").disabled = true;
    if (!busy) show("offline");
    setTimeout(connect, Math.min(10000, 1000 * 2 ** retry++));
  };
}

function told(m) {
  if (m.event === "state") {
    retry = 0;
    if (!state) {
      $("voice").replaceChildren(...m.voices.map((v) => new Option(v, v)));
      $("prompt").value = m.prompt;
    }
    state = m;
    $("start").disabled = !m.ready;
    for (const b of ["camera", "screen"]) $(b).disabled = m.ready && !m.sees;
    show(m.ready ? "ready" : "loading", m.ready ? "ready" : "loading, a minute or two");
  } else if (m.event === "busy") {
    show("busy", m.text);
  } else if (m.event === "open") {
    memory(m.position);
    show("listening");
  } else if (m.event === "second") {
    if (!live) return;
    show(m.speaks ? "speaking" : "listening");
    $("ms").textContent = `${m.ms} ms`;
    $("behind").textContent = `${m.behind.toFixed(1)} s`;
    memory(m.position);
    if (m.text) {
      if (!line) {
        const at = $("words"), low = at.scrollHeight - at.scrollTop - at.clientHeight < 80;
        line = document.createElement("p");
        at.append(line);
        line.low = low;
      }
      line.textContent += m.text;
      if (line.low) $("words").scrollTop = $("words").scrollHeight;
    }
    if (m.ends) line = null;
  } else if (m.event === "error") {
    notice(m.text.includes("is full") ? "Its memory is full. Press Start for a new conversation; a larger --context gives it more." : m.text);
    if (live) stop();
  }
}
const memory = (n) => { $("memory").textContent = `${n} / ${state.context}`; $("full").value = n / state.context; };

async function start() {
  notice("");
  if (!navigator.mediaDevices) {
    return notice(`The browser gives a page the microphone only on the PC itself or over https. From this PC open a tunnel:\n\nssh -L ${location.port}:127.0.0.1:${location.port} ${location.hostname}\n\nand go to http://127.0.0.1:${location.port}`);
  }
  $("start").disabled = true;
  try {
    const device = $("mic").value;
    mic = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, ...(device ? { deviceId: { exact: device } } : {}) } });
    const ears = new AudioContext(), speakers = new AudioContext({ sampleRate: 24000 });
    sound = { ears, speakers };
    await Promise.all([ears.audioWorklet.addModule("/live/sound.js"), speakers.audioWorklet.addModule("/live/sound.js")]);
    sound.in = new AudioWorkletNode(ears, "ears", { numberOfOutputs: 0 });
    sound.mouth = new AudioWorkletNode(speakers, "mouth", { numberOfInputs: 0, outputChannelCount: [2] });
    sound.mouth.connect(speakers.destination);
    sound.mouth.port.onmessage = (e) => level("it", e.data.on ? e.data.peak : 0);
    sound.in.port.onmessage = (e) => {
      if (!live) return;
      level("you", e.data.reduce((a, v) => Math.max(a, Math.abs(v)), 0));
      send("a", e.data);
    };
    ears.createMediaStreamSource(mic).connect(sound.in);
    await Promise.all([ears.resume(), speakers.resume()]);
    microphones();
  } catch (e) {
    ended();
    return notice(e.name === "NotAllowedError" ? "The browser did not allow the microphone. Allow it for this page and press Start again." : `The microphone cannot be opened: ${e.message}`);
  }
  $("words").replaceChildren();
  line = null;
  ask({ type: "open", voice: $("voice").value, prompt: $("prompt").value, seed: Math.floor(Math.random() * 2 ** 31) });
  live = true;
  $("start").textContent = "End";
  $("start").disabled = $("mute").disabled = $("hush").disabled = false;
  show("listening");
  if (eye) look();
}
function stop() { ask({ type: "close" }); ended(); show("ready"); }
function ended() {
  live = false;
  if (mic) mic.getTracks().forEach((t) => t.stop());
  if (sound) for (const c of [sound.ears, sound.speakers]) c.close();
  mic = sound = null;
  level("you", 0); level("it", 0);
  $("start").textContent = "Start";
  $("start").disabled = !(state && state.ready);
  $("mute").disabled = $("hush").disabled = true;
  $("mute").setAttribute("aria-pressed", "false");
}

// What it sees: one picture a second, at most 640 (camera) or 1120 (screen) on its longer side; the engine reads about 448 x 448 of it.
const sheet = document.createElement("canvas"), pen = sheet.getContext("2d", { willReadFrequently: true });
function look() {
  const v = $("view"), long = Math.max(v.videoWidth, v.videoHeight);
  if (!live || !eye || !long || ws.bufferedAmount > 4e6) return;
  const s = Math.min(1, eye.most / long), w = sheet.width = Math.round(v.videoWidth * s), h = sheet.height = Math.round(v.videoHeight * s);
  pen.drawImage(v, 0, 0, w, h);
  const from = pen.getImageData(0, 0, w, h).data, out = new Uint8Array(8 + w * h * 3);
  new DataView(out.buffer).setInt32(0, w, true);
  new DataView(out.buffer).setInt32(4, h, true);
  for (let i = 0, o = 8; i < from.length; i += 4) { out[o++] = from[i]; out[o++] = from[i + 1]; out[o++] = from[i + 2]; }
  send("p", out);
}
function blind() {
  if (!eye) return;
  clearInterval(eye.timer);
  eye.stream.getTracks().forEach((t) => t.stop());
  eye = null;
  $("view").hidden = true;
  $("view").srcObject = null;
  for (const b of ["camera", "screen"]) $(b).setAttribute("aria-pressed", "false");
  if (live) send("p", new Uint8Array(8));             // nothing to see any more
}
async function see(which) {
  const same = eye && eye.which === which;
  blind();
  if (same) return;
  notice("");
  try {
    if (!navigator.mediaDevices) throw new Error("only on the PC itself or over https");
    const stream = which === "camera" ? await navigator.mediaDevices.getUserMedia({ video: { width: 640 } }) : await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 5 } });
    stream.getVideoTracks()[0].onended = blind;
    $("view").srcObject = stream;
    $("view").onloadeddata = look;
    $("view").hidden = false;
    $(which).setAttribute("aria-pressed", "true");
    eye = { which, stream, most: which === "camera" ? 640 : 1120, timer: setInterval(look, 1000) };
  } catch (e) {
    if (e.name !== "NotAllowedError") notice(`No picture: ${e.message}`);
  }
}
async function microphones() {
  const now = $("mic").value, all = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "audioinput" && d.deviceId && d.deviceId !== "default");
  $("mic").replaceChildren(new Option("Default", ""), ...all.map((d) => new Option(d.label || "Microphone", d.deviceId)));
  $("mic").value = now;
}

$("start").onclick = () => live ? stop() : start();
$("mute").onclick = () => {
  const on = $("mute").getAttribute("aria-pressed") !== "true";
  $("mute").setAttribute("aria-pressed", String(on));
  sound.in.port.postMessage({ muted: on });
};
$("hush").onclick = () => { ask({ type: "interrupt" }); sound.mouth.port.postMessage("stop"); line = null; };
$("camera").onclick = () => see("camera");
$("screen").onclick = () => see("screen");
connect();
