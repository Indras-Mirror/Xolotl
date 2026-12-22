"""Pictures through a running Mistral 5 server (`--vision dynamic`), greedy: one question a picture, a two-picture turn, a
picture in an earlier turn that a later turn asks about, and the decode speed of a text request before and after them.

    python tools/mistral5_vision_gate.py --base http://127.0.0.1:PORT --images DIR [--out answers.json]

Each answer is checked for the words the picture makes certain (the shapes, colours and text the images in DIR show);
the answers are saved so two runs (two builds) can be held side by side with --compare A.json B.json.
Stdlib only; DIR holds the pictures `tools/mistral5_vision_gate.py --make DIR` draws with Pillow."""
import argparse
import base64
import json
import mimetypes
import pathlib
import sys
import time
import urllib.request

# name -> (question, words of which every group needs one in the answer; answers are lower-cased)
CASES = {
    "red_circle.png": ("What shape and color is the object in this image?", [["red"], ["circle", "round", "disc", "disk"]]),
    "blue_square_yellow_triangle.png": ("Describe the shapes and colors in this image.", [["blue"], ["yellow"], ["triangle"]]),
    "hello_world.png": ("What does the text in this image say?", [["hello"], ["world"]]),
    "stop_dark.png": ("What word is written in this image?", [["stop"]]),
    "three_stripes.png": ("What colors are the vertical stripes, from left to right?", [["red"], ["green"], ["blue"]]),
    "five_dots.png": ("How many black dots are in this image? Answer with a number.", [["5", "five"]]),
    "math_paris.png": ("Read all the text in this image.", [["2"], ["3"], ["paris"]]),
    "bar_chart.png": ("What is the title of this chart?", [["sales"]]),
    "cpugraph.jpg": ("What kind of image is this? Answer in one sentence.", [["graph", "chart", "plot", "cpu", "usage"]]),
    "diagram.jpg": ("Describe this diagram in two sentences.", [["diagram", "box", "arrow", "flow", "node", "block", "chart", "component", "decode", "prefill"]]),
    "tiny.png": ("What color is this image?", [["yellow", "orange", "gold", "amber"]]),
}


def post(base, body, timeout=900):
    req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"model": "m", "temperature": 0, "max_tokens": 700, "reasoning_effort": "low", **body}).encode())
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def url(path):
    mime = mimetypes.guess_type(path)[0]
    return f"data:{mime};base64," + base64.b64encode(pathlib.Path(path).read_bytes()).decode()


def picture(d, name):
    return {"type": "image_url", "image_url": {"url": url(d / name)}}


def text_speed(base, warm=1, runs=3):
    """Tokens a second of a text request, the median of `runs` after `warm` requests that bring the expert copies to the prompt."""
    speeds = []
    for i in range(warm + runs):
        t = time.time()
        r = post(base, {"messages": [{"role": "user", "content": "Count from 1 to 60 separated by spaces."}], "max_tokens": 200,
                        "reasoning_effort": "low"})
        n = r["usage"]["completion_tokens"]
        if i >= warm:
            speeds.append(n / (time.time() - t))
    return n, sorted(speeds)[len(speeds) // 2]


def make(d):
    from PIL import Image, ImageDraw, ImageFont
    d.mkdir(parents=True, exist_ok=True)
    f = lambda s: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", s)

    def new(w=448, h=336, c="white"):
        im = Image.new("RGB", (w, h), c)
        return im, ImageDraw.Draw(im)
    im, dr = new(); dr.ellipse((100, 60, 350, 280), fill=(220, 30, 30)); im.save(d / "red_circle.png")
    im, dr = new(); dr.rectangle((60, 60, 390, 280), fill=(30, 60, 220)); dr.polygon([(224, 90), (120, 250), (330, 250)], fill=(250, 220, 0)); im.save(d / "blue_square_yellow_triangle.png")
    im, dr = new(560, 200); dr.text((30, 60), "HELLO WORLD", font=f(64), fill="black"); im.save(d / "hello_world.png")
    im, dr = new(448, 336, (20, 20, 20)); dr.text((40, 120), "STOP", font=f(110), fill=(255, 60, 60)); im.save(d / "stop_dark.png")
    im, dr = new(504, 336)
    for i, c in enumerate([(255, 0, 0), (0, 160, 0), (0, 0, 255)]):
        dr.rectangle((i * 168, 0, i * 168 + 167, 335), fill=c)
    im.save(d / "three_stripes.png")
    im, dr = new()
    for i in range(5):
        dr.ellipse((30 + i * 80, 130, 90 + i * 80, 190), fill=(0, 0, 0))
    im.save(d / "five_dots.png")
    im, dr = new(560, 336); dr.text((40, 40), "2 + 3 = ?", font=f(70), fill="black"); dr.text((40, 180), "Paris", font=f(50), fill=(0, 100, 0)); im.save(d / "math_paris.png")
    im, dr = new(700, 420, (240, 240, 240))
    for i, h in enumerate([80, 160, 240, 120, 300]):
        dr.rectangle((60 + i * 120, 380 - h, 140 + i * 120, 380), fill=(40, 90, 200))
    dr.text((260, 10), "SALES", font=f(36), fill="black"); im.save(d / "bar_chart.png")
    im, dr = new(56, 56, (255, 200, 0)); im.save(d / "tiny.png")
    print("drew 9 pictures in", d, "(cpugraph.jpg and diagram.jpg are real pictures: add two of your own)")


def run(base, d):
    out, fails = {}, 0
    n0, s0 = text_speed(base)
    print(f"text before: {n0} tokens, {s0:.1f} tok/s", flush=True)
    for name, (q, groups) in CASES.items():
        if not (d / name).is_file():
            continue
        r = post(base, {"messages": [{"role": "user", "content": [picture(d, name), {"type": "text", "text": q}]}]})
        m = r["choices"][0]["message"]
        ans = (m.get("content") or "")
        ok = all(any(w in ans.lower() for w in g) for g in groups)
        fails += not ok
        out[name] = {"q": q, "answer": ans, "reasoning": m.get("reasoning_content"), "ok": ok, "prompt_tokens": r["usage"]["prompt_tokens"]}
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {ans.strip()[:110]!r} ({r['usage']['prompt_tokens']} prompt tokens)", flush=True)
    # two pictures in one turn, in order
    r = post(base, {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "First picture:"}, picture(d, "red_circle.png"), {"type": "text", "text": "Second picture:"},
        picture(d, "three_stripes.png"), {"type": "text", "text": "Which of the two has stripes, and which has a circle? Answer: first or second."}]}]})
    ans = r["choices"][0]["message"]["content"] or ""
    ok = "first" in ans.lower() and "second" in ans.lower() and ans.lower().find("stripe") >= 0
    out["two_pictures"] = {"answer": ans, "ok": ok}
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} two pictures: {ans.strip()[:140]!r}", flush=True)
    # a picture in an earlier turn, asked about two turns later
    h = [{"role": "user", "content": [picture(d, "stop_dark.png"), {"type": "text", "text": "Remember this picture."}]}]
    a1 = post(base, {"messages": h})["choices"][0]["message"]
    h += [{"role": "assistant", "content": a1.get("content") or "OK", "reasoning_content": a1.get("reasoning_content")},
          {"role": "user", "content": "Thanks. Now name a color."}]
    a2 = post(base, {"messages": h})["choices"][0]["message"]
    h += [{"role": "assistant", "content": a2.get("content") or "Blue", "reasoning_content": a2.get("reasoning_content")},
          {"role": "user", "content": "What word was written in the first picture I showed you?"}]
    a3 = post(base, {"messages": h})["choices"][0]["message"]
    ans = a3.get("content") or ""
    ok = "stop" in ans.lower()
    out["later_turn"] = {"answer": ans, "ok": ok}
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} picture in an earlier turn: {ans.strip()[:120]!r}", flush=True)
    n1, s1 = text_speed(base)
    print(f"text after: {n1} tokens, {s1:.1f} tok/s (before {s0:.1f})", flush=True)
    if s1 < 0.9 * s0:
        print(f"FAIL decode after the pictures: {s1:.1f} tok/s against {s0:.1f} before", flush=True)
        fails += 1
    out["speed"] = {"before": s0, "after": s1, "tokens_before": n0, "tokens_after": n1}
    return out, fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out")
    ap.add_argument("--make", action="store_true", help="draw the synthetic pictures into --images and stop")
    ap.add_argument("--compare", nargs=2, metavar="JSON")
    a = ap.parse_args()
    d = pathlib.Path(a.images)
    if a.make:
        make(d)
        return 0
    if a.compare:
        x, y = (json.loads(pathlib.Path(p).read_text()) for p in a.compare)
        same = [k for k in x if k != "speed" and k in y and x[k]["answer"] == y[k]["answer"]]
        print(f"identical answers: {len(same)} of {len([k for k in x if k != 'speed'])}")
        for k in x:
            if k != "speed" and k in y and k not in same:
                print(f"  {k}: {x[k]['answer'][:80]!r} | {y[k]['answer'][:80]!r}")
        return 0
    out, fails = run(a.base, d)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    print("FAILED" if fails else "ALL OK", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
