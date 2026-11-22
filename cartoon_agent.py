"""
Fully automatic cartoon video agent (free).

Flow: Gemini writes a funny story (scenes) -> free image service draws each scene
      -> edge-tts voices each scene -> FFmpeg adds slow zoom + joins scenes
      -> (optional) background music -> upload to Facebook Page.

Environment variables (set as GitHub Secrets):
  GEMINI_API_KEY, FB_PAGE_ID, FB_PAGE_TOKEN
Optional:
  DRY_RUN   "true" (default) = save the video only, do NOT post
  LANGUAGE  language of the narration, default "Urdu (written in Urdu script)"
  VOICE     default ur-PK-AsadNeural  (English example: en-US-AndrewNeural)
  NICHE     what the stories are about
  GEMINI_MODEL  check the current free model name in Google AI Studio
Optional file: music.mp3 in the repo = quiet background music.
"""
import os, re, json, time, base64, asyncio, subprocess, pathlib, random
from urllib.parse import quote
import requests
import edge_tts

GEMINI_KEY = os.environ["GEMINI_API_KEY"]
PAGE_ID = os.environ.get("FB_PAGE_ID", "")
PAGE_TOKEN = os.environ.get("FB_PAGE_TOKEN", "")
# Models are tried in order; if one is unavailable (404) the next one is used.
MODELS = [m.strip() for m in os.environ.get(
    "GEMINI_MODEL", "gemini-3.5-flash-lite,gemini-3.8-flash,gemini-3.7-flash,gemini-3.5-flash").split(",")]
VOICE = os.environ.get("VOICE", "ur-PK-AsadNeural")
LANGUAGE = os.environ.get("LANGUAGE", "Urdu (written in Urdu script)")
NICHE = os.environ.get("NICHE", "funny everyday comedy between two friends in a small desi town")
DRY_RUN = os.environ.get("DRY_RUN", "true").lower() == "true"
POLLINATIONS_KEY = os.environ.get("POLLINATIONS_API_KEY", "")  # optional free key
IMAGE_PAUSE = int(os.environ.get("IMAGE_PAUSE", "60"))  # seconds to wait after each picture (free limit is 1 per 45 s)
USE_GEMINI_IMAGES = os.environ.get("USE_GEMINI_IMAGES", "false").lower() == "true"  # needs paid quota
IMAGE_MODELS = [m.strip() for m in os.environ.get("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image").split(",")]
SCENES = int(os.environ.get("SCENES", "5"))  # 5 scenes is about 30 seconds
GRAPH = "https://graph.facebook.com/v21.0"

# ---- EDIT THESE: make your OWN original characters (do not copy existing cartoons) ----
STYLE = ("colorful 2D cartoon, flat colors, thick black outlines, funny expressions, "
         "vertical composition, no text, no letters, family friendly, child safe, all characters fully clothed")
CHARACTERS = {
    "Chintu": "a short skinny cartoon boy with big round glasses, an orange cap and blue shorts",
    "Bhola": "a tall round cartoon man with a thick curly mustache, a green kurta and a big smile",
}
# ---------------------------------------------------------------------------------------

CONTENT_RULES = (
    "The story must be 100% clean and family-friendly, suitable for children and for every adult. "
    "NO adult, sexual or romantic jokes, NO double meanings, no bad words or insults, no violence, "
    "no alcohol, drugs or smoking, nothing about religion, politics, caste, ethnicity, body shaming "
    "or real people. The humor must come only from silly situations, misunderstandings and surprise."
)

OUT = pathlib.Path("output")
OUT.mkdir(exist_ok=True)
HISTORY = pathlib.Path("history.json")


def load_history():
    return json.loads(HISTORY.read_text()) if HISTORY.exists() else []


def gemini_json(prompt):
    """Ask Gemini and return the answer as parsed JSON. Tries each model, retries when busy."""
    r = None
    done = False
    for model in MODELS:
        for attempt in range(1, 4):
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"x-goog-api-key": GEMINI_KEY},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"responseMimeType": "application/json"},
                    },
                    timeout=60,
                )
            except requests.RequestException as e:
                # timeout or network problem: wait, then retry
                print(f"Model {model} attempt {attempt}: network error: {str(e)[:200]}")
                r = None
                time.sleep(15 * attempt)
                continue
            if r.status_code == 200:
                print("Using model:", model)
                done = True
                break
            print(f"Model {model} attempt {attempt} failed: {r.status_code} {r.text[:300]}")
            if r.status_code not in (429, 500, 503):
                break  # model not available for you: try the next one
            time.sleep(15 * attempt)  # temporary overload: wait longer each time
        if done:
            break
    if not done:
        raise RuntimeError("All Gemini models failed or are overloaded right now. Run again later.")
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    text = re.sub(r"```json|```", "", text).strip()
    return json.loads(text)


def story_is_clean(story):
    """Second, strict check by Gemini. Returns (True/False, reason)."""
    prompt = (
        "You are a strict reviewer of children's and family content. Read this cartoon story "
        "(narration and picture descriptions). Is it 100% clean and family-friendly, with NO adult, "
        "sexual or romantic content, NO double meanings, no bad words or insults, no violence, "
        "no alcohol, drugs or smoking, no jokes about religion, politics, caste, ethnicity or body shape, "
        "and no real people? Be strict: if you are not sure, answer false. "
        'Reply ONLY with JSON: {"clean": true or false, "reason": "short reason"}. '
        "Story: " + json.dumps(story, ensure_ascii=False)
    )
    verdict = gemini_json(prompt)
    return bool(verdict.get("clean")) is True, verdict.get("reason", "")


def make_story(history):
    names = ", ".join(CHARACTERS)
    prompt = (
        f"Write a short, funny, original cartoon story for a vertical video. Topic style: {NICHE}. "
        f"Characters (use only these names): {names}. Do not use any existing cartoon characters, "
        f"real people or brand names. The story has exactly {SCENES} scenes with a funny ending. "
        f"{CONTENT_RULES} "
        f"Narration language: {LANGUAGE}. Each narration is 1-2 short sentences (about 12-15 words). "
        "Each image_prompt is in English and describes only what is visible in that scene "
        "(who is there, what they do, the place). "
        f"Do NOT repeat these earlier titles: {history[-30:]}. "
        'Reply ONLY with JSON: {"title": "...", "scenes": [{"narration": "...", "image_prompt": "..."}]}'
    )
    for attempt in range(1, 4):
        story = gemini_json(prompt)
        if not story.get("scenes"):
            print("Story has no scenes, trying again")
            continue
        clean, reason = story_is_clean(story)
        if clean:
            return story
        print(f"Story rejected by the content check (attempt {attempt}): {reason}")
    raise RuntimeError("No clean story after 3 tries. Nothing was made or posted.")


POLLINATIONS_DEAD = False  # set to True if the free image service keeps failing


def ext_for(mime):
    mime = (mime or "").lower()
    if "png" in mime:
        return ".png"
    if "webp" in mime:
        return ".webp"
    return ".jpg"


def fetch_image(url, params, headers, stem, attempts, pause, label):
    """Download one picture. Returns the saved path, or None if every attempt failed."""
    for attempt in range(1, attempts + 1):
        wait = 20
        try:
            r = requests.get(url, params=params, headers=headers, timeout=180)
            ctype = r.headers.get("content-type", "")
            if r.status_code == 200 and ctype.startswith("image"):
                path = pathlib.Path(str(stem) + ext_for(ctype))
                path.write_bytes(r.content)
                time.sleep(pause)
                return path
            print(f"{label} attempt {attempt} failed: {r.status_code} {r.text[:300]}")
            if r.status_code in (401, 403):
                return None  # the key is wrong: retrying will not help
            m = re.search(r"[Rr]etry after (\d+)s", r.text)
            wait = int(m.group(1)) + 5 if m else 20 * min(attempt, 3)
        except requests.RequestException as e:
            print(f"{label} attempt {attempt} error: {str(e)[:150]}")
        time.sleep(wait)
    return None


def pollinations_image(full, stem, seed):
    global POLLINATIONS_DEAD
    prompt = quote(full)
    # 1) With a key: the new gen.pollinations.ai service (the old "Classic" address ignores keys)
    if POLLINATIONS_KEY:
        path = fetch_image(
            f"https://gen.pollinations.ai/image/{prompt}",
            {"width": 1080, "height": 1920, "seed": seed, "model": "flux"},
            {"Authorization": f"Bearer {POLLINATIONS_KEY}"},
            stem, attempts=3, pause=6, label="Pollinations (key)",
        )
        if path:
            return path
        print("The key route failed, trying the free route (slow, 1 picture per 45 s).")
    # 2) Free route: slow, limited to 1 picture per 45 s per IP address
    path = fetch_image(
        f"https://image.pollinations.ai/prompt/{prompt}",
        {"width": 1080, "height": 1920, "seed": seed, "nologo": "true"},
        {}, stem, attempts=6, pause=IMAGE_PAUSE, label="Pollinations (free)",
    )
    if path is None:
        POLLINATIONS_DEAD = True  # skip it for the remaining scenes
    return path


def gemini_image(full, stem):
    for model in IMAGE_MODELS:
        try:
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": GEMINI_KEY},
                json={
                    "contents": [{"parts": [{"text": full + " Vertical 9:16 image."}]}],
                    "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
                },
                timeout=120,
            )
            if r.status_code == 200:
                for part in r.json()["candidates"][0]["content"]["parts"]:
                    data = part.get("inlineData") or part.get("inline_data")
                    if data:
                        mime = data.get("mimeType") or data.get("mime_type")
                        path = pathlib.Path(str(stem) + ext_for(mime))
                        path.write_bytes(base64.b64decode(data["data"]))
                        return path
                print(f"Gemini image {model}: no image in the answer")
            else:
                print(f"Gemini image {model} failed: {r.status_code} {r.text[:200]}")
        except (requests.RequestException, KeyError, IndexError, ValueError) as e:
            print(f"Gemini image {model} error: {str(e)[:150]}")
    return None


def make_image(scene_prompt, stem, seed):
    """Returns the path of the saved image. Tries Pollinations first, then Gemini images."""
    cast = "; ".join(f"{n} is {d}" for n, d in CHARACTERS.items())
    full = f"{STYLE}. Characters: {cast}. Scene: {scene_prompt}"
    path = None
    if not POLLINATIONS_DEAD:
        path = pollinations_image(full, stem, seed)
    if path is None and USE_GEMINI_IMAGES:
        path = gemini_image(full, stem)
    if path is None:
        raise RuntimeError("Could not make an image. Add a free POLLINATIONS_API_KEY secret, or run again later. See the log above.")
    return path


async def make_voice(text, path):
    await edge_tts.Communicate(text, VOICE).save(str(path))


def audio_seconds(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def make_scene_video(img, audio, out):
    dur = audio_seconds(audio) + 0.4
    frames = int(dur * 30) + 5
    vf = (
        "scale=1620:2880:force_original_aspect_ratio=increase,crop=1620:2880,"
        "zoompan=z='min(zoom+0.0006,1.12)':d=%d:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30,"
        "format=yuv420p" % frames
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(img), "-i", str(audio), "-vf", vf, "-t", f"{dur:.2f}",
         "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-c:a", "aac", "-ar", "44100", "-ac", "2", str(out)],
        check=True,
    )


def join_scenes(scene_files, out):
    listing = OUT / "list.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in scene_files))
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out)],
        check=True,
    )


def add_music(video, music, out):
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video), "-stream_loop", "-1", "-i", str(music),
         "-filter_complex", "[1:a]volume=0.12[m];[0:a][m]amix=inputs=2:duration=first[a]",
         "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", str(out)],
        check=True,
    )


def upload(video, title, description):
    with open(video, "rb") as f:
        r = requests.post(
            f"{GRAPH}/{PAGE_ID}/videos",
            data={"title": title, "description": description, "access_token": PAGE_TOKEN},
            files={"source": f},
            timeout=900,
        )
    r.raise_for_status()
    return r.json()


def main():
    history = load_history()
    story = make_story(history)
    title = story["title"]
    print("Story:", title)
    print("Pollinations key is set:", "yes" if POLLINATIONS_KEY else "no")

    seed = random.randint(1, 10**6)
    scene_files = []
    last_img = None
    reused = 0
    for i, scene in enumerate(story["scenes"][:SCENES], start=1):
        voice = OUT / f"scene{i}.mp3"
        vid = OUT / f"scene{i}.mp4"
        try:
            img = make_image(scene["image_prompt"], OUT / f"scene{i}", seed)
            last_img = img
        except RuntimeError as e:
            if last_img is None:
                raise  # no picture at all: nothing to build a video from
            print(f"Picture for scene {i} failed, reusing the previous picture. ({e})")
            img = last_img
            reused += 1
        asyncio.run(make_voice(scene["narration"], voice))
        make_scene_video(img, voice, vid)
        scene_files.append(vid)
        print(f"Scene {i} done")

    joined = OUT / "joined.mp4"
    final = OUT / "final.mp4"
    join_scenes(scene_files, joined)
    music = pathlib.Path("music.mp3")
    if music.exists():
        add_music(joined, music, final)
    else:
        joined.replace(final)

    description = title + "\n\nAI-generated cartoon.\n#cartoon #funny #comedy #AI"
    if DRY_RUN:
        print("DRY_RUN is on: video saved to", final, "(not posted)")
    elif reused > 1:
        print(f"{reused} pictures were reused, so this video is NOT posted (quality too low).")
    else:
        print("Uploaded:", upload(final, title, description))

    history.append(title)
    HISTORY.write_text(json.dumps(history, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
"""
Fully automatic cartoon video agent (free).

Flow: Gemini writes a funny story (scenes) -> free image service draws each scene
      -> edge-tts voices each scene -> FFmpeg adds slow zoom + joins scenes
      -> (optional) background music -> upload to Facebook Page.

Environment variables (set as GitHub Secrets):
  GEMINI_API_KEY, FB_PAGE_ID, FB_PAGE_TOKEN
Optional:
  DRY_RUN   "true" (default) = save the video only, do NOT post
  LANGUAGE  language of the narration, default "Urdu (written in Urdu script)"
  VOICE     default ur-PK-AsadNeural  (English example: en-US-AndrewNeural)
  NICHE     what the stories are about
  GEMINI_MODEL  check the current free model name in Google AI Studio
Optional file: music.mp3 in the repo = quiet background music.
"""
import os, re, json, time, base64, asyncio, subprocess, pathlib, random
from urllib.parse import quote
import requests
import edge_tts

GEMINI_KEY = os.environ["GEMINI_API_KEY"]
PAGE_ID = os.environ.get("FB_PAGE_ID", "")
PAGE_TOKEN = os.environ.get("FB_PAGE_TOKEN", "")
# Models are tried in order; if one is unavailable (404) the next one is used.
MODELS = [m.strip() for m in os.environ.get(
    "GEMINI_MODEL", "gemini-3.5-flash-lite,gemini-3.8-flash,gemini-3.7-flash,gemini-3.5-flash").split(",")]
VOICE = os.environ.get("VOICE", "ur-PK-AsadNeural")
LANGUAGE = os.environ.get("LANGUAGE", "Urdu (written in Urdu script)")
NICHE = os.environ.get("NICHE", "funny everyday comedy between two friends in a small desi town")
DRY_RUN = os.environ.get("DRY_RUN", "true").lower() == "true"
POLLINATIONS_KEY = os.environ.get("POLLINATIONS_API_KEY", "")  # optional free key
IMAGE_PAUSE = int(os.environ.get("IMAGE_PAUSE", "60"))  # seconds to wait after each picture (free limit is 1 per 45 s)
USE_GEMINI_IMAGES = os.environ.get("USE_GEMINI_IMAGES", "false").lower() == "true"  # needs paid quota
IMAGE_MODELS = [m.strip() for m in os.environ.get("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image").split(",")]
SCENES = int(os.environ.get("SCENES", "5"))  # 5 scenes is about 30 seconds
GRAPH = "https://graph.facebook.com/v21.0"

# ---- EDIT THESE: make your OWN original characters (do not copy existing cartoons) ----
STYLE = ("colorful 2D cartoon, flat colors, thick black outlines, funny expressions, "
         "vertical composition, no text, no letters, family friendly, child safe, all characters fully clothed")
CHARACTERS = {
    "Chintu": "a short skinny cartoon boy with big round glasses, an orange cap and blue shorts",
    "Bhola": "a tall round cartoon man with a thick curly mustache, a green kurta and a big smile",
}
# ---------------------------------------------------------------------------------------

CONTENT_RULES = (
    "The story must be 100% clean and family-friendly, suitable for children and for every adult. "
    "NO adult, sexual or romantic jokes, NO double meanings, no bad words or insults, no violence, "
    "no alcohol, drugs or smoking, nothing about religion, politics, caste, ethnicity, body shaming "
    "or real people. The humor must come only from silly situations, misunderstandings and surprise."
)

OUT = pathlib.Path("output")
OUT.mkdir(exist_ok=True)
HISTORY = pathlib.Path("history.json")


def load_history():
    return json.loads(HISTORY.read_text()) if HISTORY.exists() else []


def gemini_json(prompt):
    """Ask Gemini and return the answer as parsed JSON. Tries each model, retries when busy."""
    r = None
    done = False
    for model in MODELS:
        for attempt in range(1, 4):
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"x-goog-api-key": GEMINI_KEY},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"responseMimeType": "application/json"},
                    },
                    timeout=60,
                )
            except requests.RequestException as e:
                # timeout or network problem: wait, then retry
                print(f"Model {model} attempt {attempt}: network error: {str(e)[:200]}")
                r = None
                time.sleep(15 * attempt)
                continue
            if r.status_code == 200:
                print("Using model:", model)
                done = True
                break
            print(f"Model {model} attempt {attempt} failed: {r.status_code} {r.text[:300]}")
            if r.status_code not in (429, 500, 503):
                break  # model not available for you: try the next one
            time.sleep(15 * attempt)  # temporary overload: wait longer each time
        if done:
            break
    if not done:
        raise RuntimeError("All Gemini models failed or are overloaded right now. Run again later.")
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    text = re.sub(r"```json|```", "", text).strip()
    return json.loads(text)


def story_is_clean(story):
    """Second, strict check by Gemini. Returns (True/False, reason)."""
    prompt = (
        "You are a strict reviewer of children's and family content. Read this cartoon story "
        "(narration and picture descriptions). Is it 100% clean and family-friendly, with NO adult, "
        "sexual or romantic content, NO double meanings, no bad words or insults, no violence, "
        "no alcohol, drugs or smoking, no jokes about religion, politics, caste, ethnicity or body shape, "
        "and no real people? Be strict: if you are not sure, answer false. "
        'Reply ONLY with JSON: {"clean": true or false, "reason": "short reason"}. '
        "Story: " + json.dumps(story, ensure_ascii=False)
    )
    verdict = gemini_json(prompt)
    return bool(verdict.get("clean")) is True, verdict.get("reason", "")


def make_story(history):
    names = ", ".join(CHARACTERS)
    prompt = (
        f"Write a short, funny, original cartoon story for a vertical video. Topic style: {NICHE}. "
        f"Characters (use only these names): {names}. Do not use any existing cartoon characters, "
        f"real people or brand names. The story has exactly {SCENES} scenes with a funny ending. "
        f"{CONTENT_RULES} "
        f"Narration language: {LANGUAGE}. Each narration is 1-2 short sentences (about 12-15 words). "
        "Each image_prompt is in English and describes only what is visible in that scene "
        "(who is there, what they do, the place). "
        f"Do NOT repeat these earlier titles: {history[-30:]}. "
        'Reply ONLY with JSON: {"title": "...", "scenes": [{"narration": "...", "image_prompt": "..."}]}'
    )
    for attempt in range(1, 4):
        story = gemini_json(prompt)
        if not story.get("scenes"):
            print("Story has no scenes, trying again")
            continue
        clean, reason = story_is_clean(story)
        if clean:
            return story
        print(f"Story rejected by the content check (attempt {attempt}): {reason}")
    raise RuntimeError("No clean story after 3 tries. Nothing was made or posted.")


POLLINATIONS_DEAD = False  # set to True if the free image service keeps failing


def ext_for(mime):
    mime = (mime or "").lower()
    if "png" in mime:
        return ".png"
    if "webp" in mime:
        return ".webp"
    return ".jpg"


def fetch_image(url, params, headers, stem, attempts, pause, label):
    """Download one picture. Returns the saved path, or None if every attempt failed."""
    for attempt in range(1, attempts + 1):
        wait = 20
        try:
            r = requests.get(url, params=params, headers=headers, timeout=180)
            ctype = r.headers.get("content-type", "")
            if r.status_code == 200 and ctype.startswith("image"):
                path = pathlib.Path(str(stem) + ext_for(ctype))
                path.write_bytes(r.content)
                time.sleep(pause)
                return path
            print(f"{label} attempt {attempt} failed: {r.status_code} {r.text[:300]}")
            if r.status_code in (401, 403):
                return None  # the key is wrong: retrying will not help
            m = re.search(r"[Rr]etry after (\d+)s", r.text)
            wait = int(m.group(1)) + 5 if m else 20 * min(attempt, 3)
        except requests.RequestException as e:
            print(f"{label} attempt {attempt} error: {str(e)[:150]}")
        time.sleep(wait)
    return None


def pollinations_image(full, stem, seed):
    global POLLINATIONS_DEAD
    prompt = quote(full)
    # 1) With a key: the new gen.pollinations.ai service (the old "Classic" address ignores keys)
    if POLLINATIONS_KEY:
        path = fetch_image(
            f"https://gen.pollinations.ai/image/{prompt}",
            {"width": 1080, "height": 1920, "seed": seed, "model": "flux"},
            {"Authorization": f"Bearer {POLLINATIONS_KEY}"},
            stem, attempts=3, pause=6, label="Pollinations (key)",
        )
        if path:
            return path
        print("The key route failed, trying the free route (slow, 1 picture per 45 s).")
    # 2) Free route: slow, limited to 1 picture per 45 s per IP address
    path = fetch_image(
        f"https://image.pollinations.ai/prompt/{prompt}",
        {"width": 1080, "height": 1920, "seed": seed, "nologo": "true"},
        {}, stem, attempts=6, pause=IMAGE_PAUSE, label="Pollinations (free)",
    )
    if path is None:
        POLLINATIONS_DEAD = True  # skip it for the remaining scenes
    return path


def gemini_image(full, stem):
    for model in IMAGE_MODELS:
        try:
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": GEMINI_KEY},
                json={
                    "contents": [{"parts": [{"text": full + " Vertical 9:16 image."}]}],
                    "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
                },
                timeout=120,
            )
            if r.status_code == 200:
                for part in r.json()["candidates"][0]["content"]["parts"]:
                    data = part.get("inlineData") or part.get("inline_data")
                    if data:
                        mime = data.get("mimeType") or data.get("mime_type")
                        path = pathlib.Path(str(stem) + ext_for(mime))
                        path.write_bytes(base64.b64decode(data["data"]))
                        return path
                print(f"Gemini image {model}: no image in the answer")
            else:
                print(f"Gemini image {model} failed: {r.status_code} {r.text[:200]}")
        except (requests.RequestException, KeyError, IndexError, ValueError) as e:
            print(f"Gemini image {model} error: {str(e)[:150]}")
    return None


def make_image(scene_prompt, stem, seed):
    """Returns the path of the saved image. Tries Pollinations first, then Gemini images."""
    cast = "; ".join(f"{n} is {d}" for n, d in CHARACTERS.items())
    full = f"{STYLE}. Characters: {cast}. Scene: {scene_prompt}"
    path = None
    if not POLLINATIONS_DEAD:
        path = pollinations_image(full, stem, seed)
    if path is None and USE_GEMINI_IMAGES:
        path = gemini_image(full, stem)
    if path is None:
        raise RuntimeError("Could not make an image. Add a free POLLINATIONS_API_KEY secret, or run again later. See the log above.")
    return path


async def make_voice(text, path):
    await edge_tts.Communicate(text, VOICE).save(str(path))


def audio_seconds(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def make_scene_video(img, audio, out):
    dur = audio_seconds(audio) + 0.4
    frames = int(dur * 30) + 5
    vf = (
        "scale=1620:2880:force_original_aspect_ratio=increase,crop=1620:2880,"
        "zoompan=z='min(zoom+0.0006,1.12)':d=%d:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30,"
        "format=yuv420p" % frames
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(img), "-i", str(audio), "-vf", vf, "-t", f"{dur:.2f}",
         "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-c:a", "aac", "-ar", "44100", "-ac", "2", str(out)],
        check=True,
    )


def join_scenes(scene_files, out):
    listing = OUT / "list.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in scene_files))
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out)],
        check=True,
    )


def add_music(video, music, out):
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video), "-stream_loop", "-1", "-i", str(music),
         "-filter_complex", "[1:a]volume=0.12[m];[0:a][m]amix=inputs=2:duration=first[a]",
         "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", str(out)],
        check=True,
    )


def upload(video, title, description):
    with open(video, "rb") as f:
        r = requests.post(
            f"{GRAPH}/{PAGE_ID}/videos",
            data={"title": title, "description": description, "access_token": PAGE_TOKEN},
            files={"source": f},
            timeout=900,
        )
    r.raise_for_status()
    return r.json()


def main():
    history = load_history()
    story = make_story(history)
    title = story["title"]
    print("Story:", title)
    print("Pollinations key is set:", "yes" if POLLINATIONS_KEY else "no")

    seed = random.randint(1, 10**6)
    scene_files = []
    last_img = None
    reused = 0
    for i, scene in enumerate(story["scenes"][:SCENES], start=1):
        voice = OUT / f"scene{i}.mp3"
        vid = OUT / f"scene{i}.mp4"
        try:
            img = make_image(scene["image_prompt"], OUT / f"scene{i}", seed)
            last_img = img
        except RuntimeError as e:
            if last_img is None:
                raise  # no picture at all: nothing to build a video from
            print(f"Picture for scene {i} failed, reusing the previous picture. ({e})")
            img = last_img
            reused += 1
        asyncio.run(make_voice(scene["narration"], voice))
        make_scene_video(img, voice, vid)
        scene_files.append(vid)
        print(f"Scene {i} done")

    joined = OUT / "joined.mp4"
    final = OUT / "final.mp4"
    join_scenes(scene_files, joined)
    music = pathlib.Path("music.mp3")
    if music.exists():
        add_music(joined, music, final)
    else:
        joined.replace(final)

    description = title + "\n\nAI-generated cartoon.\n#cartoon #funny #comedy #AI"
    if DRY_RUN:
        print("DRY_RUN is on: video saved to", final, "(not posted)")
    elif reused > 1:
        print(f"{reused} pictures were reused, so this video is NOT posted (quality too low).")
    else:
        print("Uploaded:", upload(final, title, description))

    history.append(title)
    HISTORY.write_text(json.dumps(history, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
