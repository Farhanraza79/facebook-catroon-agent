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
import os, re, json, time, math, wave, array, base64, asyncio, subprocess, pathlib, random
from urllib.parse import quote
import requests
import edge_tts

GEMINI_KEY = os.environ["GEMINI_API_KEY"]
PAGE_ID = os.environ.get("FB_PAGE_ID", "")
PAGE_TOKEN = os.environ.get("FB_PAGE_TOKEN", "")
# Models are tried in order; if one is unavailable (404) the next one is used.
MODELS = [m.strip() for m in os.environ.get(
    "GEMINI_MODEL", "gemini-3.5-flash-lite,gemini-3.8-flash,gemini-3.7-flash,gemini-3.5-flash").split(",")]
VOICE = os.environ.get("VOICE", "ur-PK-AsadNeural")  # default voice if a speaker has none
# One voice per speaker. Change them with the settings ALI_VOICE, ZAIN_VOICE, NARRATOR_VOICE.
VOICES = {
    "Ali": os.environ.get("ALI_VOICE", "ur-PK-AsadNeural"),
    "Zain": os.environ.get("ZAIN_VOICE", "ur-IN-SalmanNeural"),
    "Narrator": os.environ.get("NARRATOR_VOICE", "ur-PK-UzmaNeural"),
}
# (speed, pitch) per speaker, to make the voices even more different
VOICE_STYLE = {
    "Ali": ("+8%", "+2Hz"),    # lively and a bit faster
    "Zain": ("-8%", "-6Hz"),     # calm, slower and lower
    "Narrator": ("+0%", "+0Hz"),
}
LANGUAGE = os.environ.get("LANGUAGE", "Urdu (written in Urdu script)")
NICHE = os.environ.get("NICHE", "funny everyday comedy between two friends in a small desi town")
DRY_RUN = os.environ.get("DRY_RUN", "true").lower() == "true"
POLLINATIONS_KEY = os.environ.get("POLLINATIONS_API_KEY", "")  # optional free key
GEMINI_BUDGET = int(os.environ.get("GEMINI_BUDGET_SEC", "420"))  # give up on Gemini after this many seconds from the start
FREE_GAP = int(os.environ.get("FREE_GAP", "46"))  # seconds between pictures on the free route (limit is 1 per 45 s)
USE_GEMINI_IMAGES = os.environ.get("USE_GEMINI_IMAGES", "false").lower() == "true"  # needs paid quota
IMAGE_MODELS = [m.strip() for m in os.environ.get("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image").split(",")]
MODE = os.environ.get("MODE", "video").lower()  # "video" = the picture-and-voice video, "flow_prompts" = write prompts for Google Flow
FLOW_SHOTS = int(os.environ.get("FLOW_SHOTS", "4"))  # 4 clips of 8 s = about 32 s (about 40 free credits)
FLOW_DIR = pathlib.Path("flow_prompts")
PLATFORMS = [p.strip().lower() for p in os.environ.get("PLATFORMS", "facebook").split(",") if p.strip()]
YOUTUBE_PRIVACY = os.environ.get("YOUTUBE_PRIVACY", "private")  # private, unlisted or public
VIDEOS_DIR = pathlib.Path("videos")  # every finished video is also saved here (synced to your laptop)
END_SFX = os.environ.get("END_SFX", "true").lower() == "true"  # funny sound at the end of the video
END_PAD = 2.2  # seconds added at the end so the sound can finish
SCENES = int(os.environ.get("SCENES", "6"))  # 6 short scenes is about 30 seconds
GRAPH = "https://graph.facebook.com/v21.0"

# ---- EDIT THESE: make your OWN original characters (do not copy existing cartoons) ----
STYLE = ("3D animated movie style, soft cinematic lighting, big expressive faces, colorful, "
         "vertical composition, no text, no letters, no logos, no brand names, "
         "family friendly, child safe, all characters fully clothed")
CHARACTERS = {
    "Zain": ("a young 3D cartoon man wearing a black baseball cap backwards, a thin mustache, "
              "a small chin beard, tired deadpan eyes with a calm unimpressed face, and a dark teal kurta"),
    "Ali": ("a young 3D cartoon man with big voluminous swept-up wavy black hair, thick eyebrows, "
               "a thin mustache, a short beard along the jaw, big excited eyes with a wide open-mouth grin, "
               "headphones around his neck and a white kurta with buttons"),
}
# Personalities: used by the story writer so the jokes come from how the two behave
PERSONALITIES = {
    "Ali": ("the funny one: he makes every scene funny with jokes, silly ideas and funny stories, "
               "and he usually starts the fun and drives the story"),
    "Zain": ("a little quiet and shy (not extremely): he speaks only when Ali or someone else talks to him, "
              "and his short, calm, dry replies and reactions are often the punchline"),
}

# ---------------------------------------------------------------------------------------

CONTENT_RULES = (
    "The story must be 100% clean and family-friendly, suitable for children and for every adult. "
    "NO adult, sexual or romantic jokes, NO double meanings, no bad words or insults, no violence, "
    "no alcohol, drugs or smoking, nothing about religion, politics, caste, ethnicity, body shaming "
    "or any other real people (the main characters are cartoon characters). The humor must come only from silly situations, misunderstandings and surprise."
)

OUT = pathlib.Path("output")
OUT.mkdir(exist_ok=True)
HISTORY = pathlib.Path("history.json")
T0 = time.time()


def tick(label):
    """Print the time since the run started, so the log shows where the time goes."""
    s = int(time.time() - T0)
    print(f"[{s // 60}m{s % 60:02d}s] {label}", flush=True)


def load_history():
    return json.loads(HISTORY.read_text()) if HISTORY.exists() else []


def gemini_json(prompt):
    """Ask Gemini and return the answer as parsed JSON. Tries each model, retries when busy."""
    r = None
    done = False
    for model in MODELS:
        for attempt in range(1, 3):
            if time.time() - T0 > GEMINI_BUDGET:
                raise RuntimeError("Gemini has been too slow or overloaded for too long. Run again later.")
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"x-goog-api-key": GEMINI_KEY},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"responseMimeType": "application/json"},
                    },
                    timeout=45,
                )
            except requests.RequestException as e:
                # timeout or network problem: wait, then retry
                print(f"Model {model} attempt {attempt}: network error: {str(e)[:200]}")
                r = None
                time.sleep(8 * attempt)
                continue
            if r.status_code == 200:
                print("Using model:", model)
                done = True
                break
            print(f"Model {model} attempt {attempt} failed: {r.status_code} {r.text[:300]}")
            if r.status_code not in (429, 500, 503):
                break  # model not available for you: try the next one
            time.sleep(8 * attempt)  # temporary overload: wait a little longer each time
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
        "and no real people other than the two cartoon main characters? Be strict: if you are not sure, answer false. "
        'Reply ONLY with JSON: {"clean": true or false, "reason": "short reason"}. '
        "Story: " + json.dumps(story, ensure_ascii=False)
    )
    verdict = gemini_json(prompt)
    return bool(verdict.get("clean")) is True, verdict.get("reason", "")


def make_story(history):
    names = ", ".join(CHARACTERS)
    personalities = "; ".join(f"{n} is {d}" for n, d in PERSONALITIES.items())
    prompt = (
        f"Write a short, funny, original cartoon story for a vertical video. Topic style: {NICHE}. "
        f"Characters (use only these names): {names}. Personalities: {personalities}. "
        "The jokes should come from these personalities, for example Ali's funny ideas and stories "
        "and Zain's quiet, dry reactions. The story is mostly a funny conversation: each scene has ONE speaker, "
        'who is "Ali", "Zain" or "Narrator". Use the Narrator only for a short intro or ending. '
        "Ali speaks often. Zain speaks only after Ali or someone else talks to him, with short replies. "
        'The "narration" field is exactly what that speaker says out loud, without the speaker name and without '
        "quotation marks. In image_prompt, show the speaker in the picture. "
        f"Do not use any existing cartoon characters, "
        f"real people or brand names. The story has exactly {SCENES} scenes with a funny ending. "
        f"{CONTENT_RULES} "
        f"Narration language: {LANGUAGE}. Each narration is 1-2 short sentences (about 12-15 words). "
        "Each image_prompt is in English and describes only what is visible in that scene "
        "(who is there, what they do, the place). "
        f"Do NOT repeat these earlier titles: {history[-30:]}. "
        'Reply ONLY with JSON: {"title": "...", "scenes": [{"speaker": "...", "narration": "...", "image_prompt": "..."}]}'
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


KEY_DEAD = False       # becomes True if the Pollinations key has no balance
LAST_FREE_TS = 0.0     # when the last free-route request finished


def wait_for_free_slot():
    """The free route allows 1 picture per 45 s, so wait only as long as needed."""
    gap = time.time() - LAST_FREE_TS
    if gap < FREE_GAP:
        time.sleep(FREE_GAP - gap)


def fetch_image(url, params, headers, stem, attempts, pause, label, free=False):
    """Download one picture. Returns the saved path, or None if every attempt failed."""
    global KEY_DEAD, LAST_FREE_TS
    for attempt in range(1, attempts + 1):
        wait = 20
        if free:
            wait_for_free_slot()
        try:
            r = requests.get(url, params=params, headers=headers, timeout=180)
            if free:
                LAST_FREE_TS = time.time()
            ctype = r.headers.get("content-type", "")
            if r.status_code == 200 and ctype.startswith("image"):
                path = pathlib.Path(str(stem) + ext_for(ctype))
                path.write_bytes(r.content)
                print(f"{label}: picture ready")
                time.sleep(pause)
                return path
            print(f"{label} attempt {attempt} failed: {r.status_code} {r.text[:300]}")
            if "INSUFFICIENT_BALANCE" in r.text:
                KEY_DEAD = True
                print("Your Pollinations balance is empty. Complete a Quest or top up at enter.pollinations.ai. "
                      "Using the slow free route for the rest of this run.")
                return None  # retrying cannot help
            if r.status_code in (401, 403):
                KEY_DEAD = True
                return None  # the key is wrong: retrying will not help
            m = re.search(r"[Rr]etry after (\d+)s", r.text)
            wait = int(m.group(1)) + 3 if m else 15 * min(attempt, 3)
        except requests.RequestException as e:
            print(f"{label} attempt {attempt} error: {str(e)[:150]}")
        time.sleep(wait)
    return None


def pollinations_image(full, stem, seed):
    global POLLINATIONS_DEAD
    prompt = quote(full)
    # 1) With a key that still has balance: the new gen.pollinations.ai service
    if POLLINATIONS_KEY and not KEY_DEAD:
        path = fetch_image(
            f"https://gen.pollinations.ai/image/{prompt}",
            {"width": 1080, "height": 1920, "seed": seed, "model": "flux"},
            {"Authorization": f"Bearer {POLLINATIONS_KEY}"},
            stem, attempts=2, pause=6, label="Pollinations (key)",
        )
        if path:
            return path
    # 2) Free route: slow, limited to 1 picture per 45 s per network
    path = fetch_image(
        f"https://image.pollinations.ai/prompt/{prompt}",
        {"width": 1080, "height": 1920, "seed": seed, "nologo": "true"},
        {}, stem, attempts=5, pause=0, label="Pollinations (free)", free=True,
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


def normalize_speaker(name):
    """Map any spelling like 'ali' or 'NARRATOR' to Ali / Zain / Narrator."""
    for key in VOICES:
        if str(name or "").strip().lower() == key.lower():
            return key
    return "Narrator"


async def make_voice(text, path, speaker=None):
    speaker = normalize_speaker(speaker)
    voice = VOICES.get(speaker, VOICE)
    rate, pitch = VOICE_STYLE.get(speaker, ("+0%", "+0Hz"))
    # try: voice with style, voice without style, then the default voice
    for v, r, p in [(voice, rate, pitch), (voice, "+0%", "+0Hz"), (VOICE, "+0%", "+0Hz")]:
        try:
            await edge_tts.Communicate(text, v, rate=r, pitch=p).save(str(path))
            return
        except Exception as e:
            print(f"Voice {v} ({r}, {p}) failed: {str(e)[:150]}")
    raise RuntimeError("Could not make the voice.")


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


SR = 44100


def write_wav(path, samples):
    peak = max(1e-9, max(abs(s) for s in samples))
    scale = 0.8 * 32767 / peak
    data = array.array("h", (int(s * scale) for s in samples))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


def fx_boing():
    out, phase = [], 0.0
    for i in range(int(SR * 1.2)):
        t = i / SR
        f = 220 + 160 * math.sin(2 * math.pi * 7 * t) * math.exp(-1.5 * t) + 120 * math.exp(-4 * t)
        phase += 2 * math.pi * f / SR
        out.append(math.sin(phase) * math.exp(-2.5 * t) + 0.3 * math.sin(2 * phase) * math.exp(-3 * t))
    return out


def fx_slide_whistle():
    out, phase = [], 0.0
    for i in range(int(SR * 1.4)):
        t = i / SR
        f = 400 + 1400 * (t / 0.9) ** 1.5 if t < 0.9 else 1800 - 900 * ((t - 0.9) / 0.5)
        f *= 1 + 0.01 * math.sin(2 * math.pi * 6 * t)
        phase += 2 * math.pi * f / SR
        env = min(1.0, t / 0.03) * (1.0 if t < 1.2 else max(0.0, (1.4 - t) / 0.2))
        out.append(math.sin(phase) * env)
    return out


def fx_sad_trombone():
    notes = [(233.1, 0.3), (220.0, 0.3), (207.7, 0.3), (196.0, 0.9)]
    out = []
    for idx, (f0, d) in enumerate(notes):
        phase = 0.0
        for i in range(int(SR * d)):
            t = i / SR
            f = f0
            if idx == len(notes) - 1:
                f = f0 * (1 - 0.06 * (t / d)) * (1 + 0.015 * math.sin(2 * math.pi * 5.5 * t))
            phase += 2 * math.pi * f / SR
            tone = sum(math.sin(k * phase) / k for k in range(1, 9))
            out.append(tone * min(1.0, t / 0.04) * min(1.0, (d - t) / 0.06))
    return out


def fx_rimshot():
    out = [0.0] * int(SR * 1.6)

    def add(start, samples):
        s = int(start * SR)
        for i, v in enumerate(samples):
            if s + i < len(out):
                out[s + i] += v

    drum, phase = [], 0.0
    for i in range(int(SR * 0.18)):
        t = i / SR
        phase += 2 * math.pi * (140 * math.exp(-12 * t) + 60) / SR
        drum.append(math.sin(phase) * math.exp(-14 * t))
    snare = [(random.uniform(-1, 1) * 0.8 + 0.4 * math.sin(2 * math.pi * 190 * i / SR)) * math.exp(-18 * i / SR)
             for i in range(int(SR * 0.15))]
    noise = [random.uniform(-1, 1) * math.exp(-4 * i / SR) for i in range(int(SR * 1.0))]
    cymbal = [noise[i] - noise[i - 1] if i else noise[0] for i in range(len(noise))]
    add(0.0, drum)
    add(0.22, snare)
    add(0.5, cymbal)
    return out


SYNTH_EFFECTS = {
    "boing": fx_boing,
    "slide_whistle": fx_slide_whistle,
    "sad_trombone": fx_sad_trombone,
    "rimshot": fx_rimshot,
}


def pick_effect():
    """Use your own sound files from the sfx folder if there are any, else a built-in cartoon sound."""
    folder = pathlib.Path("sfx")
    custom = [p for p in folder.glob("*") if p.suffix.lower() in (".mp3", ".wav", ".ogg", ".m4a")] if folder.is_dir() else []
    if custom:
        choice = random.choice(custom)
        print("End sound effect (your file):", choice.name)
        return choice
    name = random.choice(list(SYNTH_EFFECTS))
    path = OUT / f"fx_{name}.wav"
    write_wav(path, SYNTH_EFFECTS[name]())
    print("End sound effect (built-in):", name)
    return path


def add_end_effect(video, fx, out):
    dur = audio_seconds(video)
    delay = max(0, int((dur - 0.3) * 1000))
    fc = (
        f"[0:v]tpad=stop_mode=clone:stop_duration={END_PAD}[v];"
        f"[0:a]apad=pad_dur={END_PAD}[a0];"
        f"[1:a]atrim=0:{END_PAD},aformat=sample_rates=44100:channel_layouts=stereo,"
        f"volume=0.8,adelay={delay}|{delay}[fx];"
        "[a0][fx]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a]"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video), "-i", str(fx), "-filter_complex", fc,
         "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out)],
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


def upload_youtube(video, title, description):
    """Upload to YouTube (Shorts). Needs YOUTUBE_CLIENT_ID, YOUTUBE_CLIENT_SECRET, YOUTUBE_REFRESH_TOKEN."""
    cid = os.environ.get("YOUTUBE_CLIENT_ID")
    secret = os.environ.get("YOUTUBE_CLIENT_SECRET")
    refresh = os.environ.get("YOUTUBE_REFRESH_TOKEN")
    if not (cid and secret and refresh):
        raise RuntimeError("YouTube keys are not set")
    tok = requests.post(
        "https://oauth2.googleapis.com/token",
        data={"client_id": cid, "client_secret": secret, "refresh_token": refresh, "grant_type": "refresh_token"},
        timeout=60,
    )
    tok.raise_for_status()
    headers = {"Authorization": f"Bearer {tok.json()['access_token']}"}
    size = pathlib.Path(video).stat().st_size
    meta = {
        "snippet": {"title": title[:95], "description": description + "\n#Shorts", "categoryId": "23"},
        "status": {"privacyStatus": YOUTUBE_PRIVACY, "selfDeclaredMadeForKids": False},
    }
    start = requests.post(
        "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status",
        headers={**headers, "X-Upload-Content-Type": "video/mp4", "X-Upload-Content-Length": str(size)},
        json=meta,
        timeout=60,
    )
    start.raise_for_status()
    with open(video, "rb") as f:
        put = requests.put(start.headers["Location"], data=f, headers={"Content-Type": "video/mp4"}, timeout=900)
    put.raise_for_status()
    return {"youtube_video_id": put.json().get("id")}


PUBLISHERS = {"facebook": upload, "youtube": upload_youtube}
# Instagram and TikTok are not added yet: both need app approval or extra setup first.


def publish_all(video, title, description):
    """Post to every platform in PLATFORMS. One platform failing never stops the others."""
    for name in PLATFORMS:
        fn = PUBLISHERS.get(name)
        if fn is None:
            print(f"Unknown platform '{name}' (known: {', '.join(PUBLISHERS)})")
            continue
        try:
            print(f"{name}: posted ->", fn(video, title, description))
        except Exception as e:
            print(f"{name}: FAILED ->", str(e)[:300])


def save_copy(video, title, description):
    """Keep a copy of every video and its caption in the videos folder (it is synced to your laptop)."""
    VIDEOS_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H%M", time.gmtime())
    target = VIDEOS_DIR / f"{stamp}.mp4"
    target.write_bytes(pathlib.Path(video).read_bytes())
    (VIDEOS_DIR / f"{stamp}.txt").write_text(f"{title}\n\n{description}\n", encoding="utf-8")
    print("Saved a copy:", target)
    return target


def send_telegram(video, caption):
    """Optional: send the finished video to your Telegram (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not (token and chat):
        return
    try:
        with open(video, "rb") as f:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/sendVideo",
                data={"chat_id": chat, "caption": caption[:1000], "supports_streaming": "true"},
                files={"video": f},
                timeout=300,
            )
        print("Telegram:", "sent" if r.status_code == 200 else f"failed {r.status_code}")
    except requests.RequestException:
        print("Telegram: failed (network problem)")


FLOW_STYLE = ("Vertical 9:16, 3D animated movie style. Ali (first ingredient) is the funny, energetic one. "
              "Zain (second ingredient) is quiet and deadpan. Same outfits as the ingredients. "
              "No subtitles, no on-screen text, no logos, no music.")


def make_flow_pack(history):
    """Ask Gemini for one clean funny story as a few prompts for Google Flow (one prompt = one 8 s clip)."""
    personalities = "; ".join(f"{n} is {d}" for n, d in PERSONALITIES.items())
    prompt = (
        f"Write one short, funny, original story for {FLOW_SHOTS} AI video clips of 8 seconds each. "
        "The whole story happens in ONE place that you name in every shot. "
        f"Characters (use only these names): Ali and Zain. Personalities: {personalities}. "
        f"{CONTENT_RULES} "
        "Each shot is ONE prompt for an AI video model. Describe the action in English in 1-2 sentences, "
        'and include what is said like this: Ali says excitedly: "..." (the spoken words in Roman Urdu, '
        "at most 14 words per shot). Zain speaks only after Ali talks to him, with short calm replies. "
        "Shot 1 sets up the problem and the last shot has the funny ending. "
        f"Do NOT repeat these earlier titles: {history[-30:]}. "
        'Reply ONLY with JSON: {"title": "...", "shots": [{"prompt": "..."}]}'
    )
    for attempt in range(1, 4):
        pack = gemini_json(prompt)
        shots = [s for s in pack.get("shots", []) if isinstance(s, dict) and s.get("prompt")]
        if not shots:
            print("No shots in the answer, trying again")
            continue
        pack["shots"] = shots
        clean, reason = story_is_clean(pack)
        if clean:
            return pack
        print(f"Story rejected by the content check (attempt {attempt}): {reason}")
    raise RuntimeError("No clean story after 3 tries. Nothing was written.")


def send_telegram_text(text):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not (token and chat):
        return
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={"chat_id": chat, "text": text[:4000]}, timeout=60)
        print("Telegram:", "sent" if r.status_code == 200 else f"failed {r.status_code}")
    except requests.RequestException:
        print("Telegram: failed (network problem)")


def run_flow_mode(history):
    pack = make_flow_pack(history)
    title = pack.get("title", "Untitled")
    shots = pack["shots"][:FLOW_SHOTS]
    lines = [
        f"TITLE: {title}",
        "",
        "HOW TO USE (Google Flow): Video > Ingredients > add the Ali and Zain images > 9:16 > Veo 3.1 Lite > 8 s > 1 output.",
        "Paste the shots one by one, in order. Each shot makes one 8-second clip. Do not press retry too often: it uses credits.",
        "",
        f"CAPTION:\n{title}\n\nAI-generated cartoon.\n#cartoon #funny #comedy #AI",
        "",
    ]
    for i, shot in enumerate(shots, start=1):
        lines += [f"--- SHOT {i} (8 s) ---", f"{FLOW_STYLE} {shot['prompt']}", ""]
    text = "\n".join(lines)
    FLOW_DIR.mkdir(exist_ok=True)
    path = FLOW_DIR / f"{time.strftime('%Y-%m-%d_%H%M', time.gmtime())}.txt"
    path.write_text(text, encoding="utf-8")
    print(text)
    print("Saved:", path)
    send_telegram_text(text)
    history.append(title)
    HISTORY.write_text(json.dumps(history, ensure_ascii=False, indent=2))


def main():
    history = load_history()
    if MODE == "flow_prompts":
        run_flow_mode(history)
        return
    story = make_story(history)
    title = story["title"]
    print("Story:", title)
    tick("story ready")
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
        asyncio.run(make_voice(scene["narration"], voice, scene.get("speaker")))
        make_scene_video(img, voice, vid)
        scene_files.append(vid)
        print(f"Scene {i} done (speaker: {normalize_speaker(scene.get('speaker'))})")
        tick(f"scene {i} done")

    joined = OUT / "joined.mp4"
    final = OUT / "final.mp4"
    join_scenes(scene_files, joined)
    tick("scenes joined")
    if END_SFX:
        try:
            with_fx = OUT / "with_fx.mp4"
            add_end_effect(joined, pick_effect(), with_fx)
            joined = with_fx
        except Exception as e:  # the video is still fine without the sound effect
            print("End sound effect skipped:", str(e)[:200])
    music = pathlib.Path("music.mp3")
    if music.exists():
        add_music(joined, music, final)
    else:
        joined.replace(final)

    description = title + "\n\nAI-generated cartoon.\n#cartoon #funny #comedy #AI"
    save_copy(final, title, description)
    tick("video saved")
    send_telegram(final, title)
    if DRY_RUN:
        print("DRY_RUN is on: video saved, nothing was posted.")
    elif reused > 1:
        print(f"{reused} pictures were reused, so this video is NOT posted (quality too low).")
    else:
        publish_all(final, title, description)

    history.append(title)
    HISTORY.write_text(json.dumps(history, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
