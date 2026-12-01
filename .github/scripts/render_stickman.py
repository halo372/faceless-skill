#!/usr/bin/env python3
"""Run the Colab Stickman video pipeline in a non-interactive CI job."""

from __future__ import annotations

import base64
from email.utils import parsedate_to_datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    from openai import APIError, BadRequestError, RateLimitError
except ImportError:
    API_ERROR_EXCEPTIONS = ()
    BAD_REQUEST_EXCEPTIONS = ()
    RATE_LIMIT_EXCEPTIONS = ()
else:
    API_ERROR_EXCEPTIONS = (APIError,)
    BAD_REQUEST_EXCEPTIONS = (BadRequestError,)
    RATE_LIMIT_EXCEPTIONS = (RateLimitError,)


ROOT = Path(os.environ.get("GITHUB_WORKSPACE", Path.cwd())).resolve()
SKILL = Path(__file__).resolve().parents[2] / "faceless-videos"
EXAMPLE = SKILL / "styles/stickman/example"
PROJECT_NAME = os.environ.get("PROJECT_NAME", "blackout-week")
PROJECT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
NARRATOR_VOICES = {
    "am_michael", "am_fenrir", "am_puck", "am_onyx", "bm_george",
    "bm_fable", "af_heart", "af_bella", "af_nicole", "bf_emma",
}
EXTRA_VOICES = (
    "'Friend': ('af_heart', 1.0), 'Boss': ('am_fenrir', 0.95), "
    "'Mom': ('af_bella', 0.95), 'Dad': ('bm_george', 0.95), "
    "'Kid': ('af_nicole', 1.08), 'Stranger': ('am_puck', 0.95), "
    "'Voice': ('am_onyx', 0.85)"
)
NVIDIA_FALLBACK_MODEL = "nvidia/nemotron-3.5-super-vl:free"
OPENROUTER_MIN_REQUEST_INTERVAL = 1.0
_last_openrouter_request = 0.0
_rate_limit_streak = 0


def run(
    args: list[str],
    cwd: Path,
    *,
    capture: bool = False,
    check: bool = True,
    env: dict[str, str] | None = None,
) -> str:
    if capture:
        result = subprocess.run(
            args, cwd=cwd, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, check=False, env=env,
        )
        print(result.stdout, end="")
        if check and result.returncode:
            raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(args)}")
        return result.stdout
    subprocess.run(args, cwd=cwd, check=check, env=env)
    return ""


def bool_env(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    return default if value is None else value.lower() in {"1", "true", "yes"}


def input_file(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"{name} must point inside the caller repository")
    if not path.is_file():
        raise FileNotFoundError(f"{name} does not exist: {path}")
    return path


def code_block(text: str) -> str:
    blocks = re.findall(r"```[A-Za-z0-9_-]*\n(.*?)```", text, re.S)
    return (max(blocks, key=len) if blocks else text).strip("\n") + "\n"


def openrouter_client():
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        return None
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("OpenAI client is missing; workflow dependency installation failed") from exc
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=key,
        max_retries=0,
        default_headers={
            "HTTP-Referer": "https://github.com/halo372/faceless-skill",
            "X-OpenRouter-Title": "Faceless Stickman Video Workflow",
        },
    )


def omni_router_client():
    key = os.environ.get("OMNI_ROUTER_API", "").strip()
    if not key:
        return None
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("OpenAI client is missing; workflow dependency installation failed") from exc
    base_url = os.environ.get(
        "OMNI_ROUTER_BASE_URL",
        "https://omnirouters.com/v1",
    ).rstrip("/")
    return OpenAI(base_url=base_url, api_key=key, max_retries=0)


def discover_free_models() -> list[dict]:
    request = Request(
        "https://openrouter.ai/api/v1/models",
        headers={"Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=15) as response:
            payload = json.load(response)
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(
            f"WARNING: Could not fetch OpenRouter's free-model list ({exc}); "
            "using only the configured model.",
            file=sys.stderr,
        )
        return []

    models = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        raise RuntimeError("OpenRouter's models endpoint returned an unexpected response")
    free_models = []
    for item in models:
        if not isinstance(item, dict) or not str(item.get("id", "")).endswith(":free"):
            continue
        architecture = item.get("architecture")
        input_modalities = architecture.get("input_modalities") if isinstance(architecture, dict) else None
        output_modalities = architecture.get("output_modalities") if isinstance(architecture, dict) else None
        endpoints = item.get("endpoints")
        if (
            isinstance(input_modalities, list)
            and "text" in input_modalities
            and isinstance(output_modalities, list)
            and "text" in output_modalities
            and isinstance(endpoints, list)
            and "/api/v1/chat/completions" in endpoints
        ):
            free_models.append(item)
    return free_models


def fallback_models(model: str, available_models: list[dict], messages: list[dict]) -> list[str]:
    needs_images = any(
        isinstance(message.get("content"), list)
        and any(
            isinstance(part, dict) and part.get("type") == "image_url"
            for part in message["content"]
        )
        for message in messages
        if isinstance(message, dict)
    )
    candidates = []
    for item in available_models:
        model_id = item.get("id")
        architecture = item.get("architecture")
        modalities = architecture.get("input_modalities", []) if isinstance(architecture, dict) else []
        if (
            isinstance(model_id, str)
            and model_id.endswith(":free")
            and "toolcall" not in model_id.casefold()
            and (not needs_images or "image" in modalities)
        ):
            candidates.append(model_id)
    nvidia_model = next(
        (item for item in available_models if item.get("id") == NVIDIA_FALLBACK_MODEL),
        None,
    )
    nvidia_supports_images = (
        isinstance(nvidia_model, dict)
        and "image" in nvidia_model.get("architecture", {}).get("input_modalities", [])
    )
    prioritized = (
        [NVIDIA_FALLBACK_MODEL]
        if isinstance(nvidia_model, dict) and (not needs_images or nvidia_supports_images)
        else []
    )
    preferred = [model] if "toolcall" not in model.casefold() else []
    return list(dict.fromkeys([*preferred, *prioritized, *candidates]))


def wait_for_openrouter_slot() -> None:
    global _last_openrouter_request
    now = time.monotonic()
    delay = OPENROUTER_MIN_REQUEST_INTERVAL - (now - _last_openrouter_request)
    if delay > 0:
        time.sleep(delay)
    _last_openrouter_request = time.monotonic()


def rate_limit_delay(error: Exception) -> float:
    global _rate_limit_streak
    _rate_limit_streak += 1
    headers = getattr(error, "response", None)
    headers = getattr(headers, "headers", None)
    retry_after = headers.get("Retry-After") if headers else None
    try:
        return max(0.0, float(retry_after))
    except (TypeError, ValueError):
        if retry_after:
            try:
                return max(0.0, parsedate_to_datetime(retry_after).timestamp() - time.time())
            except (TypeError, ValueError, OverflowError):
                pass
        return min(5.0 * (2 ** (_rate_limit_streak - 1)), 60.0)


def openrouter_completion(client, request: dict):
    global _rate_limit_streak
    wait_for_openrouter_slot()
    try:
        response = client.chat.completions.create(**request)
    except RATE_LIMIT_EXCEPTIONS as exc:
        delay = rate_limit_delay(exc)
        print(
            f"WARNING: OpenRouter rate limit received; cooling down for {delay:g}s "
            "before the next model.",
            file=sys.stderr,
        )
        time.sleep(delay)
        raise
    _rate_limit_streak = 0
    return response


def save_progress(path: Path | None, text: str) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(text, encoding="utf-8")
    temporary_path.replace(path)


def response_text(message) -> str | None:
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content if content.strip() else None
    if isinstance(content, list):
        text = "".join(
            part_text
            for part in content
            if getattr(part, "type", None) == "text"
            and isinstance(part_text := getattr(part, "text", None), str)
        )
        return text if text.strip() else None
    return None


def ask(
    client,
    model: str,
    system: str,
    messages: list[dict],
    available_models: list[dict],
    max_tokens: int = 32000,
    progress_path: Path | None = None,
    primary_client=None,
    primary_model: str = "",
) -> str:
    candidates = fallback_models(model, available_models, messages) if client else []
    print(f"Prepared {len(candidates)} OpenRouter fallback models.")
    request_messages = [{"role": "system", "content": system}, *messages]
    attempted: list[str] = []
    accumulated = ""

    if primary_client and primary_model:
        print(f"Trying OmniRoute model {primary_model} first.")
        primary_request = {
            "model": primary_model,
            "max_tokens": max_tokens,
            "messages": request_messages,
        }
        try:
            response = primary_client.chat.completions.create(**primary_request)
        except API_ERROR_EXCEPTIONS as exc:
            status = getattr(exc, "status_code", None)
            status_text = f" (HTTP {status})" if status else ""
            attempted.append(f"{primary_model} (request failed{status_text})")
            print(
                f"WARNING: OmniRoute request failed{status_text}; trying OpenRouter.",
                file=sys.stderr,
            )
        else:
            choices = getattr(response, "choices", [])
            choice = choices[0] if choices else None
            message = getattr(choice, "message", None)
            text = response_text(message)
            finish_reason = getattr(choice, "finish_reason", "unknown")
            if text:
                accumulated += text
                save_progress(progress_path, accumulated)
            if text and finish_reason != "length":
                return accumulated
            attempted.append(f"{primary_model} (finish reason: {finish_reason})")
            print(
                f"WARNING: OmniRoute model {primary_model} "
                f"{'output was truncated' if finish_reason == 'length' else 'returned no text'}; "
                "trying OpenRouter.",
                file=sys.stderr,
            )
    if primary_client and not primary_model:
        print(
            "WARNING: OMNI_ROUTER_API is set but OMNI_ROUTER_MODEL is empty; "
            "skipping OmniRoute and trying OpenRouter.",
            file=sys.stderr,
        )
    if not candidates and not (primary_client and primary_model):
        raise RuntimeError(
            "No OMNI_ROUTER_API or OPENROUTER_API_KEY was supplied for model generation."
        )

    for candidate_index, candidate_model in enumerate(candidates):
        current_messages = request_messages
        if accumulated:
            current_messages = [
                *request_messages,
                {"role": "assistant", "content": accumulated},
                {
                    "role": "user",
                    "content": (
                        "Your previous response was cut off. Continue exactly from its final character; "
                        "do not repeat any of it or add a new code fence. Return only the continuation."
                    ),
                },
            ]
        request = {
            "model": candidate_model,
            "max_tokens": max_tokens,
            "messages": current_messages,
        }

        try:
            response = openrouter_completion(client, request)
        except RATE_LIMIT_EXCEPTIONS:
            attempted.append(f"{candidate_model} (rate limited)")
            print(
                f"WARNING: OpenRouter model {candidate_model} was rate limited; "
                "trying another free model.",
                file=sys.stderr,
            )
            continue
        except BAD_REQUEST_EXCEPTIONS as exc:
            attempted.append(f"{candidate_model} (bad request)")
            status = getattr(exc, "status_code", 400)
            print(
                f"WARNING: OpenRouter model {candidate_model} rejected the chat request "
                f"(HTTP {status}); trying another free model.",
                file=sys.stderr,
            )
            continue
        choices = getattr(response, "choices", [])
        choice = choices[0] if choices else None
        message = getattr(choice, "message", None)
        text = response_text(message)
        finish_reason = getattr(choice, "finish_reason", "unknown")
        if not text and finish_reason == "length" and max_tokens < 32000:
            retry_max_tokens = min(max_tokens * 2, 32000)
            retry_request = {
                **request,
                "max_tokens": retry_max_tokens,
            }
            print(
                f"WARNING: OpenRouter model {candidate_model} hit the output limit; "
                f"retrying with max_tokens={retry_max_tokens}.",
                file=sys.stderr,
            )
            try:
                response = openrouter_completion(client, retry_request)
            except RATE_LIMIT_EXCEPTIONS:
                attempted.append(f"{candidate_model} (rate limited on retry)")
                print(
                    f"WARNING: OpenRouter model {candidate_model} was rate limited; "
                    "trying another free model.",
                    file=sys.stderr,
                )
                continue
            except BAD_REQUEST_EXCEPTIONS as exc:
                attempted.append(f"{candidate_model} (bad request on retry)")
                status = getattr(exc, "status_code", 400)
                print(
                    f"WARNING: OpenRouter model {candidate_model} rejected the retry "
                    f"(HTTP {status}); trying another free model.",
                    file=sys.stderr,
                )
                continue
            choices = getattr(response, "choices", [])
            choice = choices[0] if choices else None
            message = getattr(choice, "message", None)
            text = response_text(message)
            finish_reason = getattr(choice, "finish_reason", "unknown")

        response_model = getattr(response, "model", None)
        used_model = response_model if response_model in candidates else candidate_model
        if text:
            accumulated += text
            save_progress(progress_path, accumulated)
        if text and finish_reason != "length":
            save_progress(progress_path, accumulated)
            return accumulated

        attempted.append(f"{used_model} (finish reason: {finish_reason})")
        print(
            f"WARNING: OpenRouter model {used_model} "
            f"{'output was truncated' if finish_reason == 'length' else 'returned no text'}; "
            "trying another free model.",
            file=sys.stderr,
        )
        if candidate_index + 1 < len(candidates) and accumulated:
            print(
                f"Continuing the partial response with {candidates[candidate_index + 1]}.",
                file=sys.stderr,
            )

    raise RuntimeError(
        "Model providers could not complete a text response: "
        + "; ".join(attempted)
    )


def require_valid_settings() -> tuple[list[str], int, int]:
    if not PROJECT_RE.fullmatch(PROJECT_NAME):
        raise ValueError("project_name must be 1-64 letters, digits, dots, underscores, or hyphens")
    narrator = os.environ.get("NARRATOR", "am_michael")
    if narrator not in NARRATOR_VOICES:
        raise ValueError(f"narrator must be one of: {', '.join(sorted(NARRATOR_VOICES))}")
    model = os.environ.get("MODEL", "google/gemma-4-31b-it:free")
    if not model.endswith(":free"):
        raise ValueError("model must be an OpenRouter free-model ID ending in :free")
    aspects_setting = os.environ.get("ASPECTS", "both")
    if aspects_setting not in {"16x9", "9x16", "both"}:
        raise ValueError("aspects must be 16x9, 9x16, or both")
    aspects = ["16x9", "9x16"] if aspects_setting == "both" else [aspects_setting]
    target_seconds = int(os.environ.get("TARGET_SECONDS", "60"))
    workers = int(os.environ.get("WORKERS", "2"))
    rounds = int(os.environ.get("MAX_FIX_ROUNDS", "4"))
    if not 15 <= target_seconds <= 600:
        raise ValueError("target_seconds must be between 15 and 600")
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    if not 0 <= rounds <= 10:
        raise ValueError("max_fix_rounds must be between 0 and 10")
    return aspects, workers, rounds


def render_project(
    project: Path,
    name: str,
    aspects: list[str],
    workers: int,
    output_dir: Path | None = None,
) -> None:
    capture = ["node", "tools/capture.mjs"]
    run(capture + ["cues", "data/cues.json"], cwd=project)
    duration_output = run(
        capture + ["eval", "OP.duration()"], cwd=project, capture=True
    )
    duration = json.loads(duration_output.splitlines()[0])
    run(
        [str(SKILL / "scripts/py"), "tools/mix.py", ".", str(duration)],
        cwd=project,
    )
    renders = project / "renders"
    renders.mkdir(exist_ok=True)
    for aspect in aspects:
        master = renders / f"{name}_{aspect}_master.mp4"
        share = renders / f"{name}_{aspect}_share.mp4"
        env = dict(os.environ, AR=aspect)
        run(
            capture + ["video", str(master), "0", "-1", str(workers), "--audio"],
            cwd=project,
            env=env,
        )
        run(
            [
                "ffmpeg", "-v", "error", "-y", "-i", str(master),
                "-c:v", "libx264", "-crf", "22", "-tune", "grain",
                "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "copy",
                "-movflags", "+faststart", str(share),
            ],
            cwd=project,
        )
        master.unlink()
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(share, output_dir / share.name)
        print(f"Rendered: {share}")


def main() -> None:
    aspects, workers, max_fix_rounds = require_valid_settings()
    topic = os.environ.get("TOPIC", "What if every light in your city went out for a week?")
    model = os.environ.get("MODEL", "google/gemma-4-31b-it:free")
    narrator = os.environ.get("NARRATOR", "am_michael")
    target_seconds = int(os.environ.get("TARGET_SECONDS", "60"))
    review_pass = bool_env("REVIEW_PASS", True)
    primary_client = omni_router_client()
    primary_model = os.environ.get("OMNI_ROUTER_MODEL", "").strip() or "auto/best-free"
    client = openrouter_client()
    available_models = discover_free_models() if client else []
    has_model_provider = primary_client is not None or client is not None
    if available_models:
        print(
            f"OpenRouter found {len(available_models)} free chat models:"
        )
        for item in available_models:
            print(f"  - {item['id']}")

    run_suffix = "-".join(
        value for value in (os.environ.get("GITHUB_RUN_ID"), os.environ.get("GITHUB_RUN_ATTEMPT")) if value
    ) or "local"
    output_root = ROOT / "videos" / f"{PROJECT_NAME}-{run_suffix}"
    output_root.mkdir(parents=True, exist_ok=False)
    progress_dir = output_root / "generation-progress"
    if available_models:
        save_progress(
            progress_dir / "free-models.txt",
            "\n".join(item["id"] for item in available_models) + "\n",
        )
    project = output_root / PROJECT_NAME
    run(
        [
            "bash", str(SKILL / "scripts/new_video.sh"), "stickman",
            PROJECT_NAME, "--dir", str(output_root),
        ],
        cwd=ROOT,
        capture=True,
    )

    project_voice = project / "tools/voice.py"
    voice_source = project_voice.read_text(encoding="utf-8")
    voice_source, changed = re.subn(
        r"'narrator': \('[a-z_]+', [\d.]+\)",
        f"'narrator': ('{narrator}', 1.0)",
        voice_source,
        count=1,
    )
    if changed != 1:
        raise RuntimeError("Could not configure the narrator in the Stickman voice file")
    voice_source, changed = re.subn(
        r"('Neighbor': \('[^']+', [\d.]+\))\}",
        r"\1, " + EXTRA_VOICES + "}",
        voice_source,
        count=1,
    )
    if changed != 1:
        raise RuntimeError("Could not add the Colab character voices to the Stickman voice file")
    project_voice.write_text(voice_source, encoding="utf-8")
    speakers = [name for name in re.findall(r"'(\w+)': \('", voice_source) if name != "narrator"]
    style = (SKILL / "styles/stickman/STYLE.md").read_text(encoding="utf-8")
    example_script = (EXAMPLE / "script.txt").read_text(encoding="utf-8")
    provided_script = input_file("SCRIPT_PATH")

    script_prompt = (
        f"Write a NEW, original script for this topic: {topic}\n\n"
        f"Length: about {target_seconds} seconds of narration (roughly {int(target_seconds * 2.05)} words), 30-40 lines.\n"
        "Use EXACTLY the script.txt format of the example below (one line = one clause = one picture; "
        "'[beat 1.5]' for silent beats; 'One.' 'Two.' step lines if it is a list; a final question line). "
        "Do NOT reuse the example's story, lines or wording.\n"
        "Rules: second person; calm short sentences; the wish then the price in the first 10 seconds; escalation; "
        "a big hit about halfway; a twist right before the end; end on a question. Spell numbers as words for the voice. "
        "Use only real, well-known, correct facts (or make it clearly fiction). No gore. Characters other than the narrator "
        "may speak with lines like '[Friend] text'; allowed names: "
        + ", ".join(speakers)
        + ". Start the file with a '# TITLE — narrator: ...' comment line.\n\n"
        "Example script.txt (format only):\n```\n"
        + example_script
        + "\n```\n\nReturn ONLY the new script.txt content inside one ``` block."
    )
    system_script = (
        "You are a scriptwriter for the Stickman 'What if...?' video format. "
        "Follow this style guide:\n\n" + style
    )
    if provided_script:
        shutil.copyfile(provided_script, project / "script.txt")
    elif has_model_provider:
        reply = ask(
            client,
            model,
            system_script,
            [{"role": "user", "content": script_prompt}],
            available_models,
            max_tokens=6000,
            progress_path=progress_dir / "script.partial.txt",
            primary_client=primary_client,
            primary_model=primary_model,
        )
        (project / "script.txt").write_text(code_block(reply), encoding="utf-8")
    else:
        (project / "script_prompt.txt").write_text(
            system_script + "\n\n" + script_prompt, encoding="utf-8"
        )
        raise RuntimeError(
            "No OMNI_ROUTER_API, OPENROUTER_API_KEY, or script_path was supplied. The script prompt is in "
            f"{project / 'script_prompt.txt'}; provide both script_path and shots_path to run manually."
        )
    print((project / "script.txt").read_text(encoding="utf-8"))

    run([str(SKILL / "scripts/py"), "tools/voice.py", "."], cwd=project)
    run([str(SKILL / "scripts/py"), str(SKILL / "scripts/words.py"), "."], cwd=project)

    example_shots = (EXAMPLE / "src/shots.js").read_text(encoding="utf-8")
    reference_end = example_shots.find("// ── THE HOUR")
    if reference_end >= 0:
        example_shots = example_shots[:reference_end]
    lines = json.loads((project / "data/lines.json").read_text(encoding="utf-8"))["lines"]
    lines_text = "\n".join(
        f"{line['i']:>3} [{line['who']}] {line['start']:.2f}-{line['end']:.2f}  "
        f"{line['text'] or '(silent beat)'}"
        for line in lines
    )
    cues = sorted(
        set(
            re.findall(
                r"C\.get\('(\w+)'",
                (project / "tools/mix.py").read_text(encoding="utf-8"),
            )
        )
    )
    system_shots = (
        "You are the director/engineer for the Stickman video style. You write src/shots.js: a complete ES module "
        "for the existing canvas-2D engine. Follow this style guide exactly (the look is the product):\n\n"
        + style
    )
    shots_prompt = (
        f"Write a NEW src/shots.js for this story: {topic}\n\n"
        "NARRATION LINES (index, speaker, start-end seconds, text). Shots are keyed to words with wd(line, k) / "
        "cut(line, k):\n"
        + lines_text
        + "\n\nENGINE IMPORTS AND REFERENCE shots.js (only these imports exist; copy technique, not story):\n```js\n"
        + example_shots
        + "\n```\n\nREQUIREMENTS\n"
        "1. `export function buildShots()` returning the shot array; every narration line gets a picture; silent beats get a picture with no words.\n"
        "2. Unique shot ids; shots keyed by words (never hard-coded seconds except offsets); every cut lands 3 frames before its word via cut().\n"
        "3. Last shot is { id: 'END', at: ..., card: true, end: wd(n, -1).e + 3.4 } with the closing question and a 'PART 2' card; replace n with the actual final narration line index. "
        "Every `at` and `end` is a finite numeric timestamp in seconds; `end` must be after `at` and must NEVER be boolean (do not write `end: true`).\n"
        "4. Reuse the existing sets (living, hallway, bathroom, kitchen, facade, skyline, section, stove, desk, phone, ...) when the story fits; "
        "for anything else draw NEW sets/props inside this file in the same flat style (helper functions at the bottom like the reference does). "
        "Do not edit other files.\n"
        "5. Every cam has px/py/pw for the 9:16 cut; keep labels in the top 30%, nothing important in the bottom 20%.\n"
        "6. Step cards (stepCard) only if the script has 'One.' 'Two.' lines. Screen text must be short, spelled correctly and match the narration.\n"
        "7. Sound cues: use only these types in cues: "
        + ", ".join(cues)
        + ".\n8. Hero = the viewer ('you'), rust-orange hoodie, per the style guide. No gore.\n\n"
        "Return the COMPLETE file in one ```js block and nothing else."
    )

    provided_shots = input_file("SHOTS_PATH")
    if has_model_provider:
        messages = [{"role": "user", "content": shots_prompt}]
        review_dir = project / "review"
        review_dir.mkdir(exist_ok=True)
        reply = ""
        for round_number in range(max_fix_rounds + 1):
            reply = ask(
                client,
                model,
                system_shots,
                messages,
                available_models,
                max_tokens=16000,
                progress_path=progress_dir / f"shots-round-{round_number}.partial.js",
                primary_client=primary_client,
                primary_model=primary_model,
            )
            shots = code_block(reply)
            (project / "src/shots.js").write_text(shots, encoding="utf-8")
            (review_dir / f"shots.v{round_number}.js").write_text(shots, encoding="utf-8")
            check_output = run(
                ["node", "tools/capture.mjs", "check"],
                cwd=project,
                capture=True,
                check=False,
            )
            if not re.search(r"SCENE ERRORS|^ERROR|boot failed|EXCEPTION", check_output, re.M):
                print(f"Shots render clean (round {round_number})")
                break
            if round_number == max_fix_rounds:
                raise RuntimeError(
                    f"Shots still fail after {max_fix_rounds} repair rounds; see {review_dir}"
                )
            messages.extend(
                [
                    {"role": "assistant", "content": reply},
                    {
                        "role": "user",
                        "content": "node tools/capture.mjs check reported these errors:\n```\n"
                        + check_output[-4000:]
                        + "\n```\nFix them. Return the COMPLETE corrected src/shots.js in one ```js block and nothing else.",
                    },
                ]
            )
        else:
            raise RuntimeError("Shot generation did not complete")
    elif provided_shots:
        shutil.copyfile(provided_shots, project / "src/shots.js")
        check_output = run(
            ["node", "tools/capture.mjs", "check"],
            cwd=project,
            capture=True,
            check=False,
        )
        if re.search(r"SCENE ERRORS|^ERROR|boot failed|EXCEPTION", check_output, re.M):
            raise RuntimeError("Provided shots.js failed the Stickman scene check")
    else:
        (project / "shots_prompt.txt").write_text(
            system_shots + "\n\n" + shots_prompt, encoding="utf-8"
        )
        raise RuntimeError(
            "No OMNI_ROUTER_API, OPENROUTER_API_KEY, or shots_path was supplied. The shot prompt is in "
            f"{project / 'shots_prompt.txt'}; provide script_path and shots_path to run manually."
        )

    if has_model_provider and review_pass:
        review_image = project / "review/all.jpg"
        run(
            ["node", "tools/capture.mjs", "scenes", str(review_image), "all", "1", "0.2"],
            cwd=project,
            check=False,
        )
        if not review_image.is_file():
            raise RuntimeError("Visual review was requested, but Chrome did not produce the contact sheet")
        image_data = base64.b64encode(review_image.read_bytes()).decode("ascii")
        review_messages = messages + [
            {"role": "assistant", "content": reply},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_data}",
                        },
                    },
                    {
                        "type": "text",
                        "text": "This is a contact sheet of every shot (one frame each, with id and note). Check it against the style guide and the narration: "
                        "text overflowing or misspelled, empty or black frames, figures cut off or too big, a picture that does not match its line, missing hero or faces. "
                        "If everything is acceptable reply with exactly: OK. Otherwise return the COMPLETE corrected src/shots.js in one ```js block.",
                    },
                ],
            },
        ]
        review_reply = ask(
            client,
            model,
            system_shots,
            review_messages,
            available_models,
            progress_path=progress_dir / "visual-review.partial.js",
            primary_client=primary_client,
            primary_model=primary_model,
        )
        if review_reply.strip().upper().startswith("OK"):
            print("Visual review: OK")
        else:
            shots_file = project / "src/shots.js"
            previous = shots_file.read_text(encoding="utf-8")
            shots_file.write_text(code_block(review_reply), encoding="utf-8")
            check_output = run(
                ["node", "tools/capture.mjs", "check"],
                cwd=project,
                capture=True,
                check=False,
            )
            if re.search(r"SCENE ERRORS|^ERROR|boot failed|EXCEPTION", check_output, re.M):
                shots_file.write_text(previous, encoding="utf-8")
                print("Visual review edit failed the scene check; kept the previous shots.")
            else:
                print("Visual review edits applied.")

    if bool_env("RENDER_DEMO", True):
        demo_name = f"{PROJECT_NAME}-demo"
        run(
            [
                "bash", str(SKILL / "scripts/new_video.sh"), "stickman",
                demo_name, "--dir", str(output_root),
            ],
            cwd=ROOT,
            capture=True,
        )
        demo = output_root / demo_name
        run(["node", "tools/capture.mjs", "check"], cwd=demo)
        render_project(demo, f"{PROJECT_NAME}_demo", aspects, workers)

    final_videos = output_root / "final-videos"
    render_project(project, PROJECT_NAME, aspects, workers, output_dir=final_videos)
    print(f"Completed project: {project}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise
