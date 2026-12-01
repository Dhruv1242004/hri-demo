"""LLM question generation: prompt, provider calls, response cache.

Providers (standard library only, no extra packages):
  anthropic  -> Claude Messages API   (needs ANTHROPIC_API_KEY)     default model claude-sonnet-5-5
  openai     -> Chat Completions API  (needs OPENAI_API_KEY)        model must be given
  groq       -> Groq (free tier)      (needs GROQ_API_KEY)          default model openai/gpt-oss-120b
  ollama     -> local Ollama server   (http://localhost:11434)       default model llama3.1:8b
  cache      -> read the cache only, never call a model

Responses are cached in results/llm_questions_cache.json keyed by layout seed, so every
experiment is reproducible without network access. Temperature is 0.
"""
import hashlib, json, os, re, time, urllib.error, urllib.request
from .config import GRID

CACHE_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "llm_questions_cache.json")
DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5", "groq": "openai/gpt-oss-120b", "ollama": "llama3.1:8b"}
GROQ_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")

SYSTEM = (
    "You help a kitchen-assistant robot work out which object a person wants. "
    "The robot may only ask yes/no questions. You write good questions for the scene and say "
    "exactly which objects would get a 'yes'. Reply with JSON only."
)

PROMPT = """Scene: a kitchen counter drawn as a {grid}x{grid} grid. Row 0 is the back of the counter,
row {last} the front edge where the person starts. Column 0 is the far left.
Each object has an id, a type, a color, a side of the counter and a grid cell (row, col):

{objects}

Write {n} different yes/no questions the robot could ask the person to narrow down which object
they want. Good questions split the objects roughly in half, and some should tell apart objects
that share type and color (for example by position: back or front, left or right within a side,
or next to another object). Phrase each question as a person would hear it, with no ids or
coordinates in the text (say "the red cup on the left", not "object 3").

For every question also give:
- "predicate": what the question means, in this JSON language, evaluated per object:
    {{"attr": "type"|"color"|"side", "value": "..."}}
    {{"row_max": r}}  (row <= r, nearer the back)     {{"row_min": r}}  (row >= r)
    {{"col_max": c}}  (column <= c)                   {{"col_min": c}}  (column >= c)
    {{"near": id, "within": k}}  (Manhattan distance to object id <= k; that object counts too)
    {{"any_of": [...]}}, {{"all_of": [...]}}, {{"not": {{...}}}}
- "yes_objects": the ids of every object for which the honest answer is "yes".

Return exactly: {{"questions": [{{"text": "...", "predicate": {{...}}, "yes_objects": [..]}}, ...]}}"""


def scene_lines(layout):
    return "\n".join(
        f"  id {g}: {layout.colors[g]} {layout.types[g]}, {layout.sides[g]} side, "
        f"cell (row {layout.objects[g][0]}, col {layout.objects[g][1]})"
        for g in range(len(layout.objects)))


def build_prompt(layout, n=12):
    return PROMPT.format(grid=GRID, last=GRID - 1, objects=scene_lines(layout), n=n)


def prompt_hash(layout, n=12):
    return hashlib.sha256((SYSTEM + build_prompt(layout, n)).encode()).hexdigest()[:16]


def parse_json(text):
    """Extract the first JSON object from a model reply (tolerates ```json fences)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    return json.loads(m.group(0))


def _post(url, payload, headers, timeout=120):
    # A named user agent: Cloudflare (in front of some APIs, e.g. Groq) rejects Python's default
    # "Python-urllib" agent with HTTP 403, error code 1010.
    req = urllib.request.Request(url, json.dumps(payload).encode(),
                                 {"content-type": "application/json", "accept": "application/json",
                                  "user-agent": "hri-demo/1.0 (+https://hri-demo.streamlit.app)", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:        # surface the provider's message (e.g. 429 quota)
        detail = e.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"HTTP {e.code} from {url.split('/')[2]}: {detail}") from None


def call_llm(provider, model, prompt, api_key=None):
    if provider == "groq":
        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("set GROQ_API_KEY")
        body = {"model": model, "temperature": 0, "max_completion_tokens": 6000,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
        if model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"          # fast answers; the task needs little reasoning
        base = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        out = _post(f"{base}/chat/completions", body,
                    {"authorization": f"Bearer {key}"}, timeout=60)
        return out["choices"][0]["message"]["content"]
    if provider == "anthropic":
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("set ANTHROPIC_API_KEY")
        out = _post("https://api.anthropic.com/v1/messages",
                    {"model": model, "max_tokens": 4000, "temperature": 0, "system": SYSTEM,
                     "messages": [{"role": "user", "content": prompt}]},
                    {"x-api-key": key, "anthropic-version": "2023-06-01"})
        return "".join(b.get("text", "") for b in out["content"])
    if provider == "openai":
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("set OPENAI_API_KEY")
        out = _post("https://api.openai.com/v1/chat/completions",
                    {"model": model, "temperature": 0,
                     "response_format": {"type": "json_object"},
                     "messages": [{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": prompt}]},
                    {"authorization": f"Bearer {key}"})
        return out["choices"][0]["message"]["content"]
    if provider == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        out = _post(f"{host}/api/chat",
                    {"model": model, "stream": False, "format": "json",
                     "options": {"temperature": 0},
                     "messages": [{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": prompt}]}, {}, timeout=600)
        return out["message"]["content"]
    raise ValueError(f"unknown provider {provider!r}")


def load_cache(path=CACHE_PATH):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_cache(cache, path=CACHE_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(cache, f, indent=1)


def get_response(layout, provider="cache", model=None, refresh=False, path=CACHE_PATH, n=12):
    """Parsed LLM response for a layout: from the cache, or from the model (then cached).
    Returns None if there is no usable response (callers then fall back to the templates)."""
    cache = load_cache(path)
    key = str(layout.seed)
    entry = cache.get(key)
    if entry and not refresh:
        return entry["response"]
    if provider == "cache":
        return None
    model = model or DEFAULT_MODELS.get(provider)
    if not model:
        raise ValueError(f"give --model for provider {provider}")
    text, err = None, None
    for attempt in range(3):
        try:
            text = call_llm(provider, model, build_prompt(layout, n))
            response = parse_json(text)
            break
        except Exception as e:          # network error or unparsable reply: retry, then give up
            err = e
            time.sleep(2 * (attempt + 1))
    else:
        print(f"  layout {key}: no usable reply ({err}); templates will be used")
        return None
    cache[key] = {"provider": provider, "model": model, "prompt_hash": prompt_hash(layout, n),
                  "created": time.strftime("%Y-%m-%d %H:%M:%S"), "raw": text, "response": response}
    save_cache(cache, path)
    return response


def generate_live(layout, provider="groq", model=None, api_key=None, n=12):
    """One live LLM call for a layout, nothing cached. Returns (parsed response, raw text, seconds).
    Raises on network, quota (HTTP 429) or parse errors, so callers can fall back to the cache."""
    model = model or DEFAULT_MODELS.get(provider)
    t0 = time.time()
    raw = call_llm(provider, model, build_prompt(layout, n), api_key=api_key)
    return parse_json(raw), raw, time.time() - t0
