"""Model interface for the micromobility scene demo.

Holds the prompt, the OpenAI client setup and the response parsing used by
app.py. The model (GPT-4o) is queried zero-shot and asked to return a small
JSON record: riding surface, presence of pedestrians, cyclists and
e-scooters, and a one-sentence caption.

Requires OPENAI_API_KEY in the environment or in a .env file.
"""

import base64
import io
import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

MODEL_ID = "gpt-4o"
MAX_TOKENS = 256
IMAGE_DETAIL = "high"  # "high" resolves small/distant objects better but costs more

SYSTEM_PROMPT = (
    "You are a perception module for a micromobility safety system. "
    "You look at an image of an urban street scene. "
    "Report only what is visibly present. Do not guess or invent objects. "
    "Return only valid JSON."
)

USER_PROMPT = (
    "Describe this scene. Return ONLY a JSON object with these exact keys: "
    "surface, pedestrians_present, cyclists_present, other_escooters_present, caption.\n"
    'surface must be one of: "pavement", "bike_lane", "road", "unknown".\n'
    "pedestrians_present, cyclists_present, other_escooters_present must be true or false.\n"
    "caption is one short sentence.\n"
    "No markdown, no code fences, no explanation. Just the JSON."
)

REQUIRED_KEYS = [
    "surface",
    "pedestrians_present",
    "cyclists_present",
    "other_escooters_present",
    "caption",
]


def load_client():
    load_dotenv()
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY not found. Set it in the environment or in a .env file."
        )
    return OpenAI(api_key=key)


def _image_to_data_url(pil_image):
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def run_one(client, pil_image):
    """Query the model on a single PIL image and return the raw response text."""
    data_url = _image_to_data_url(pil_image)
    response = client.chat.completions.create(
        model=MODEL_ID,
        max_tokens=MAX_TOKENS,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": USER_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url, "detail": IMAGE_DETAIL},
                    },
                ],
            },
        ],
    )
    return response.choices[0].message.content


def parse_json(raw):
    """Extract and validate the JSON object from the model output.

    Handles stray markdown fences and surrounding text; returns an error
    record instead of raising, so a bad response does not crash the app.
    """
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {"error": "no_json_found", "raw": raw}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as e:
        return {"error": f"bad_json: {e}", "raw": raw}
    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        data["_missing_keys"] = missing
    return data
