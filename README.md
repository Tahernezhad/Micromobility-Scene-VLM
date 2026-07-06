# Zero-Shot Micromobility Scene Analysis with a Vision-Language Model

This project turns an urban street image into a small, structured JSON record
describing the micromobility scene: the riding surface, whether pedestrians,
cyclists or other e-scooters are visible, and a one-sentence caption.

It uses a pre-trained vision-language model (OpenAI GPT-4o) with zero-shot
prompting only (no training and no fine-tuning). Inference runs through the
hosted API, so no GPU is required.

## Output schema

For each image the model returns:

```json
{
  "surface": "pavement | bike_lane | road | unknown",
  "pedestrians_present": true,
  "cyclists_present": false,
  "other_escooters_present": false,
  "caption": "one short sentence describing the scene"
}
```

The presence fields are the most reliable. `surface` is inferred from a
single frame and should be treated as best-effort.

## Repository layout

| File | Purpose |
| --- | --- |
| `app.py` | Gradio web demo: upload an image, see the parsed JSON |
| `inference.py` | Model interface used by the app: prompt, client setup, response parsing |
| `assets/` | Example street images for trying the demo |
| `requirements.txt` | Pinned dependencies for a reproducible setup |

## Setup

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your OpenAI API key:

```
OPENAI_API_KEY=sk-...
```

## Usage

```bash
python app.py
```

Open the printed URL (default http://127.0.0.1:7860), upload a street image
(example images are provided in `assets/`), and the parsed scene JSON is
shown next to it.

## Notes and limitations

- Images are sent to OpenAI's API; do not use images you are not allowed to share.
- The prompt instructs the model to report only what is visible and to keep
  judgement (e.g. "is this dangerous") out of the schema.

