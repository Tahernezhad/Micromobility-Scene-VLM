"""
Gradio demo: upload a street image, get the structured scene JSON.
"""

import gradio as gr

# Workaround for a bug in gradio 4.44.x: building the API schema for a JSON
# output hits a boolean `additionalProperties` and raises a TypeError.
import gradio_client.utils as _gc_utils

_orig_json_schema = _gc_utils._json_schema_to_python_type


def _safe_json_schema(schema, defs=None):
    if isinstance(schema, bool):
        return "Any"
    return _orig_json_schema(schema, defs)


_gc_utils._json_schema_to_python_type = _safe_json_schema

from inference import load_client, run_one, parse_json, MODEL_ID

CLIENT = load_client()


def analyse(image):
    if image is None:
        return {"error": "no image uploaded"}
    try:
        raw = run_one(CLIENT, image.convert("RGB"))
        return parse_json(raw)
    except Exception as e:
        return {"error": f"api_call_failed: {e}"}


demo = gr.Interface(
    fn=analyse,
    inputs=gr.Image(type="pil", label="Street image"),
    outputs=gr.JSON(label="Scene JSON"),
    title="Micromobility scene analysis (zero-shot VLM)",
    description=(
        f"Upload a street photo. A pre-trained vision-language model ({MODEL_ID}) "
        "reports the riding surface and which road users are visible. "
        "No fine-tuning; surface is best-effort and the least reliable field. "
        "Example images are provided in the assets/ folder."
    ),
    allow_flagging="never",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
