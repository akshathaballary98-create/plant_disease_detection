import streamlit as st, json, io, os
from PIL import Image
from google import genai
from google.genai import types

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")

# Read the API key from .streamlit/secrets.toml (or an environment variable when deployed)
try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    st.error("API key not found. Add GEMINI_API_KEY to .streamlit/secrets.toml")
    st.stop()

client = genai.Client(api_key=api_key)

# Tried in order; if one is unavailable the next is used
MODELS = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash"]

PROMPT = """You are a plant pathology expert. Look at this image.
Reply ONLY with JSON in this format:
{
  "is_plant_leaf": true or false,
  "plant_name": "common name, or Unknown",
  "condition": "disease name, or Healthy",
  "confidence": "Low, Medium or High",
  "cause": "fungus, bacteria, virus, pest, nutrient deficiency, etc.",
  "symptoms": "visible symptoms",
  "solution": "treatment steps (organic and chemical options, follow label doses)",
  "prevention": "how to prevent it",
  "note": "any uncertainty, or a better photo tip"
}
If the image is not a plant leaf, set is_plant_leaf to false and leave other fields as "N/A"."""


def analyze(image_bytes):
    last_error = None
    for model in MODELS:
        try:
            resp = client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    PROMPT,
                ],
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            text = resp.text.replace("```json", "").replace("```", "").strip()
            return json.loads(text)
        except Exception as e:
            last_error = e
    raise last_error


st.title("🌿 AI Plant Disease Detection")
st.write("Upload a photo of any plant leaf.")

file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, use_container_width=True)

    img.thumbnail((1024, 1024))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)

    with st.spinner("Analyzing leaf..."):
        try:
            r = analyze(buf.getvalue())
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()

    if not r.get("is_plant_leaf"):
        st.warning("This doesn't look like a plant leaf. Please upload a clear leaf photo.")
    else:
        st.subheader(f"{r['plant_name']}: {r['condition']}")
        st.caption(f"Confidence: {r['confidence']}")
        st.markdown(f"**Cause:** {r['cause']}")
        st.markdown(f"**Symptoms:** {r['symptoms']}")
        st.markdown(f"**Solution:** {r['solution']}")
        st.markdown(f"**Prevention:** {r['prevention']}")
        if r.get("note"):
            st.info(r["note"])
        st.caption("AI-generated advice. Confirm with a local agriculture expert before using chemicals.")