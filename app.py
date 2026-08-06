"""
Visual Product Search Engine — Streamlit Demo
------------------------------------------------
Lightweight public demo of the CLIP + FAISS multimodal search engine.
Reuses the same encoding/search logic as the FastAPI backend, packaged
for free, no-card hosting on Streamlit Community Cloud.
"""

import json
import os

import faiss
import numpy as np
import requests
import streamlit as st
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

st.set_page_config(page_title="Visual Product Search", page_icon="🔍", layout="wide")

EMBEDDING_DIM = 512
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CATALOG_PATH = os.path.join(os.path.dirname(__file__), "catalog.json")
INDEX_PATH = os.path.join(os.path.dirname(__file__), "catalog.index")


# ----------------------------------------------------------------------
# Cached resources — loaded once per session, shared across users
# ----------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading CLIP model (first load can take a minute)…")
def load_clip():
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    model.eval()
    return model, processor


@st.cache_resource(show_spinner="Loading product catalog and search index…")
def load_catalog_and_index():
    with open(CATALOG_PATH, "r") as f:
        catalog = {p["id"]: p for p in json.load(f)}
    index = faiss.read_index(INDEX_PATH)
    return catalog, index


def normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    norm = np.where(norm == 0, 1, norm)
    return (vec / norm).astype(np.float32)


def encode_image(model, processor, image: Image.Image) -> np.ndarray:
    inputs = processor(images=image.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        features = model.get_image_features(**inputs)
    return normalize(features.numpy().flatten())


def encode_text(model, processor, text: str) -> np.ndarray:
    inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        features = model.get_text_features(**inputs)
    return normalize(features.numpy().flatten())


def search(index, query_vector: np.ndarray, top_k: int = 10):
    query_vector = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
    scores, ids = index.search(query_vector, min(top_k, index.ntotal))
    return [(int(pid), float(score)) for pid, score in zip(ids[0], scores[0]) if pid != -1]


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------

st.title("🔍 AI-Powered Visual Product Search")
st.caption(
    "Live demo of a multimodal search engine built with CLIP + FAISS. "
    "Upload an image, type a description, or both — this is a lightweight demo of the "
    "same search logic that powers the full FastAPI + React application "
    "([GitHub repo](https://github.com/Vineet-Tripathi21/Visual-Search-Engine))."
)

model, processor = load_clip()
catalog, index = load_catalog_and_index()

st.sidebar.header("Search")
uploaded_image = st.sidebar.file_uploader("Upload a product image", type=["jpg", "jpeg", "png"])
text_query = st.sidebar.text_input("Or describe what you're looking for", placeholder="e.g. red leather shoes")
image_weight = st.sidebar.slider(
    "Image vs. text weight", 0.0, 1.0, 0.7, 0.1,
    help="Only used when both an image and text are provided.",
)
top_k = st.sidebar.slider("Number of results", 1, 20, 10)
run_search = st.sidebar.button("Search", type="primary")

if run_search:
    if not uploaded_image and not text_query.strip():
        st.warning("Upload an image and/or enter a text description to search.")
    else:
        with st.spinner("Encoding query and searching…"):
            if uploaded_image and text_query.strip():
                img_vec = encode_image(model, processor, Image.open(uploaded_image))
                txt_vec = encode_text(model, processor, text_query)
                query_vec = normalize(image_weight * img_vec + (1 - image_weight) * txt_vec)
            elif uploaded_image:
                query_vec = encode_image(model, processor, Image.open(uploaded_image))
            else:
                query_vec = encode_text(model, processor, text_query)

            results = search(index, query_vec, top_k=top_k)

        if not results:
            st.info("No results found.")
        else:
            st.subheader(f"Top {len(results)} results")
            cols = st.columns(4)
            for i, (product_id, score) in enumerate(results):
                product = catalog.get(product_id)
                if not product:
                    continue
                with cols[i % 4]:
                    try:
                        resp = requests.get(product["image_url"], timeout=5)
                        st.image(resp.content, use_container_width=True)
                    except Exception:
                        st.write("(image unavailable)")
                    st.markdown(f"**{product['name']}**")
                    st.caption(f"{product.get('brand', '')} · {product.get('category', '')}")
                    st.write(f"${product.get('price', 'N/A')}")
                    st.progress(min(max(score, 0.0), 1.0), text=f"{score * 100:.1f}% match")
else:
    st.info("👈 Upload an image or enter a text query in the sidebar, then click **Search**.")

st.divider()
st.caption(
    "Built with OpenAI CLIP (ViT-B/32) for semantic embeddings and FAISS for vector similarity search. "
    "Full production version uses FastAPI, React, and PostgreSQL — see the GitHub repo for the complete architecture."
)
