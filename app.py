"""
Visual Product Search Engine — Streamlit Demo
------------------------------------------------
Lightweight public demo of the CLIP + FAISS multimodal search engine.
Styled to match the LensFind reference design (light theme, purple accent,
pill filters, query-vs-match comparison).
"""

import json
import os
import time

import faiss
import numpy as np
import requests
import streamlit as st
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

st.set_page_config(page_title="LensFind — Visual Product Search", page_icon="🔎", layout="wide")

# ----------------------------------------------------------------------
# Custom CSS — light theme, purple accent, matching the reference design
# ----------------------------------------------------------------------
CUSTOM_CSS = """
<style>
:root {
    --primary: #6366f1;
    --primary-light: #818cf8;
    --primary-tint: #eef0fe;
    --text-primary: #18181b;
    --text-secondary: #6b7280;
    --border-light: #e5e7eb;
    --card-bg: #ffffff;
}

.stApp {
    background: linear-gradient(180deg, #f6f5fc 0%, #ffffff 320px);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

[data-testid="stSidebar"] { display: none; }

h1, h2, h3 { color: var(--text-primary) !important; }

.lf-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 16px;
    border-radius: 9999px;
    border: 1px solid var(--border-light);
    background: white;
    color: var(--text-secondary);
    font-size: 0.85rem;
    font-weight: 500;
    margin-bottom: 20px;
}

.lf-hero-title {
    font-size: 3rem;
    font-weight: 800;
    line-height: 1.15;
    color: var(--text-primary);
    text-align: center;
    margin-bottom: 14px;
}

.lf-hero-title .accent { color: var(--primary); }

.lf-hero-sub {
    text-align: center;
    color: var(--text-secondary);
    font-size: 1.05rem;
    max-width: 640px;
    margin: 0 auto 32px auto;
}

.lf-feature-card {
    background: white;
    border: 1px solid var(--border-light);
    border-radius: 16px;
    padding: 20px;
    height: 100%;
}

.lf-feature-icon {
    width: 40px;
    height: 40px;
    border-radius: 10px;
    background: var(--primary-tint);
    color: var(--primary);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.2rem;
    margin-bottom: 12px;
}

.lf-feature-title { font-weight: 700; color: var(--text-primary); margin-bottom: 4px; }
.lf-feature-desc { color: var(--text-secondary); font-size: 0.9rem; }

/* Only PRIMARY buttons get the solid purple pill style */
button[kind="primary"], button[data-testid="baseButton-primary"] {
    background: var(--primary) !important;
    color: white !important;
    border: none !important;
    border-radius: 9999px !important;
    font-weight: 600 !important;
    padding: 8px 22px !important;
}
button[kind="primary"]:hover, button[data-testid="baseButton-primary"]:hover {
    background: var(--primary-light) !important;
}

/* SECONDARY buttons stay as neutral outlined pills */
button[kind="secondary"], button[data-testid="baseButton-secondary"] {
    background: white !important;
    color: var(--text-secondary) !important;
    border: 1px solid var(--border-light) !important;
    border-radius: 9999px !important;
    font-weight: 500 !important;
}
button[kind="secondary"]:hover, button[data-testid="baseButton-secondary"]:hover {
    border-color: var(--primary) !important;
    color: var(--primary) !important;
}

[data-testid="stTextInput"] input {
    border-radius: 9999px !important;
    border: 1px solid var(--border-light) !important;
    padding: 10px 18px !important;
    background: white !important;
    color: var(--text-primary) !important;
}

[data-testid="stFileUploaderDropzone"] {
    border-radius: 16px !important;
    border: 1px dashed var(--border-light) !important;
    background: white !important;
}
[data-testid="stFileUploaderDropzone"] * { color: var(--text-secondary) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] svg { fill: var(--text-secondary) !important; }

/* Tabs — pill-highlight style instead of default underline */
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 4px; border-bottom: none !important; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { display: none !important; }
[data-testid="stTabs"] button[role="tab"] {
    border-radius: 9999px !important;
    padding: 6px 18px !important;
    background: transparent;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    background: #eef0fe !important;
}
[data-testid="stTabs"] button[aria-selected="true"] p { color: var(--primary) !important; font-weight: 700 !important; }
[data-testid="stTabs"] button[aria-selected="false"] p { color: var(--text-secondary) !important; }
[data-testid="stTabs"] [data-testid="stTabsContainer"] { border-bottom: 1px solid var(--border-light); }

/* Unified search bar pill */
div.st-key-search_bar {
    background: white;
    border: 1px solid var(--border-light);
    border-radius: 9999px;
    padding: 6px 10px;
    display: flex;
    align-items: center;
}
div.st-key-search_bar [data-testid="stTextInput"] input {
    border: none !important;
    padding: 8px 4px !important;
}
div.st-key-search_bar button[kind="secondary"] {
    border: none !important;
    background: transparent !important;
    font-size: 1.1rem !important;
    padding: 4px 8px !important;
}
div.st-key-search_bar [data-testid="stPopoverButton"] { border: none !important; box-shadow: none !important; }

.product-card {
    background: var(--card-bg);
    border: 1px solid var(--border-light);
    border-radius: 16px;
    overflow: hidden;
    margin-bottom: 18px;
}
.product-card img { border-radius: 0 !important; }
.product-card-body { padding: 14px 16px 16px 16px; }
.product-category {
    text-transform: uppercase;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: var(--primary);
}
.product-name { font-weight: 700; color: var(--text-primary); font-size: 1rem; margin: 4px 0 4px 0; }
.product-desc { color: var(--text-secondary); font-size: 0.85rem; margin-bottom: 8px; }
.product-price { font-weight: 700; color: var(--text-primary); font-size: 1.05rem; }
.relevance-tag {
    float: right;
    background: var(--primary-tint);
    color: var(--primary);
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 10px;
    border-radius: 9999px;
}

.lf-compare-box {
    background: white;
    border: 1px solid var(--border-light);
    border-radius: 16px;
    padding: 20px;
}
.lf-compare-label {
    text-transform: uppercase;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
    margin-bottom: 10px;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

EMBEDDING_DIM = 512
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CATALOG_PATH = os.path.join(os.path.dirname(__file__), "catalog.json")
INDEX_PATH = os.path.join(os.path.dirname(__file__), "catalog.index")
PLACEHOLDER_IMG = "https://placehold.co/400x400/f6f5fc/6366f1?text=No+Image"

EXAMPLE_QUERIES = ["red leather handbag", "minimalist table lamp", "black wayfarer sunglasses", "leather backpack"]


# ----------------------------------------------------------------------
# Cached resources
# ----------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading model…")
def load_clip():
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    model.eval()
    return model, processor


@st.cache_resource(show_spinner="Loading product catalog…")
def load_catalog_and_index():
    with open(CATALOG_PATH, "r") as f:
        catalog = {p["id"]: p for p in json.load(f)}
    index = faiss.read_index(INDEX_PATH)
    return catalog, index


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_image_bytes(url: str):
    try:
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        return resp.content
    except Exception:
        return None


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


def search(index, query_vector: np.ndarray, top_k: int = 12):
    query_vector = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
    scores, ids = index.search(query_vector, min(top_k, index.ntotal))
    return [(int(pid), float(score)) for pid, score in zip(ids[0], scores[0]) if pid != -1]


def relative_relevance(scores):
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-6:
        return [100.0 for _ in scores]
    return [40 + 60 * (s - lo) / (hi - lo) for s in scores]


def render_product_card(product, relevance=None):
    st.markdown('<div class="product-card">', unsafe_allow_html=True)
    img_bytes = fetch_image_bytes(product["image_url"])
    st.image(img_bytes if img_bytes else PLACEHOLDER_IMG, use_container_width=True)
    st.markdown(
        f'<div class="product-card-body">'
        f'<div class="product-category">{product.get("category", "")}</div>'
        f'<div class="product-name">{product["name"]}</div>'
        f'<div class="product-desc">{product.get("description", "")[:70]}</div>'
        f'<div class="product-price">${product.get("price", "N/A")}'
        + (f'<span class="relevance-tag">{relevance:.0f}% match</span>' if relevance is not None else '')
        + '</div></div></div>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------
for key, default in [("results", None), ("search_time", None), ("text_query", ""),
                      ("category_filter", "All"), ("query_image_bytes", None)]:
    if key not in st.session_state:
        st.session_state[key] = default

model, processor = load_clip()
catalog, index = load_catalog_and_index()
categories = sorted({p.get("category", "") for p in catalog.values() if p.get("category")})

# ----------------------------------------------------------------------
# Header / nav
# ----------------------------------------------------------------------
nav_col1, nav_col2 = st.columns([3, 2])
with nav_col1:
    logo_html = (
        '<div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">'
        '<div style="width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,#6366f1,#8b5cf6);'
        'display:flex;align-items:center;justify-content:center;font-size:1.1rem;flex-shrink:0;">&#128269;</div>'
        '<span style="font-weight:800;font-size:1.3rem;color:#18181b;">Lens'
        '<span style="color:#6366f1;">Find</span></span>'
        '</div>'
    )
    st.markdown(logo_html, unsafe_allow_html=True)

tab_home, tab_catalog, tab_admin = st.tabs(["Home", "Catalog", "Admin"])

# ----------------------------------------------------------------------
# HOME TAB — hero + search
# ----------------------------------------------------------------------
with tab_home:
    st.markdown('<div style="text-align:center;margin-top:10px;">', unsafe_allow_html=True)
    st.markdown('<span class="lf-badge">✨ Multimodal CLIP + FAISS visual search</span>', unsafe_allow_html=True)
    st.markdown(
        '<div class="lf-hero-title">Find products the way<br>you <span class="accent">see</span> them</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="lf-hero-sub">Drop an image, type a description, or blend both. '
        'This engine ranks the closest matches from a 150+ product catalog in real time — '
        'the same CLIP + FAISS logic that powers the full FastAPI + React app '
        '(<a href="https://github.com/Vineet-Tripathi21/Visual-Search-Engine" target="_blank">source on GitHub</a>).</div>',
        unsafe_allow_html=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3)
    for col, icon, title, desc in [
        (f1, "🖼️", "Drop an image", "Upload a photo of what you want."),
        (f2, "🔤", "Add keywords", "Refine with text like 'white leather'."),
        (f3, "🎚️", "Blend weights", "Tune image vs. text influence live."),
    ]:
        with col:
            st.markdown(
                f'<div class="lf-feature-card"><div class="lf-feature-icon">{icon}</div>'
                f'<div class="lf-feature-title">{title}</div>'
                f'<div class="lf-feature-desc">{desc}</div></div>',
                unsafe_allow_html=True,
            )

    st.write("")

    # --- Unified search bar: upload (popover) | text input | settings (popover) | search button ---
    uploaded_image = None
    image_weight = 0.7
    top_k = 12
    with st.container(key="search_bar"):
        c_upload, c_text, c_settings, c_search = st.columns([0.7, 6, 0.7, 1.3], vertical_alignment="center")
        with c_upload:
            with st.popover("🖼️", use_container_width=False):
                uploaded_image = st.file_uploader(
                    "Upload a product image", type=["jpg", "jpeg", "png"], key="uploader"
                )
                if uploaded_image:
                    st.image(uploaded_image, caption="Query image", width=140)
        with c_text:
            text_query = st.text_input(
                "Describe it",
                value=st.session_state.text_query,
                placeholder="Describe it, or drop an image to find similar products…",
                label_visibility="collapsed",
            )
        with c_settings:
            with st.popover("⚙️", use_container_width=False):
                image_weight = st.slider("Image vs. text weight", 0.0, 1.0, 0.7, 0.1)
                top_k = st.slider("Number of results", 4, 20, 12)
        with c_search:
            run_search = st.button("🔎 Search", type="primary", use_container_width=True)

    st.markdown(
        "<div style='text-align:center;color:#9aa0a6;font-size:0.85rem;margin-top:10px;'>Try: "
        + " · ".join(EXAMPLE_QUERIES) + "</div>",
        unsafe_allow_html=True,
    )

    if run_search:
        if not uploaded_image and not text_query.strip():
            st.warning("Upload an image and/or enter a text description to search.")
        else:
            start = time.time()
            with st.spinner("Searching…"):
                if uploaded_image and text_query.strip():
                    img_vec = encode_image(model, processor, Image.open(uploaded_image))
                    txt_vec = encode_text(model, processor, text_query)
                    query_vec = normalize(image_weight * img_vec + (1 - image_weight) * txt_vec)
                elif uploaded_image:
                    query_vec = encode_image(model, processor, Image.open(uploaded_image))
                else:
                    query_vec = encode_text(model, processor, text_query)

                results = search(index, query_vec, top_k=top_k)

            st.session_state.results = results
            st.session_state.search_time = time.time() - start
            st.session_state.query_image_bytes = uploaded_image.getvalue() if uploaded_image else None

    if st.session_state.results is not None:
        results = st.session_state.results
        if not results:
            st.info("No results found. Try a different image or description.")
        else:
            scores = [s for _, s in results]
            relevances = relative_relevance(scores)

            # Query vs. Best match comparison
            best_product = catalog.get(results[0][0])
            if best_product:
                st.write("")
                cmp1, cmp2 = st.columns(2)
                with cmp1:
                    st.markdown('<div class="lf-compare-box">', unsafe_allow_html=True)
                    st.markdown('<div class="lf-compare-label">Your query</div>', unsafe_allow_html=True)
                    if st.session_state.query_image_bytes:
                        st.image(st.session_state.query_image_bytes, use_container_width=True)
                    else:
                        st.markdown(
                            f'<div style="color:#6b7280;padding:40px 0;text-align:center;">'
                            f'"{text_query}"</div>',
                            unsafe_allow_html=True,
                        )
                    st.markdown('</div>', unsafe_allow_html=True)
                with cmp2:
                    st.markdown('<div class="lf-compare-box">', unsafe_allow_html=True)
                    st.markdown('<div class="lf-compare-label">⇄ Best match</div>', unsafe_allow_html=True)
                    img_bytes = fetch_image_bytes(best_product["image_url"])
                    st.image(img_bytes if img_bytes else PLACEHOLDER_IMG, use_container_width=True)
                    st.markdown(f"**{best_product['name']}**")
                    st.caption(best_product.get("description", ""))
                    st.markdown(f"**${best_product.get('price', 'N/A')}**")
                    st.markdown('</div>', unsafe_allow_html=True)

            st.write("")
            meta1, meta2 = st.columns([3, 1])
            with meta1:
                st.subheader(f"{len(results)} results")
            with meta2:
                if st.session_state.search_time is not None:
                    st.caption(f"Searched in {st.session_state.search_time:.2f}s")

            cols = st.columns(4)
            for i, ((product_id, _score), relevance) in enumerate(zip(results, relevances)):
                product = catalog.get(product_id)
                if not product:
                    continue
                with cols[i % 4]:
                    render_product_card(product, relevance)

            st.caption(
                "Match % is a relevance ranking within this result set, not a classification accuracy score."
            )

# ----------------------------------------------------------------------
# CATALOG TAB — browse with category pills
# ----------------------------------------------------------------------
with tab_catalog:
    st.markdown("### Browse the catalog")
    st.caption("Explore every product available for visual matching.")

    pill_cols = st.columns(len(categories) + 1)
    with pill_cols[0]:
        if st.button("All", key="cat_all", type="primary" if st.session_state.category_filter == "All" else "secondary"):
            st.session_state.category_filter = "All"
            st.rerun()
    for i, cat in enumerate(categories):
        with pill_cols[i + 1]:
            if st.button(cat, key=f"cat_{cat}", type="primary" if st.session_state.category_filter == cat else "secondary"):
                st.session_state.category_filter = cat
                st.rerun()

    filtered = [
        p for p in catalog.values()
        if st.session_state.category_filter == "All" or p.get("category") == st.session_state.category_filter
    ]

    st.write("")
    grid_cols = st.columns(4)
    for i, product in enumerate(filtered):
        with grid_cols[i % 4]:
            render_product_card(product)

# ----------------------------------------------------------------------
# ADMIN TAB — read-only catalog stats
# (This demo has no database, so it's view-only rather than faking
#  working edit/delete controls. The real admin dashboard with full
#  CRUD lives in the FastAPI + React app — see GitHub.)
# ----------------------------------------------------------------------
with tab_admin:
    st.markdown("### Catalog overview")
    st.caption("Read-only snapshot for this demo — full add/edit/delete tooling lives in the production app.")

    all_products = list(catalog.values())
    avg_price = sum(p.get("price", 0) for p in all_products) / len(all_products) if all_products else 0

    s1, s2, s3 = st.columns(3)
    for col, value, label in [
        (s1, len(all_products), "Total products"),
        (s2, len(categories), "Categories"),
        (s3, f"${avg_price:,.0f}", "Avg. price"),
    ]:
        with col:
            st.markdown(
                f'<div class="lf-feature-card" style="text-align:left;">'
                f'<div style="font-size:1.6rem;font-weight:800;color:#18181b;">{value}</div>'
                f'<div style="color:#6b7280;font-size:0.9rem;">{label}</div></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    st.dataframe(
        [
            {"Product": p["name"], "Category": p.get("category", ""), "Price": f"${p.get('price', 0)}"}
            for p in all_products
        ],
        use_container_width=True,
        hide_index=True,
    )