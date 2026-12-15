"""
Visual Product Search Engine — Streamlit Demo
------------------------------------------------
Rebuilt to match the real Home.jsx / FloatingSearchBar / ProductCard /
QuickViewModal React components: floating glass search bar, skeleton
loading, hover-lift product cards, and a Quick View comparison modal.
"""

import json
import os
import re
import time

import faiss
import numpy as np
import streamlit as st
import torch
from PIL import Image
import open_clip
from peft import PeftModel

st.set_page_config(page_title="LensFind — Visual Product Search", page_icon="🔎", layout="wide")

CUSTOM_CSS = """
<style>
:root {
    --primary: #6366f1;
    --violet: #8b5cf6;
    --text-primary: #0f172a;
    --text-secondary: #64748b;
    --border-light: #e2e8f0;
}

.stApp {
    background: linear-gradient(180deg, #f8f7fd 0%, #ffffff 400px);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
[data-testid="stSidebar"] { display: none; }
[data-testid="stMainBlockContainer"] { padding-top: 6rem; padding-bottom: 140px; }

h1, h2, h3 { color: var(--text-primary) !important; }

.lf-badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 16px; border-radius: 9999px;
    border: 1px solid var(--border-light); background: white;
    color: var(--text-secondary); font-size: 0.85rem; font-weight: 500;
    margin-bottom: 20px;
}
.lf-hero-title {
    font-size: 3rem; font-weight: 700; line-height: 1.1;
    color: var(--text-primary); text-align: center; margin-bottom: 14px;
    letter-spacing: -0.02em;
}
.lf-hero-title .accent {
    background: linear-gradient(90deg, var(--primary), var(--violet));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.lf-hero-sub {
    text-align: center; color: var(--text-secondary); font-size: 1.05rem;
    max-width: 620px; margin: 0 auto 32px auto;
}
.lf-feature-card {
    background: rgba(255,255,255,0.7); border: 1px solid var(--border-light);
    border-radius: 16px; padding: 20px; height: 100%;
}
.lf-feature-icon {
    width: 40px; height: 40px; border-radius: 10px; background: #eef0fe;
    color: var(--primary); display: flex; align-items: center; justify-content: center;
    font-size: 1.2rem; margin-bottom: 12px;
}
.lf-feature-title { font-weight: 700; color: var(--text-primary); margin-bottom: 4px; }
.lf-feature-desc { color: var(--text-secondary); font-size: 0.9rem; }

/* Tabs */
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 4px; border-bottom: none !important; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { display: none !important; }
[data-testid="stTabs"] button[role="tab"] { border-radius: 9999px !important; padding: 6px 18px !important; background: transparent; }
[data-testid="stTabs"] button[aria-selected="true"] { background: #eef0fe !important; }
[data-testid="stTabs"] button[aria-selected="true"] p { color: var(--primary) !important; font-weight: 700 !important; }
[data-testid="stTabs"] button[aria-selected="false"] p { color: var(--text-secondary) !important; }

/* Buttons */
button[kind="primary"], button[data-testid="baseButton-primary"] {
    background: linear-gradient(90deg, var(--primary), var(--violet)) !important;
    color: white !important; border: none !important; border-radius: 9999px !important;
    font-weight: 600 !important; padding: 8px 22px !important;
    box-shadow: 0 8px 20px rgba(99,102,241,0.25) !important;
}
button[kind="secondary"], button[data-testid="baseButton-secondary"] {
    background: white !important; color: var(--text-secondary) !important;
    border: 1px solid var(--border-light) !important; border-radius: 9999px !important; font-weight: 500 !important;
}
button[kind="secondary"]:hover { border-color: var(--primary) !important; color: var(--primary) !important; }

/* Floating glass search bar */
div.st-key-search_bar {
    position: fixed; bottom: 24px; left: 50%; transform: translateX(-50%);
    width: min(760px, 92vw); z-index: 999;
    background: rgba(255,255,255,0.85); backdrop-filter: blur(20px);
    border: 1px solid rgba(226,232,240,0.8); border-radius: 9999px;
    padding: 8px 10px; box-shadow: 0 8px 32px rgba(15,23,42,0.12);
}
div.st-key-search_bar [data-testid="stTextInput"] input { border: none !important; padding: 10px 4px !important; background: transparent !important; }
div.st-key-search_bar button[kind="secondary"] { border: none !important; background: #f1f5f9 !important; font-size: 1.05rem !important; border-radius: 9999px !important; }
div.st-key-search_controls {
    position: fixed; bottom: 92px; left: 50%; transform: translateX(-50%);
    width: min(760px, 92vw); z-index: 998;
    background: rgba(255,255,255,0.9); backdrop-filter: blur(20px);
    border: 1px solid rgba(226,232,240,0.8); border-radius: 20px;
    padding: 18px 22px; box-shadow: 0 8px 32px rgba(15,23,42,0.12);
}

/* Product cards */
[class*="st-key-card_"] { background: white; border-radius: 16px !important; transition: box-shadow 0.25s ease, transform 0.25s ease; }
[class*="st-key-card_"]:hover { transform: translateY(-3px); box-shadow: 0 16px 32px rgba(15,23,42,0.10); }
[class*="st-key-card_"] img { border-radius: 12px !important; aspect-ratio: 1/1; object-fit: contain; background: white; padding: 6px; }
.product-card-body { padding: 14px 16px 16px 16px; }
.product-category { text-transform: uppercase; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.05em; color: #94a3b8; }
.product-name { font-weight: 700; color: var(--text-primary); font-size: 1rem; margin: 3px 0 4px 0;
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; min-height: 2.6em; }
div.st-key-search_bar button[kind="primary"] { padding: 8px 12px !important; white-space: nowrap; }
.product-desc { color: var(--text-secondary); font-size: 0.83rem; margin-bottom: 8px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.product-price { font-weight: 700; color: var(--text-primary); font-size: 1.05rem; }
.relevance-bar-track { width: 100%; height: 5px; background: #f1f5f9; border-radius: 3px; margin-top: 8px; overflow: hidden; }
.relevance-bar-fill { height: 100%; background: linear-gradient(90deg, var(--primary), var(--violet)); border-radius: 3px; }

/* Skeleton */
.skeleton-card { background: white; border: 1px solid var(--border-light); border-radius: 16px; overflow: hidden; margin-bottom: 18px; }
.skeleton-img { aspect-ratio: 1/1; background: #e2e8f0; animation: pulse 1.4s ease-in-out infinite; }
.skeleton-line { height: 12px; background: #e2e8f0; border-radius: 6px; margin: 10px 14px; animation: pulse 1.4s ease-in-out infinite; }
@keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.5; } }

.lf-compare-box { background: white; border: 1px solid var(--border-light); border-radius: 16px; padding: 20px; }
.lf-compare-label { text-transform: uppercase; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.05em; color: var(--text-secondary); margin-bottom: 10px; }

::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 9999px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

CLIP_MODEL_NAME = "ViT-B-32-quickgelu"  # openai weights need QuickGELU; plain "ViT-B-32" drifts on open_clip >= 2.2x
CLIP_PRETRAINED = "openai"
# Same LoRA adapter that built catalog.index; queries must use it too or they drift from the index.
LORA_DIR = os.path.join(os.path.dirname(__file__), "clip_lora_finetuned")
CATALOG_PATH = os.path.join(os.path.dirname(__file__), "catalog.json")
INDEX_PATH = os.path.join(os.path.dirname(__file__), "catalog.index")
PLACEHOLDER_IMG = "https://placehold.co/400x500/f8f7fd/6366f1?text=No+Image"
CATALOG_PAGE = 48  # cards per "Load more"; every tab renders on each rerun, so never draw all 5k


@st.cache_resource(show_spinner="Loading model…")
def load_clip():
    model, _, preprocess = open_clip.create_model_and_transforms(CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED)
    model = PeftModel.from_pretrained(model, LORA_DIR)
    model.eval()
    return model, (preprocess, open_clip.get_tokenizer(CLIP_MODEL_NAME))


@st.cache_resource(show_spinner="Loading product catalog…", max_entries=1)  # drop the old catalog when the data changes
def load_catalog_and_index(data_version):  # data_version: reload when the data files change, not just the code
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        catalog = {p["id"]: p for p in json.load(f)}
    for p in catalog.values():
        p["_name_words"], p["_cat_words"] = words(p["name"]), words(p.get("category", ""))
    index = faiss.read_index(INDEX_PATH)
    return catalog, index


def normalize(vec):
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    norm = np.where(norm == 0, 1, norm)
    return (vec / norm).astype(np.float32)


def encode_image(model, processor, image):
    preprocess, _ = processor
    with torch.no_grad():
        features = model.encode_image(preprocess(image.convert("RGB")).unsqueeze(0))
    return normalize(features.numpy().flatten())


def encode_text(model, processor, text):
    _, tokenizer = processor
    with torch.no_grad():
        features = model.encode_text(tokenizer([text]))
    return normalize(features.numpy().flatten())


def stem(word):
    """Lightweight plural stemming (same as the backend): watches -> watch."""
    if word.endswith("ies") and len(word) > 5:
        return word[:-3] + "y"
    if word.endswith("es") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def words(text):
    return {stem(w) for w in re.findall(r"[a-z0-9]+", (text or "").lower())}


def search(index, catalog, query_vector, text="", top_k=12, margin=0.10):
    """CLIP score plus the backend's keyword boosts; drop results far below the best."""
    query_vector = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
    scores, ids = index.search(query_vector, index.ntotal)  # flat index: scoring all ~19k is cheap
    q = words(text)
    ranked = []
    for pid, score in zip(ids[0], scores[0]):
        product = catalog.get(int(pid))
        if pid == -1 or product is None:
            continue
        if q:
            if text.strip().lower() == product.get("category", "").lower():
                score += 0.30
            score += 0.25 * len(q & product["_cat_words"]) / len(q) + 0.15 * len(q & product["_name_words"]) / len(q)
        ranked.append((int(pid), float(score)))
    ranked.sort(key=lambda r: -r[1])
    if not ranked:
        return []
    # A small catalog may hold only a few true matches; don't pad the grid with noise.
    return [r for r in ranked[:top_k] if r[1] >= ranked[0][1] - margin]


def relative_relevance(scores):
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-6:
        return [100.0 for _ in scores]
    return [40 + 60 * (s - lo) / (hi - lo) for s in scores]


@st.dialog("Quick View")
def quick_view_dialog(product, relevance, query_image_bytes, query_text):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="lf-compare-label">Your query</div>', unsafe_allow_html=True)
        if query_image_bytes:
            st.image(query_image_bytes, width="stretch")
        elif query_text:
            st.markdown(
                f'<div style="color:#64748b;padding:50px 10px;text-align:center;font-style:italic;">"{query_text}"</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div style="color:#94a3b8;padding:50px 10px;text-align:center;">Text-only search</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="lf-compare-label">⇄ Best match</div>', unsafe_allow_html=True)
        st.image(product.get("image_url") or PLACEHOLDER_IMG, width="stretch")
    st.markdown(f"**{product['category']}**")
    st.markdown(f"### {product['name']}")
    st.caption(product.get("description", ""))
    st.markdown(f"### ${product.get('price', 0):,.2f}")
    if relevance is not None:
        st.caption(f"Similarity confidence: {relevance:.0f}%")
        st.progress(min(max(relevance / 100, 0.0), 1.0))


def render_product_card(product, relevance=None, query_image_bytes=None, query_text="", key_prefix="view"):
    card = st.container(border=True, key=f"card_{key_prefix}_{product['id']}")  # an unclosed <div> here rendered as a stray line
    # The browser loads the URL; fetching server-side blocked the page on 5k images.
    card.image(product.get("image_url") or PLACEHOLDER_IMG, width="stretch")
    card.markdown(
        f'<div class="product-card-body">'
        f'<div class="product-category">{product.get("category", "")}</div>'
        f'<div class="product-name">{product["name"]}</div>'
        f'<div class="product-desc">{product.get("description", "")}</div>'
        f'<div class="product-price">${product.get("price", 0):,.2f}</div>'
        + (f'<div class="relevance-bar-track"><div class="relevance-bar-fill" style="width:{relevance:.0f}%;"></div></div>' if relevance is not None else '')
        + '</div>',
        unsafe_allow_html=True,
    )
    if card.button("👁 View", key=f"{key_prefix}_{product['id']}", type="secondary", width="stretch"):
        quick_view_dialog(product, relevance, query_image_bytes, query_text)


def render_skeleton_card():
    st.markdown(
        '<div class="skeleton-card"><div class="skeleton-img"></div>'
        '<div class="skeleton-line" style="width:30%;"></div>'
        '<div class="skeleton-line" style="width:70%;"></div>'
        '<div class="skeleton-line" style="width:90%;"></div></div>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------
for key, default in [("results", None), ("search_time", None), ("text_query", ""),
                      ("category_filter", "All"), ("query_image_bytes", None),
                      ("is_searching", False), ("pending_uploaded", None), ("pending_text", ""),
                      ("catalog_limit", CATALOG_PAGE)]:
    if key not in st.session_state:
        st.session_state[key] = default

model, processor = load_clip()
catalog, index = load_catalog_and_index(os.path.getmtime(CATALOG_PATH) + os.path.getmtime(INDEX_PATH))
categories = sorted({p.get("category", "") for p in catalog.values() if p.get("category")})

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
logo_html = (
    '<div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">'
    '<div style="width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,#6366f1,#8b5cf6);'
    'display:flex;align-items:center;justify-content:center;font-size:1.1rem;flex-shrink:0;">&#128269;</div>'
    '<span style="font-weight:800;font-size:1.3rem;color:#0f172a;">Lens<span style="color:#6366f1;">Find</span></span>'
    '</div>'
)
st.markdown(logo_html, unsafe_allow_html=True)

tab_home, tab_catalog, tab_admin = st.tabs(["Home", "Catalog", "Admin"])

# ----------------------------------------------------------------------
# HOME TAB
# ----------------------------------------------------------------------
with tab_home:
    if not st.session_state.results and not st.session_state.is_searching:
        st.markdown('<div style="text-align:center;margin-top:10px;">', unsafe_allow_html=True)
        st.markdown('<span class="lf-badge">✨ Multimodal CLIP + FAISS visual search</span>', unsafe_allow_html=True)
        st.markdown(
            '<div class="lf-hero-title">Find products the way<br>you <span class="accent">see</span> them</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="lf-hero-sub">Drop an image, type a description, or blend both. '
            'Our visual engine ranks the closest matches from the catalog in real time — '
            'the same CLIP + FAISS logic that powers the full FastAPI + React app '
            '(<a href="https://github.com/Vineet-Tripathi21/Visual-Search-Engine" target="_blank">source on GitHub</a>).</div>',
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

        f1, f2, f3 = st.columns(3)
        for col, icon, title, desc in [
            (f1, "🔍", "Drop an image", "Upload or drag a photo of what you want."),
            (f2, "🪄", "Add keywords", "Refine with text like 'white leather'."),
            (f3, "✨", "Blend weights", "Tune image vs. text influence live."),
        ]:
            with col:
                st.markdown(
                    f'<div class="lf-feature-card"><div class="lf-feature-icon">{icon}</div>'
                    f'<div class="lf-feature-title">{title}</div>'
                    f'<div class="lf-feature-desc">{desc}</div></div>',
                    unsafe_allow_html=True,
                )

    # ---- Results / skeleton area ----
    if st.session_state.is_searching:
        st.write("")
        header_col1, header_col2 = st.columns([4, 1])
        with header_col1:
            st.subheader("Searching catalog…")
        cols = st.columns(4)
        for i in range(8):
            with cols[i % 4]:
                render_skeleton_card()

        # Do the actual search now, then rerun to show real results
        uploaded_image = st.session_state.pending_uploaded
        text_query = st.session_state.pending_text
        start = time.time()
        if uploaded_image and text_query.strip():
            img_vec = encode_image(model, processor, Image.open(uploaded_image))
            txt_vec = encode_text(model, processor, text_query)
            query_vec = normalize(0.7 * img_vec + 0.3 * txt_vec)
        elif uploaded_image:
            query_vec = encode_image(model, processor, Image.open(uploaded_image))
        else:
            query_vec = encode_text(model, processor, text_query)
        results = search(index, catalog, query_vec, text_query, top_k=12)
        st.session_state.results = results
        st.session_state.search_time = time.time() - start
        st.session_state.query_image_bytes = uploaded_image.getvalue() if uploaded_image else None
        st.session_state.is_searching = False
        st.rerun()

    elif st.session_state.results is not None:
        results = st.session_state.results
        header_col1, header_col2 = st.columns([4, 1])
        with header_col1:
            hc1, hc2 = st.columns([1, 6])
            if st.session_state.query_image_bytes:
                with hc1:
                    st.image(st.session_state.query_image_bytes, width=48)
                with hc2:
                    st.subheader("Top matches")
                    if st.session_state.text_query:
                        st.caption(f'for "{st.session_state.text_query}"')
            else:
                st.subheader("Top matches")
                if st.session_state.text_query:
                    st.caption(f'for "{st.session_state.text_query}"')
        with header_col2:
            if st.button("✕ Clear", type="secondary", width="stretch"):
                st.session_state.results = None
                st.session_state.query_image_bytes = None
                st.session_state.text_query = ""
                st.rerun()

        if not results:
            st.markdown('<p style="text-align:center;color:#64748b;padding:60px 0;">No matches found. Try different keywords.</p>', unsafe_allow_html=True)
        else:
            scores = [s for _, s in results]
            relevances = relative_relevance(scores)
            cols = st.columns(4)
            for i, ((product_id, _score), relevance) in enumerate(zip(results, relevances)):
                product = catalog.get(product_id)
                if not product:
                    continue
                with cols[i % 4]:
                    render_product_card(product, relevance, st.session_state.query_image_bytes, st.session_state.text_query, key_prefix="home")

    # ---- Floating search bar (always visible) ----
    with st.container(key="search_bar"):
        c_upload, c_text, c_settings, c_search = st.columns([0.7, 5, 0.7, 1.8], vertical_alignment="center")
        with c_upload:
            with st.popover("🖼️"):
                uploaded_image = st.file_uploader("Upload a product image", type=["jpg", "jpeg", "png"], key="uploader")
                if uploaded_image:
                    st.image(uploaded_image, caption="Query image", width=140)
        with c_text:
            text_query = st.text_input(
                "Describe it", value=st.session_state.text_query,
                placeholder="Describe it, or drop an image to find similar products…",
                label_visibility="collapsed",
            )
        with c_settings:
            with st.popover("⚙️"):
                image_weight = st.slider("Image vs. text weight", 0.0, 1.0, 0.7, 0.1)
        with c_search:
            run_search = st.button("🔎 Search", type="primary", width="stretch")

    if run_search:
        if not uploaded_image and not text_query.strip():
            st.toast("Upload an image and/or enter a text description to search.", icon="⚠️")
        else:
            st.session_state.pending_uploaded = uploaded_image
            st.session_state.pending_text = text_query
            st.session_state.text_query = text_query
            st.session_state.is_searching = True
            st.rerun()

# ----------------------------------------------------------------------
# CATALOG TAB
# ----------------------------------------------------------------------
with tab_catalog:
    st.markdown("### Browse the catalog")
    st.caption("Explore every product available for visual matching.")

    st.pills(
        "Category", ["All"] + categories, key="category_filter", label_visibility="collapsed",
        on_change=lambda: st.session_state.update(catalog_limit=CATALOG_PAGE),
    )
    selected = st.session_state.category_filter or "All"  # deselecting a pill gives None

    filtered = [
        p for p in catalog.values()
        if selected == "All" or p.get("category") == selected
    ]
    st.write("")
    grid_cols = st.columns(4)
    for i, product in enumerate(filtered[:st.session_state.catalog_limit]):
        with grid_cols[i % 4]:
            render_product_card(product, key_prefix="catalog")
    st.caption(f"Showing {min(st.session_state.catalog_limit, len(filtered))} of {len(filtered)} products")
    if st.session_state.catalog_limit < len(filtered) and st.button("Load more", key="catalog_more"):
        st.session_state.catalog_limit += CATALOG_PAGE
        st.rerun()

# ----------------------------------------------------------------------
# ADMIN TAB — read-only
# ----------------------------------------------------------------------
with tab_admin:
    st.markdown("### Catalog overview")
    st.caption("Read-only snapshot for this demo — full add/edit/delete tooling lives in the production app.")
    all_products = list(catalog.values())
    avg_price = sum(p.get("price", 0) for p in all_products) / len(all_products) if all_products else 0
    s1, s2, s3 = st.columns(3)
    for col, value, label in [(s1, len(all_products), "Total products"), (s2, len(categories), "Categories"), (s3, f"${avg_price:,.0f}", "Avg. price")]:
        with col:
            st.markdown(
                f'<div class="lf-feature-card" style="text-align:left;">'
                f'<div style="font-size:1.6rem;font-weight:800;color:#0f172a;">{value}</div>'
                f'<div style="color:#64748b;font-size:0.9rem;">{label}</div></div>',
                unsafe_allow_html=True,
            )
    st.write("")
    st.dataframe(
        [{"Product": p["name"], "Category": p.get("category", ""), "Price": f"${p.get('price', 0)}"} for p in all_products],
        width="stretch", hide_index=True,
    )