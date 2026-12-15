# LensFind: Visual Product Search (Streamlit demo)

**▶ Live:** https://app-demo-xdge6qylmq9nvhkcagvnw6.streamlit.app/

Search 26,530 Amazon products across 40 categories by image, by text, or both. This is the Streamlit version of the [Visual Search Engine](https://github.com/Vineet-Tripathi21/Visual-Search-Engine) (FastAPI + React) and uses the same model and ranking.

## How it works

- **Model:** OpenCLIP ViT-B-32 (`openai` weights, QuickGELU) with the project's LoRA adapter (`clip_lora_finetuned/`). Queries are encoded with the same model that built the index.
- **Index:** `catalog.index` is an exact FAISS `IndexFlatIP` over 512-d image embeddings; `catalog.json` holds the product details.
- **Ranking:** CLIP similarity plus the backend's keyword boosts (category match +0.30, category words ×0.25, name words ×0.15, with whole words and simple plural stemming). Results more than 0.10 below the best match are dropped, so you won't get unrelated items just to fill the grid.
- **Images:** loaded by your browser straight from their URLs and shown whole in a square frame.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
The first run downloads the CLIP weights (~600 MB). The app uses about 1.1 GB of RAM, briefly peaking at about 1.6 GB while the model loads. That is close to Streamlit Community Cloud's free limit: if the app shows "over its resource limits", reboot it from **Manage app → Reboot app**.

## Update the catalog

The data is exported from the main project's backend:

```bash
cd Visual-Search-Engine/backend
python -m scripts.export_streamlit_data --limit 100000 --per-category 800 --dest_dir <path to this repo>
```
Commit `catalog.json` and `catalog.index` and push. Streamlit Cloud redeploys, and the app reloads the data because its cache is keyed on the files' timestamps. Keep `catalog.index` under GitHub's 100 MB file limit (about 2 MB per 1,000 products).
