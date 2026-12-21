"""Modal serverless GPU app for ColPali visual embedding (pages + queries).

All visual embedding runs on Modal T4 GPU — no Railway visual-service needed.
Container idles for 2 min before shutdown (warm containers for subsequent calls).

Deploy: `modal deploy modal_visual/app.py`
Test:   `modal run modal_visual/app.py`
"""

import modal

app = modal.App("leepi-visual")


def download_model() -> None:
    """Pre-download ColPali model weights into the container image."""
    from huggingface_hub import snapshot_download

    snapshot_download("vidore/colqwen2-v1.0")


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "colpali-engine==0.3.8",
        "torch>=2.2.0",
        "transformers>=4.40.0,<4.50.0",
        "Pillow>=10.2.0",
        "numpy<2.0",
        "huggingface_hub",
    )
    .run_function(download_model, secrets=[modal.Secret.from_name("huggingface-secret")])
    .add_local_file("modal_visual/patch_filter.py", "/root/patch_filter.py")
)


@app.cls(
    gpu="T4",
    image=image,
    timeout=300,
    scaledown_window=120,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
class ColPaliService:
    """ColPali visual embedding service running on GPU."""

    @modal.enter()
    def load_model(self) -> None:
        """Load model once when container starts (persists across invocations)."""
        import sys
        import time
        import torch
        from colpali_engine.models import ColQwen2, ColQwen2Processor

        start = time.monotonic()

        self.model = ColQwen2.from_pretrained(
            "vidore/colqwen2-v1.0",
            torch_dtype=torch.float16,
            device_map="auto",
        ).eval()
        self.processor = ColQwen2Processor.from_pretrained("vidore/colqwen2-v1.0")

        elapsed_ms = (time.monotonic() - start) * 1000
        print(f"colpali_model_loaded gpu={torch.cuda.get_device_name(0)} elapsed_ms={elapsed_ms:.0f}")

        # Make patch_filter importable
        sys.path.insert(0, "/root")

    @modal.method()
    def embed_pages(
        self,
        images_base64: list[str],
        top_k: int = 100,
        drop_percentile: float = 0.25,
    ) -> list[list[list[float]]]:
        """Embed page images and return filtered patches per page.

        Args:
            images_base64: List of base64-encoded PNG images (one per page).
            top_k: Max patches to keep per page after variance filtering.
            drop_percentile: Bottom fraction of patches to drop by variance.

        Returns:
            List of pages, each page is list of patch vectors (list[float] dim=128).
        """
        import base64
        import io
        import time

        import numpy as np
        import torch
        from PIL import Image
        from patch_filter import filter_patches

        if not images_base64:
            return []

        start = time.monotonic()

        # Decode images (skip invalid base64 gracefully)
        images = []
        for i, b64 in enumerate(images_base64):
            try:
                img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                max_dim = 4096
                if img.width > max_dim or img.height > max_dim:
                    img.thumbnail((max_dim, max_dim), Image.LANCZOS)
                    print(f"image_resized page_index={i} to={img.width}x{img.height}")
                images.append(img)
            except Exception as e:
                print(f"image_decode_failed page_index={i} error={e}")
                continue

        # Batch inference on GPU
        batch = self.processor.process_images(images).to(self.model.device)
        with torch.no_grad():
            embeddings = self.model(**batch)

        # Filter + convert per page
        result = []
        for emb in embeddings:
            page_np = emb.cpu().numpy().astype(np.float32)
            filtered, _ = filter_patches(page_np, top_k=top_k, drop_percentile=drop_percentile)
            result.append(filtered.tolist())

        # Free GPU memory to prevent fragmentation across batches
        del batch, embeddings
        torch.cuda.empty_cache()

        elapsed_ms = (time.monotonic() - start) * 1000
        total_patches = sum(len(page) for page in result)
        print(f"embed_pages_completed pages={len(images)} patches={total_patches} elapsed_ms={elapsed_ms:.0f}")

        return result

    @modal.method()
    def embed_query(self, query: str) -> list[list[float]]:
        """Embed a text query into token vectors on GPU.

        Args:
            query: Text query string.

        Returns:
            List of token vectors, each dim=128 (N_tokens x 128).
        """
        import time

        import numpy as np
        import torch

        start = time.monotonic()

        batch = self.processor.process_queries([query]).to(self.model.device)
        with torch.no_grad():
            embeddings = self.model(**batch)

        result = embeddings[0].cpu().numpy().astype(np.float32).tolist()

        del batch, embeddings
        torch.cuda.empty_cache()

        elapsed_ms = (time.monotonic() - start) * 1000
        print(f"embed_query_completed tokens={len(result)} elapsed_ms={elapsed_ms:.0f}")

        return result


@app.function(image=modal.Image.debian_slim())
def health() -> str:
    """Health check function."""
    return "ok"


@app.local_entrypoint()
def main() -> None:
    """Test entrypoint: encode a dummy image."""
    import base64
    import io
    from PIL import Image

    # Create a simple test image
    img = Image.new("RGB", (224, 224), color="red")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    service = ColPaliService()
    result = service.embed_pages.remote([b64])
    print(f"Pages: {len(result)} pages, {len(result[0])} patches per page, dim={len(result[0][0])}")

    # Test query embedding
    query_result = service.embed_query.remote("financial data analysis")
    print(f"Query: {len(query_result)} tokens, dim={len(query_result[0])}")
