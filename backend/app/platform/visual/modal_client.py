"""Modal serverless GPU client for ColPali visual embedding (pages + queries).

All visual embedding runs on Modal T4 GPU. No Railway visual-service needed.
The Modal SDK is imported lazily — only on first call. This avoids import
overhead and allows the backend to run without Modal installed in development.
"""

import asyncio
import logging
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Lazy import — set by _get_modal_cls()
modal: Any = None


class VisualServiceError(Exception):
    """Raised when a visual service API call fails."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        self.status_code = status_code
        super().__init__(message)


class ModalVisualClient:
    """Modal serverless GPU client for ColPali page + query embedding.

    Replaces the Railway visual-service HTTP microservice entirely.
    All embedding runs on Modal T4 GPU via the deployed `leepi-visual` app.

    Args:
        app_name: Modal app name (e.g., "leepi-visual").
        function_name: Modal class name (e.g., "ColPaliService").
        timeout: Timeout in seconds for Modal calls.
    """

    def __init__(
        self,
        app_name: str,
        function_name: str,
        timeout: int = 120,
    ):
        self._app_name = app_name
        self._function_name = function_name
        self._timeout = timeout
        self._modal_cls: Optional[Any] = None

    def _get_modal_cls(self) -> Any:
        """Lazy-load the Modal class reference.

        Returns:
            Modal class instance from Cls.from_name().

        Raises:
            VisualServiceError: If Modal SDK import or lookup fails.
        """
        if self._modal_cls is None:
            try:
                global modal
                import modal as _modal

                modal = _modal
                cls_ref = modal.Cls.from_name(self._app_name, self._function_name)
                self._modal_cls = cls_ref()
            except ImportError as e:
                raise VisualServiceError(f"Modal SDK not installed: {e}") from e
            except Exception as e:
                raise VisualServiceError(f"Modal lookup failed: {e}") from e
        return self._modal_cls

    async def embed_pages(
        self,
        pages: list[dict[str, Any]],
        document_id: str = "",
        org_id: str = "",
    ) -> dict[str, Any]:
        """Embed page images via Modal GPU.

        Args:
            pages: List of {page_number, image_base64} dicts.
            document_id: Document identifier (for logging).
            org_id: Organization identifier (for logging).

        Returns:
            Dict: {patches: [{page_number, patch_index, vector}], processing_time_ms: int}

        Raises:
            VisualServiceError: On timeout, connection error, or Modal failure.
        """
        if not pages:
            return {"patches": [], "processing_time_ms": 0}

        images_b64 = [p["image_base64"] for p in pages]
        start = time.monotonic()

        try:
            cls_instance = self._get_modal_cls()
            raw: list[list[list[float]]] = await asyncio.wait_for(
                cls_instance.embed_pages.remote.aio(images_b64),
                timeout=self._timeout,
            )

            elapsed_ms = int((time.monotonic() - start) * 1000)

            # Convert Modal response to standard format
            patches: list[dict[str, Any]] = []
            for page_idx, page_vectors in enumerate(raw):
                for patch_idx, vector in enumerate(page_vectors):
                    patches.append({
                        "page_number": pages[page_idx]["page_number"],
                        "patch_index": patch_idx,
                        "vector": vector,
                    })

            logger.info(
                f"modal_embed_pages_succeeded doc_id={document_id} pages={len(pages)} "
                f"patches={len(patches)} elapsed_ms={elapsed_ms}"
            )
            return {"patches": patches, "processing_time_ms": elapsed_ms}

        except VisualServiceError:
            raise
        except (asyncio.TimeoutError, ConnectionError, OSError, RuntimeError) as e:
            elapsed_ms = int((time.monotonic() - start) * 1000)
            raise VisualServiceError(
                f"Modal embed_pages failed: {type(e).__name__}: {str(e)[:200]}",
            ) from e

    async def embed_query(self, query: str) -> dict[str, Any]:
        """Embed a text query via Modal GPU.

        Args:
            query: Text query string.

        Returns:
            Dict: {vectors: list[list[float]], processing_time_ms: int}

        Raises:
            VisualServiceError: On timeout, connection error, or Modal failure.
        """
        start = time.monotonic()

        try:
            cls_instance = self._get_modal_cls()
            raw: list[list[float]] = await asyncio.wait_for(
                cls_instance.embed_query.remote.aio(query),
                timeout=self._timeout,
            )

            elapsed_ms = int((time.monotonic() - start) * 1000)

            logger.info(
                f"modal_embed_query_succeeded tokens={len(raw)} elapsed_ms={elapsed_ms}"
            )
            return {"vectors": raw, "processing_time_ms": elapsed_ms}

        except VisualServiceError:
            raise
        except (asyncio.TimeoutError, ConnectionError, OSError, RuntimeError) as e:
            elapsed_ms = int((time.monotonic() - start) * 1000)
            raise VisualServiceError(
                f"Modal embed_query timeout: {type(e).__name__}: {str(e)[:200]}",
            ) from e

    async def health(self) -> dict[str, Any]:
        """Check if Modal app is reachable.

        Returns:
            Dict: {status: "ok"}
        """
        return {"status": "ok"}
