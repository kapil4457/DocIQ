"""End-to-end document ingestion orchestration for DocuSama."""

from __future__ import annotations

import json
import logging
import os
import socket
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from document_service.chunking.structural import StructuralChunker
from document_service.chunking.tabular import TabularChunker
from document_service.embeddings.embedding_manager import EmbeddingManager
from document_service.intelligence.canonical.document import CanonicalDocument
from document_service.intelligence.canonical.elements import CanonicalElement, ElementType
from document_service.intelligence.canonical.page import CanonicalPage
from document_service.intelligence.classification.page_classifier import (
    PageClassifier,
    DocumentClassification,
)
from document_service.intelligence.extraction.docling_parser import DoclingParser
from document_service.intelligence.extraction.image_processor import ImageProcessor, ImageProcessingResult
from document_service.intelligence.routing.extraction_router import ExtractionRoutingResult
from document_service.intelligence.profiling.document_profiler import DocumentProfiler
from document_service.intelligence.profiling.pdf_profiler import PDFProfiler
from document_service.intelligence.routing.extraction_router import ExtractionRouter
from document_service.preprocessing.normalizer import TextNormalizer
from document_service.preprocessing.pii_detector import PIIDetector
from document_service.preprocessing.quality_checker import (
    ExtractionQualityChecker,
    QualityIssue,
)
from document_service.preprocessing.secrets_scanner import SecretsScanner
from document_service.ingestion.state_manager import IngestionJob, IngestionStateManager
from document_service.vector_store.repository import VectorRepository

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class IngestionResult:
    document_id: str
    version_id: str | None
    source_name: str
    artifact_directory: str
    canonical_document: CanonicalDocument
    document_profile: dict[str, Any]
    pdf_profile: dict[str, Any] | None
    classification: dict[str, Any]
    routing: dict[str, Any]
    quality_report: dict[str, Any]
    pii_report: dict[str, Any]
    secrets_report: dict[str, Any]
    chunks_created: int
    chunks_indexed: int
    extraction_metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "version_id": self.version_id,
            "source_name": self.source_name,
            "artifact_directory": self.artifact_directory,
            "document_profile": self.document_profile,
            "pdf_profile": self.pdf_profile,
            "classification": self.classification,
            "routing": self.routing,
            "quality_report": self.quality_report,
            "pii_report": self.pii_report,
            "secrets_report": self.secrets_report,
            "chunks_created": self.chunks_created,
            "chunks_indexed": self.chunks_indexed,
            "warnings": self.warnings,
        }


class IngestionPipeline:
    """Run extraction → profiling → routing → canonicalization → indexing."""

    def __init__(
        self,
        *,
        parser: DoclingParser | None = None,
        image_processor: ImageProcessor | None = None,
        document_profiler: DocumentProfiler | None = None,
        pdf_profiler: PDFProfiler | None = None,
        classifier: PageClassifier | None = None,
        router: ExtractionRouter | None = None,
        normalizer: TextNormalizer | None = None,
        quality_checker: ExtractionQualityChecker | None = None,
        pii_detector: PIIDetector | None = None,
        secrets_scanner: SecretsScanner | None = None,
        structural_chunker: StructuralChunker | None = None,
        tabular_chunker: TabularChunker | None = None,
        embedding_manager: EmbeddingManager | None = None,
        vector_repository: VectorRepository | None = None,
        state_manager: IngestionStateManager | None = None,
        artifact_root: Path | str | None = None,
    ) -> None:
        self.parser = parser or DoclingParser()
        self.image_processor = image_processor or ImageProcessor()
        self.document_profiler = document_profiler or DocumentProfiler()
        self.pdf_profiler = pdf_profiler or PDFProfiler()
        self.classifier = classifier or PageClassifier()
        self.router = router or ExtractionRouter()
        self.normalizer = normalizer or TextNormalizer()
        self.quality_checker = quality_checker or ExtractionQualityChecker()
        self.pii_detector = pii_detector or PIIDetector()
        self.secrets_scanner = secrets_scanner or SecretsScanner()
        # Single traversal: the structural chunker owns table chunking inline
        # (delegating to the tabular chunker) so chunk order == reading order.
        # min_chunk_chars is passed down so a short lead-in paragraph directly
        # before a table merges into the table chunk instead of being emitted
        # (and then dropped) as an ultra-short standalone chunk.
        from document_service.config import get_settings
        self.structural_chunker = structural_chunker or StructuralChunker(
            tabular_chunker=tabular_chunker,
            min_chunk_chars=max(0, int(get_settings().min_chunk_chars)),
        )
        self.tabular_chunker = self.structural_chunker.tabular
        self.embedding_manager = embedding_manager
        self.vector_repository = vector_repository
        self.state_manager = state_manager or IngestionStateManager()
        self.artifact_root = Path(
            artifact_root or os.getenv(
                "DOCUSAMA_DERIVED_ROOT",
                str(Path(__file__).resolve().parents[1] / "derived"),
            )
        )

        if (self.embedding_manager is None) != (self.vector_repository is None):
            raise ValueError(
                "Provide both embedding_manager and vector_repository, or neither."
            )
        # Per-document usage tracking (set around router.route in process_file)
        self._usage_delta: dict[str, int] = {}
        self._document_vision_calls: list = []

    def process_file(
        self,
        source_path: Path | str,
        *,
        document_id: str | uuid.UUID,
        version_id: str | uuid.UUID | None = None,
        organization_id: str | uuid.UUID | None = None,
        workspace_id: str | uuid.UUID | None = None,
        display_name: str | None = None,
    ) -> IngestionResult:
        """Process one security-approved local file."""
        path = Path(source_path)
        version_text = str(version_id) if version_id else None
        document_text = str(document_id)
        artifact_dir = self.artifact_root / (version_text or uuid.uuid4().hex)
        artifact_dir.mkdir(parents=True, exist_ok=True)

        if path.suffix.lower() == ".txt":
            # Standalone TXT is not listed as a native Docling input format;
            # use the simple reader and map its blocks directly to canonical elements.
            text_result = self.router.text_parser.parse(path)
            canonical = self._canonical_from_text(
                text_result, path, document_text, version_text, display_name
            )
            profile = {
                "file_name": display_name or path.name,
                "file_extension": ".txt",
                "parser_name": "text_parser",
                "encoding": text_result.encoding,
                "total_elements": len(text_result.blocks),
                "total_text_chars": len(text_result.full_text),
                "total_words": len(text_result.full_text.split()),
                "total_tables": 0,
                "total_pictures": 0,
                "locations": [],
            }
            pdf_profile = None
            classification = DocumentClassification(
                file_name=display_name or path.name,
                media_type="text/plain",
                total_pages=0,
                classifications=[],
                requires_fallback=False,
                page_level_classification_available=False,
                notes=["Plain text was parsed directly; no page-level visual classification is required."],
            )
            images = ImageProcessingResult(output_directory=str((artifact_dir / "images").resolve()))
            routing = ExtractionRoutingResult(
                file_extension=".txt",
                warnings=[],
            )
            parser_name = "text_parser"
        else:
            extraction = self.parser.parse(path)
            profile = self.document_profiler.profile(
                extraction.document,
                source_path=path,
                parser_name=extraction.parser_name,
            )
            if display_name:
                profile.file_name = display_name
            pdf_profile = self.pdf_profiler.profile(extraction.document) if path.suffix.lower() == ".pdf" else None
            images = self.image_processor.process(
                extraction.document,
                artifact_dir / "images",
                source_path=path,
            )
            classification = self.classifier.classify(
                profile,
                pdf_profile,
                image_result=images,
            )
            # Snapshot provider state before routing: only needed to attribute
            # THIS document's vision calls (drained below). Embedding usage is
            # measured separately, immediately around embed_chunks — the
            # routing-time snapshot would not include the embedding calls,
            # which happen later in indexing.
            usage_before = self._provider_usage_snapshot()
            routing = self.router.route(
                source_path=path,
                classification=classification,
                image_result=images,
                docling_document=extraction.document,
            )
            # Keep only THIS document's vision calls for attribution.
            self._document_vision_calls = self._drain_vision_calls(usage_before)
            canonical = CanonicalDocument.from_docling(
                extraction.document,
                source_path=path,
                parser_name=extraction.parser_name,
                version_id=version_text,
                image_result=images,
            )
            parser_name = extraction.parser_name
            canonical.warnings.extend(extraction.warnings)

        canonical.document_id = document_text
        canonical.version_id = version_text
        canonical.file_name = display_name or path.name
        self._merge_fallback_content(canonical, routing)
        profile_data = profile.to_dict() if hasattr(profile, "to_dict") else profile
        extraction_metrics = self._build_extraction_metrics(routing, parser_name)
        canonical.metadata.update({
            "document_profile": profile_data,
            "classification": classification.to_dict(),
            "routing": routing.to_dict(),
            "extraction_metrics": extraction_metrics,
            "source_document_id": document_text,
            "source_version_id": version_text,
            "parser_name": parser_name,
            "organization_id": str(organization_id) if organization_id else None,
            "workspace_id": str(workspace_id) if workspace_id else None,
        })
        canonical.warnings.extend(images.warnings)
        canonical.warnings.extend(routing.warnings)

        self.normalizer.normalize_document(canonical)
        pii_report = self.pii_detector.scan_document(canonical, redact=True)
        secrets_report = self.secrets_scanner.scan_document(canonical, redact=True)
        quality_report = self.quality_checker.check(canonical)

        # Single traversal: tables are chunked inline at their document
        # position by the structural chunker (delegating to the tabular
        # chunker), so chunk order == reading order.
        chunks = self.structural_chunker.chunk_document(canonical)
        # Noise floor: never embed or index ultra-short chunks. Chunks that
        # short cannot carry an answer, and near-identical short fragments
        # (figure placeholder captions, header rows) embed almost identically
        # to each other, so they rank above real content for every query.
        from document_service.config import get_settings
        min_chunk_chars = max(0, int(get_settings().min_chunk_chars))
        dropped_short = 0
        if min_chunk_chars > 0:
            kept = [c for c in chunks if len(c.text) >= min_chunk_chars]
            dropped_short = len(chunks) - len(kept)
            if dropped_short:
                logger.info(
                    "Dropped %d chunk(s) shorter than %d chars for %s",
                    dropped_short, min_chunk_chars, canonical.file_name,
                )
            chunks = kept
            extraction_metrics["chunks_dropped_below_min_chars"] = dropped_short
        # Per-chunk provenance: which engine produced each chunk's text.
        # Fallback chunks carry their engine in metadata (set by
        # _merge_fallback_content); everything else came from the primary parser.
        source_engines: list[str] = []
        for chunk in chunks:
            chunk.metadata.update({
                "document_id": document_text,
                "version_id": version_text,
                "organization_id": str(organization_id) if organization_id else None,
                "workspace_id": str(workspace_id) if workspace_id else None,
                "source_file": canonical.file_name,
            })
            extraction_meta = chunk.metadata.get("extraction")
            if extraction_meta is None:
                extraction_meta = {"engine": parser_name}
                chunk.metadata["extraction"] = extraction_meta
            source_engines.append(str(extraction_meta.get("engine", parser_name)))

        indexed_count = 0
        if self.embedding_manager and self.vector_repository:
            if organization_id is None:
                raise ValueError("organization_id is required for tenant-safe vector indexing")
            # Embedding usage: snapshot immediately around embed_chunks so the
            # delta reflects exactly THIS document's embedding calls.
            embed_before = self._provider_usage_snapshot()
            embeddings = self.embedding_manager.embed_chunks(chunks)
            embed_after = self._provider_usage_snapshot()
            self._usage_delta = {
                key: embed_after.get(key, 0) - embed_before.get(key, 0)
                for key in embed_after
            }
            indexed_count = self.vector_repository.upsert_chunks(
                document_id=uuid.UUID(document_text),
                version_id=uuid.UUID(version_text) if version_text else self._missing_version_id(),
                organization_id=uuid.UUID(str(organization_id)),
                workspace_id=uuid.UUID(str(workspace_id)) if workspace_id else None,
                chunks=chunks,
                embeddings=embeddings,
                source_engines=source_engines,
            )

        # Embedding usage metrics — PER-DOCUMENT DELTA (review finding #7):
        # the provider is long-lived across batch jobs, so read the before/after
        # snapshot taken around this document, not cumulative counters.
        provider = getattr(self.embedding_manager, "provider", None)
        if provider is not None and hasattr(provider, "total_prompt_tokens"):
            delta = getattr(self, "_usage_delta", {}) or {}
            embedding_metrics = {
                "provider": type(provider).__name__,
                "model": getattr(provider, "model", None),
                "requests": delta.get("embedding_requests", 0),
                "prompt_tokens": delta.get("embedding_prompt_tokens", 0),
                "chunks_embedded": len(chunks),
            }
            extraction_metrics["engines"].append({
                "engine": "remote_embeddings",
                **embedding_metrics,
            })
            extraction_metrics["totals"].setdefault("embedding_prompt_tokens", 0)
            # AI credits: this document's embedding spend belongs to the
            # uploader's balance — ledgered here so org billing sees ingestion
            # cost alongside response-generation cost (see document_service/
            # credits.py; raw SQL, the shared schema is the contract).
            from document_service.credits import record_ingestion_usage
            record_ingestion_usage(
                organization_id=uuid.UUID(str(organization_id)),
                workspace_id=uuid.UUID(str(workspace_id)) if workspace_id else None,
                version_id=uuid.UUID(version_text) if version_text else uuid.UUID(document_text),
                provider=getattr(provider, "provider_name", None) or "unknown",
                model=getattr(provider, "model", None) or "unknown",
                prompt_tokens=delta.get("embedding_prompt_tokens", 0),
            )

        # Zero-chunk guard: an image-only document with no VLM fallback
        # configured produces no searchable content at all. Do not fail the
        # version (the file is still stored), but record the error loudly in
        # both the quality report and the summary so the operator can
        # re-ingest after configuring fallbacks.
        if not chunks:
            quality_report.issues.append(QualityIssue(
                "no_chunks_indexed", "error",
                "No chunks were produced; document is not searchable. "
                "Check extraction metrics and fallback provider configuration.",
            ))
        extraction_metrics.setdefault("totals", {})
        extraction_metrics["totals"]["chunks_created"] = len(chunks)
        extraction_metrics["totals"]["chunks_indexed"] = indexed_count
        extraction_metrics["totals"]["pending_actions"] = len(routing.pending_actions)

        # Persist canonical output and processing reports as a local derived artifact.
        canonical_doc = canonical.to_dict()
        ingestion_summary = {
            "document_profile": profile_data,
            "pdf_profile": pdf_profile.to_dict() if pdf_profile else None,
            "classification": classification.to_dict(),
            "routing": routing.to_dict(),
            "extraction_metrics": extraction_metrics,
            "quality_report": quality_report.to_dict(),
            "pii_report": pii_report.to_dict(),
            "secrets_report": secrets_report.to_dict(),
            "chunks_created": len(chunks),
            "chunks_indexed": indexed_count,
            "warnings": canonical.warnings,
        }
        self._write_json(artifact_dir / "canonical_document.json", canonical_doc)
        self._write_json(artifact_dir / "ingestion_summary.json", ingestion_summary)

        # Mirror derived artifacts into R2 under version-specific keys so
        # ephemeral/multi-container workers don't strand reports on one
        # machine. Best-effort: local copies remain the fallback.
        self._upload_derived_artifacts(
            version_text or (document_text or ""),
            {
                "canonical_document.json": (json.dumps(canonical_doc, ensure_ascii=False, default=str)).encode("utf-8"),
                "ingestion_summary.json": (json.dumps(ingestion_summary, ensure_ascii=False, default=str)).encode("utf-8"),
            },
        )

        # Persist the router's pending_actions into the shared review queue
        # so operators can actually resolve them (best-effort).
        from document_service.models.review import persist_pending_actions
        persist_pending_actions(
            organization_id=organization_id,
            document_id=document_text,
            version_id=version_text or document_text,
            pending_actions=routing.pending_actions,
        )

        return IngestionResult(
            document_id=document_text,
            version_id=version_text,
            source_name=canonical.file_name,
            artifact_directory=str(artifact_dir.resolve()),
            canonical_document=canonical,
            document_profile=profile_data,
            pdf_profile=pdf_profile.to_dict() if pdf_profile else None,
            classification=classification.to_dict(),
            routing=routing.to_dict(),
            quality_report=quality_report.to_dict(),
            pii_report=pii_report.to_dict(),
            secrets_report=secrets_report.to_dict(),
            chunks_created=len(chunks),
            chunks_indexed=indexed_count,
            extraction_metrics=extraction_metrics,
            warnings=canonical.warnings.copy(),
        )

    def run_worker_once(self, worker_id: str, batch_size: int = 3) -> int:
        """Claim and process one batch of security-approved versions from R2."""
        from document_service.utils.object_storage import get_object

        if self.embedding_manager is None or self.vector_repository is None:
            raise RuntimeError(
                "Background ingestion requires both an embedding_manager and vector_repository; "
                "refusing to mark extracted-but-unindexed documents as completed."
            )

        jobs = self.state_manager.claim_batch(worker_id, batch_size)
        completed = 0
        for job in jobs:
            try:
                with tempfile.TemporaryDirectory(prefix="docusama-ingest-") as temp_dir:
                    suffix = f".{job.media_type.lower().lstrip('.')}"
                    local_path = Path(temp_dir) / f"source{suffix}"
                    if not get_object(job.storage_path, str(local_path)):
                        raise RuntimeError(f"Could not download object {job.storage_path}")

                    with self._lease_heartbeat(job, worker_id):
                        result = self.process_file(
                            local_path,
                            document_id=job.document_id,
                            version_id=job.version_id,
                            organization_id=job.organization_id,
                            workspace_id=job.workspace_id,
                            display_name=getattr(job, "document_name", None),
                        )

                # Completion policy: a version may only become AVAILABLE when
                # the extraction produced searchable chunks. Zero chunks is an
                # ingestion FAILURE (retryable — a fallback config fix makes
                # the same file succeed): marking it completed would publish
                # an unsearchable version, and re-ingesting it would destroy
                # the previous vectors (upsert_chunks deletes before insert).
                if getattr(result, "chunks_indexed", 0) <= 0:
                    logger.error(
                        "Ingestion produced no searchable chunks for version %s; "
                        "marking failed (retryable)", job.version_id,
                    )
                    self.state_manager.mark_failed(
                        job.version_id,
                        worker_id,
                        "Ingestion produced no searchable chunks — check "
                        "extraction metrics and fallback (OCR/VLM) provider "
                        "configuration.",
                        retryable=True,
                    )
                    continue

                if self.state_manager.mark_completed(
                    job.version_id, worker_id,
                    extraction_metrics=result.extraction_metrics,
                ):
                    self._move_to_safe(job)
                    completed += 1
                else:
                    logger.error("Lost ingestion claim before completing version %s", job.version_id)
            except Exception as exc:
                logger.exception("Ingestion failed for version %s", job.version_id)
                self.state_manager.mark_failed(
                    job.version_id,
                    worker_id,
                    str(exc),
                    retryable=True,
                )
        return completed

    def run_worker_loop(
        self,
        worker_id: str | None = None,
        batch_size: int = 3,
        poll_interval_seconds: int = 10,
    ) -> None:
        worker_id = worker_id or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
        logger.info("Starting DocuSama ingestion worker %s", worker_id)
        while True:
            try:
                processed = self.run_worker_once(worker_id, batch_size)
                if processed == 0:
                    time.sleep(poll_interval_seconds)
            except KeyboardInterrupt:
                logger.info("Ingestion worker %s shutting down", worker_id)
                break
            except Exception:
                logger.exception("Ingestion worker loop failed")
                time.sleep(poll_interval_seconds)

    @staticmethod
    def _canonical_from_text(text_result, path: Path, document_id: str, version_id: str | None, display_name: str | None) -> CanonicalDocument:
        elements = []
        for index, block in enumerate(text_result.blocks):
            element_type = (
                ElementType.HEADING if block.block_type == "heading"
                else ElementType.LIST_ITEM if block.block_type == "list_item"
                else ElementType.TEXT
            )
            elements.append(CanonicalElement(
                element_id=f"txt-{index:08d}",
                element_type=element_type,
                text=block.text,
                order=index,
                label=block.block_type,
                metadata={
                    "line_start": block.line_start,
                    "line_end": block.line_end,
                    "heading_level": block.heading_level,
                    "encoding": text_result.encoding,
                    "source": "text_parser",
                },
            ))
        return CanonicalDocument(
            document_id=document_id,
            version_id=version_id,
            file_name=display_name or path.name,
            media_type="txt",
            parser_name="text_parser",
            pages=[],
            elements=elements,
            metadata={"encoding": text_result.encoding},
        )

    @staticmethod
    def _fallback_insert_order(canonical: CanonicalDocument, page_no: int | None) -> int:
        """Order value that places the fallback at the end of its page.

        Returns an order value just before the first element of any LATER
        page (or the document max + margin when the page is the last one).
        Pageless fallbacks (text_parser outputs) go to the very end.
        """
        if page_no is None:
            return max((e.order for e in canonical.elements), default=0) + 1
        later_orders = [
            e.order for e in canonical.elements
            if e.page_numbers and min(e.page_numbers) > page_no and e.order > 0
        ]
        if later_orders:
            return min(later_orders) - 0.5  # fractional: before later pages
        # No later page content: after everything currently on/before this page
        same_or_earlier = [
            e.order for e in canonical.elements
            if not e.page_numbers or min(e.page_numbers) <= page_no
        ]
        return (max(same_or_earlier, default=-1) + 0.5) if same_or_earlier else 0

    @staticmethod
    def _renumber_by_page_order(canonical: CanonicalDocument) -> None:
        """Sort elements into page-aware reading order and re-number `order`.

        Stable sort by (first page number, original order). Fractions from
        _fallback_insert_order resolve through the renumbering. Elements with
        no page (pageless fallbacks) sort last within their group.
        """
        def sort_key(e: CanonicalElement) -> tuple:
            return (min(e.page_numbers) if e.page_numbers else 10**9, e.order)

        canonical.elements.sort(key=sort_key)
        for position, element in enumerate(canonical.elements):
            element.order = position

    def _provider_usage_snapshot(self) -> dict[str, int]:
        """Snapshot cumulative provider counters (vision calls + embedding tokens).

        Called before and after routing so per-document metrics use deltas
        instead of cumulative totals (batch workers would otherwise attribute
        earlier documents' usage to the current one).
        """
        snapshot: dict[str, int] = {}
        provider = getattr(self.router, "ocr_processor", None)
        vision_provider = getattr(provider, "__self__", None)
        if vision_provider is not None:
            snapshot["vision_calls"] = len(getattr(vision_provider, "calls", []) or [])
            for record in getattr(vision_provider, "calls", []) or []:
                if record.status == "ok":
                    snapshot["vision_prompt_tokens"] = (
                        snapshot.get("vision_prompt_tokens", 0) + (record.prompt_tokens or 0)
                    )
                    snapshot["vision_completion_tokens"] = (
                        snapshot.get("vision_completion_tokens", 0) + (record.completion_tokens or 0)
                    )
        emb = getattr(self.embedding_manager, "provider", None)
        if emb is not None and hasattr(emb, "total_prompt_tokens"):
            snapshot["embedding_prompt_tokens"] = emb.total_prompt_tokens
            snapshot["embedding_requests"] = emb.total_requests
        return snapshot

    def _drain_vision_calls(self, usage_before: dict[str, int]) -> list:
        """Pop and return only the vision calls made since the snapshot.

        Draining keeps the provider's calls list bounded in long-running
        batch workers and makes per-document attribution exact.
        """
        provider = getattr(self.router, "ocr_processor", None)
        vision_provider = getattr(provider, "__self__", None)
        if vision_provider is None:
            return []
        calls = getattr(vision_provider, "calls", None)
        if calls is None:
            return []
        start = usage_before.get("vision_calls", 0)
        drained = calls[start:]
        del calls[start:]
        return drained

    def _fallback_provenance(self) -> dict[str, Any]:
        """Provenance for fallback outputs: engine + the VLM model.

        Currently uniform across all fallback kinds (same VLM provider). When
        per-kind fallback providers land, parameterize this by output kind.
        """
        provenance: dict[str, Any] = {"engine": "nebius_vlm"}
        provider = getattr(self.router, "ocr_processor", None)
        vision_provider = getattr(provider, "__self__", None)
        if vision_provider is not None:
            provenance["model"] = getattr(vision_provider, "model", None)
        return provenance

    def _build_extraction_metrics(self, routing: Any, parser_name: str) -> dict[str, Any]:
        """Assemble per-document extraction provenance + usage metrics.

        Vision call records come from the provider instance (if wired); page_no
        and asset_id are joined back by image path against routing outputs.
        Vectors/tokens only - no USD math (rates change; tokens don't).

        The provider instance is long-lived across batch jobs, so the CALLER
        must snapshot usage before/after each document (see _provider_usage_
        snapshot) and pass the deltas via ``usage_delta``. Only calls recorded
        during THIS document are attributable; the provider's calls list is
        drained by the caller to keep it from growing unboundedly.
        """
        metrics: dict[str, Any] = {
            "engines": [],
            "totals": {
                "vision_calls": 0,
                "vision_prompt_tokens": 0,
                "vision_completion_tokens": 0,
            },
        }
        metrics["engines"].append({"engine": "primary_parser", "name": parser_name})

        provider = getattr(self.router, "ocr_processor", None)
        vision_provider = getattr(provider, "__self__", None)
        # Per-document calls were drained right after routing; embedding deltas
        # were captured in _usage_delta. Never read cumulative provider state here.
        records: list[Any] = getattr(self, "_document_vision_calls", []) or []
        if vision_provider is not None:
            vision_records = [record.to_dict() for record in records]
            metrics["engines"].append({
                "engine": "vision_fallback",
                "provider": type(vision_provider).__name__,
                "model": vision_provider.model,
                "calls": vision_records,
            })
        for record in records:
            if record.status == "ok":
                metrics["totals"]["vision_calls"] += 1
                metrics["totals"]["vision_prompt_tokens"] += record.prompt_tokens or 0
                metrics["totals"]["vision_completion_tokens"] += record.completion_tokens or 0

        # Join call records to pages/assets by image path (mutates entries).
        path_to_page: dict[str, tuple[int | None, str | None]] = {}
        for output in routing.fallback_outputs:
            if output.source_asset:
                path_to_page[output.source_asset] = (output.page_no, output.metadata.get("asset_id"))
        for entry in metrics["engines"][-1]["calls"] if vision_provider else []:
            page_no, asset_id = path_to_page.get(entry["image_path"], (None, None))
            entry["page_no"] = page_no
            entry["asset_id"] = asset_id

        delta = getattr(self, "_usage_delta", None) or {}
        if delta:
            metrics["totals"]["embedding_prompt_tokens"] = delta.get("embedding_prompt_tokens", 0)
            metrics["totals"]["embedding_requests"] = delta.get("embedding_requests", 0)
        return metrics

    def _merge_fallback_content(self, canonical: CanonicalDocument, routing: Any) -> None:
        """Merge OCR/VLM or plain-text fallback outputs without replacing Docling items.

        Fallback elements are INSERTED at their page position (not appended):
        the chunker processes elements by ``order``, so an OCR transcription
        appended at the end would read as the last section of the document
        instead of sitting where it belongs (e.g. between the paragraphs of
        page 3 it was transcribed from). Position heuristic: before the first
        element that belongs to a LATER page — i.e. the fallback lands at the
        end of its own page's content, preserving reading order.
        """
        for index, output in enumerate(routing.fallback_outputs):
            kind = output.kind
            element_type = (
                ElementType.HEADING if kind == "heading"
                else ElementType.LIST_ITEM if kind == "list_item"
                else ElementType.PICTURE if kind == "vision_description"
                else ElementType.TEXT
            )
            element_id = f"fallback-{index:08d}"
            insert_order = self._fallback_insert_order(canonical, output.page_no)
            canonical.elements.append(CanonicalElement(
                element_id=element_id,
                element_type=element_type,
                text=output.text,
                order=insert_order,
                page_numbers=[output.page_no] if output.page_no is not None else [],
                label=kind,
                metadata={
                    **output.metadata,
                    "source_asset": output.source_asset,
                    "fallback_generated": True,
                    "extraction": self._fallback_provenance(),
                },
            ))
            # Re-number every element by page-aware reading order so the
            # chunker (which sorts by `order`) sees a consistent sequence:
            # fallback elements sort before the first element of any LATER
            # page, and ties preserve original relative order.
            self._renumber_by_page_order(canonical)
            if output.page_no is not None:
                page = next((p for p in canonical.pages if p.page_no == output.page_no), None)
                if page is None:
                    page = CanonicalPage(page_no=output.page_no)
                    canonical.pages.append(page)
                    canonical.pages.sort(key=lambda p: p.page_no)
                page.element_ids.append(element_id)

        # Preserve exact CSV rows if Docling did not identify a table.
        if routing.csv_data and not any(e.element_type == ElementType.TABLE for e in canonical.elements):
            headers = routing.csv_data.headers
            rows = [headers] + routing.csv_data.rows
            cells = []
            for row_index, row in enumerate(rows):
                for column_index, value in enumerate(row):
                    cells.append({
                        "text": value,
                        "row": row_index,
                        "column": column_index,
                        "row_span": 1,
                        "col_span": 1,
                        "column_header": row_index == 0,
                        "row_header": False,
                    })
            canonical.elements.append(CanonicalElement(
                element_id="csv-fallback-table",
                element_type=ElementType.TABLE,
                order=len(canonical.elements),
                label="csv_table",
                table_data={"num_rows": len(rows), "num_cols": len(headers), "cells": cells},
                metadata={"source": "csv_parser_fallback", "delimiter": routing.csv_data.delimiter},
            ))

    @staticmethod
    def _write_json(path: Path, value: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + ".tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, default=str)
        os.replace(temp_path, path)

    @staticmethod
    def _upload_derived_artifacts(version_id: str, artifacts: dict[str, bytes]) -> None:
        """Mirror derived artifacts to R2 (best-effort): derived/<version_id>/<file>.
        Local copies under the artifact root remain the fallback when R2 is
        unreachable, so a failed upload never fails the ingestion job."""
        if not version_id:
            return
        from document_service.utils.object_storage import upload_object
        for name, body in artifacts.items():
            key = f"derived/{version_id}/{name}"
            if not upload_object(key, body):
                logger.warning("Derived artifact upload skipped: %s", key)

    @staticmethod
    def _missing_version_id():
        raise ValueError("version_id is required when indexing chunks")

    @staticmethod
    def _move_to_safe(job: IngestionJob) -> None:
        """Shift the R2 object to the safe/ folder once ingestion completes
        and sync objectKey/storage_path to the new location.

        Best-effort: the DB already says available, so a failed move is logged
        loudly and left for manual reconciliation rather than failing the job
        (keys keep pointing at the old location, where the file still is).
        """
        from datetime import datetime, timezone

        from sqlalchemy import text as sql_text

        from document_service.database import engine
        from document_service.utils.object_storage import build_object_key, move_object

        if not job.object_key:
            return
        try:
            target = build_object_key(
                str(job.organization_id),
                str(job.document_id),
                str(job.version_id),
                "available",
            )
            if target == job.object_key:
                return
            move_object(job.object_key, target)
            with engine.begin() as connection:
                connection.execute(sql_text("""
                    UPDATE document_versions
                    SET "objectKey" = :target,
                        storage_path = :target,
                        "modifiedAt" = :now
                    WHERE "versionId" = :version_id
                """), {
                    "target": target,
                    "now": datetime.now(timezone.utc),
                    "version_id": job.version_id,
                })
            logger.info("Moved version %s to safe storage: %s", job.version_id, target)
        except Exception:
            logger.exception(
                "R2 folder shift FAILED after ingestion for version %s: %s. "
                "Object left at its previous location.",
                job.version_id, job.object_key,
            )

    @contextmanager
    def _lease_heartbeat(self, job: IngestionJob, worker_id: str):
        stop = threading.Event()
        interval = max(5, self.state_manager.lease_seconds // 3)

        def renew() -> None:
            while not stop.wait(interval):
                if not self.state_manager.renew_lease(job.version_id, worker_id):
                    logger.error("Ingestion lease lost for version %s", job.version_id)
                    return

        thread = threading.Thread(target=renew, name="docusama-lease-heartbeat", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=2)


if __name__ == "__main__":
    from document_service.embeddings.embedding_manager import EmbeddingManager
    from document_service.embeddings.base import SentenceTransformerProvider
    from document_service.embeddings.remote_providers import build_remote_embedding_provider
    from document_service.intelligence.routing.extraction_router import ExtractionRouter
    from document_service.intelligence.routing.vision_providers import build_vision_provider
    from document_service.vector_store.repository import VectorRepository

    remote = build_remote_embedding_provider()
    if remote is not None:
        embedding_provider, embedding_label = remote, type(remote).__name__
    else:
        model_name = os.getenv(
            "INGESTION_EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
        embedding_provider = SentenceTransformerProvider(
            model_name=model_name,
            device=os.getenv("INGESTION_EMBEDDING_DEVICE") or None,
        )
        embedding_label = model_name
    manager = EmbeddingManager(embedding_provider)
    repository = VectorRepository(expected_dimension=manager.dimension)

    vision_provider = build_vision_provider()
    # Tiered OCR: local tesseract first, VLM escalation on poor output.
    # Falls back to the VLM-only processor when tesseract is unavailable
    # (identical to the previous behavior).
    from document_service.intelligence.routing.ocr import build_ocr_processor
    from document_service.config import get_settings
    ocr_processor = build_ocr_processor(vision_provider, get_settings())
    router = (
        ExtractionRouter(
            ocr_processor=ocr_processor,
            vision_processor=vision_provider.vision_processor,
        )
        if (vision_provider and ocr_processor)
        else None
    )
    logger.info(
        "OCR/Vision tiers: OCR=%s, VLM=%s",
        "tesseract+escalation" if ocr_processor and vision_provider
        else ("tesseract-only" if ocr_processor else "disabled"),
        vision_provider.model if vision_provider else "disabled",
    )
    worker = IngestionPipeline(
        embedding_manager=manager,
        vector_repository=repository,
        router=router,
    )
    logger.info("Embedding provider: %s", embedding_label)
    worker.run_worker_loop(
        batch_size=int(os.getenv("INGESTION_BATCH_SIZE", "3")),
        poll_interval_seconds=int(os.getenv("INGESTION_POLL_INTERVAL", "10")),
    )
