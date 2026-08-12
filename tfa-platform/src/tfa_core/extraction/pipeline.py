"""tfa_core.extraction.pipeline — end-to-end processing of one document.

blob event -> queue message -> THIS -> SQL row(s) + status item

Idempotent: document_id is derived from blob path + content hash, and the SQL
write is delete-then-insert on that key, so at-least-once queue delivery is
safe. Failures raise, letting the Functions host retry and eventually
dead-letter to the poison queue with the status item marked 'failed'.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from tfa_core.config import Settings, get_credential, get_settings
from tfa_core.extraction.document_intelligence import LayoutExtractor
from tfa_core.extraction.llm_extractor import ExtractionFailed, LLMExtractor
from tfa_core.extraction.reconciliation import (
    FxRate, NegotiatedRate, RateDirectory, build_records,
)
from tfa_core.llm.provider import build_llm
from tfa_core.storage.repositories import (
    BlobRepository, FolioSqlRepository, ProcessingStatusRepository,
)

logger = logging.getLogger(__name__)

_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


@dataclass
class WorkItem:
    """Queue message payload."""
    container: str
    blob_path: str            # "<identifier>-<user>/<file>"
    identifier: str
    uploading_person_name: str
    file_name: str


@dataclass
class RateContext:
    """Injected per-run: negotiated rates + FX. Sourced from SQL/SAP feed."""
    directory: RateDirectory
    fx_by_currency: dict[str, FxRate]


class FolioPipeline:
    def __init__(self, settings: Optional[Settings] = None):
        s = settings or get_settings()
        cred = get_credential()
        self._settings = s
        self._blobs = BlobRepository(s.storage_account_url, cred)
        self._layout = LayoutExtractor(
            s.docintel_endpoint, cred, s.docintel_model,
            render_dpi=s.render_dpi, max_pages=s.max_pages_per_doc,
        )
        llm = build_llm(s.llm_provider, s.llm_endpoint, s.llm_deployment,
                        s.llm_api_version, cred)
        if s.extraction_engine == "graph":
            from tfa_core.graph.extraction_graph import GraphExtractor
            self._extractor = GraphExtractor(
                llm, max_attempts=s.llm_extraction_max_attempts,
                max_output_tokens=s.llm_max_output_tokens,
            )
        else:
            self._extractor = LLMExtractor(
                llm, max_attempts=s.llm_extraction_max_attempts,
                max_output_tokens=s.llm_max_output_tokens,
            )
        self._sql = FolioSqlRepository(s.sql_server, s.sql_database, s.sql_table, cred)
        self._status = ProcessingStatusRepository(
            s.cosmos_endpoint, s.cosmos_database, s.cosmos_status_container, cred,
        )

    def process(self, item: WorkItem, rates: RateContext) -> str:
        """Returns the resulting status string."""
        doc_key = f"{item.identifier}/{item.file_name}"
        content, blob_md5 = self._blobs.download(item.container, item.blob_path)
        logger.info("Processing %s (%d bytes)", doc_key, len(content))

        lower = item.file_name.lower()
        if lower.endswith(".pdf"):
            layout = self._layout.analyze_pdf(content, item.file_name)
        elif lower.endswith(_IMAGE_SUFFIXES):
            media = "image/png" if lower.endswith(".png") else "image/jpeg"
            layout = self._layout.analyze_image(content, item.file_name, media)
        elif lower.endswith((".xlsx", ".xlsm", ".xls")):
            from tfa_core.extraction.excel_reader import analyze_excel
            layout = analyze_excel(content, item.file_name)
        else:
            self._status.mark(document_id=blob_md5, identifier=item.identifier,
                              file_name=item.file_name, status="failed",
                              detail=f"Unsupported file type: {item.file_name}")
            return "failed"

        self._status.mark(document_id=blob_md5, identifier=item.identifier,
                          file_name=item.file_name, status="processing")

        try:
            outcome = self._extractor.extract(layout, item.file_name)
        except ExtractionFailed as e:
            self._status.mark(document_id=blob_md5, identifier=item.identifier,
                              file_name=item.file_name, status="failed",
                              detail=str(e))
            raise  # let the Functions host retry / poison-queue it

        x = outcome.extraction
        is_hotel = x.document_type.value == "hotel_folio"
        rate = rates.directory.match(x.hotel_name, x.country) if is_hotel else None
        fx = rates.fx_by_currency.get(x.currency)
        warnings = list(outcome.warnings)
        if is_hotel and rate is None:
            warnings.append(f"No negotiated rate matched for '{x.hotel_name}'.")
        if fx is None and x.currency != "USD":
            warnings.append(f"No FX rate available for {x.currency}; USD fields null.")
        if x.currency == "USD" and fx is None:
            fx = FxRate(currency="USD", usd_per_unit=__import__("decimal").Decimal("1"))

        records = build_records(
            x,
            file_name=item.file_name,
            identifier_name=item.identifier,
            uploading_person_name=item.uploading_person_name,
            blob_md5=blob_md5,
            rate=rate,
            fx=fx,
            needs_review=outcome.needs_review,
            warnings=warnings,
        )
        document_id = records[0].document_id
        n = self._sql.upsert_document(document_id, records)

        status = "needs_review" if outcome.needs_review else "succeeded"
        self._status.mark(document_id=document_id, identifier=item.identifier,
                          file_name=item.file_name, status=status,
                          detail="; ".join(warnings) or None,
                          attempts=outcome.attempts)
        logger.info("%s -> %d row(s), status=%s, attempts=%d",
                    doc_key, n, status, outcome.attempts)
        return status
