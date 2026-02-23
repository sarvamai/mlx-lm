"""Localhost API server for offline MLX OCR pipeline.

This server runs fully local and exposes upload endpoints similar in spirit
to akshar_api_service (health + document processing).
"""

from __future__ import annotations

import argparse
import io
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from PIL import Image

from mlx_offline_port import (
    LocalSarvamMlxOCR,
    LocalYoloDetector,
    run_pipeline_with_clients,
)

try:
    import pymupdf as fitz
except Exception:  # pragma: no cover - optional runtime dependency
    try:
        import fitz  # type: ignore
    except Exception:
        fitz = None


class HealthResponse(BaseModel):
    status: str


class BlockResponse(BaseModel):
    block_id: str
    layout_tag: str
    confidence: float
    reading_order: int
    bbox: tuple[float, float, float, float]
    text: str


class PageResult(BaseModel):
    page_number: int
    markdown: str
    blocks: list[BlockResponse]


class ProcessDocumentResponse(BaseModel):
    filename: str
    page_count: int
    pages: list[PageResult]
    combined_markdown: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class _Runtime:
    def __init__(
        self,
        yolo_model_path: str,
        sarvam_model_path: str,
        yolo_confidence: float,
        yolo_device: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> None:
        self._lock = threading.Lock()
        self._ready = False
        self._init_error: str | None = None
        self._yolo_model_path = yolo_model_path
        self._sarvam_model_path = sarvam_model_path
        self._yolo_confidence = yolo_confidence
        self._yolo_device = yolo_device
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._top_k = top_k
        self.yolo: LocalYoloDetector | None = None
        self.ocr: LocalSarvamMlxOCR | None = None

    def ensure_ready(self) -> None:
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            try:
                self.yolo = LocalYoloDetector(
                    model_path=self._yolo_model_path,
                    conf=self._yolo_confidence,
                    device=self._yolo_device,
                )
                self.ocr = LocalSarvamMlxOCR(
                    model_path=self._sarvam_model_path,
                    max_tokens=self._max_tokens,
                    temperature=self._temperature,
                    top_p=self._top_p,
                    top_k=self._top_k,
                )
                self._ready = True
                self._init_error = None
            except Exception as exc:
                self._init_error = str(exc)
                raise

    @property
    def init_error(self) -> str | None:
        return self._init_error


def _images_from_upload(file_bytes: bytes, filename: str) -> list[Image.Image]:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        if fitz is None:
            raise HTTPException(
                status_code=500,
                detail="PyMuPDF (fitz) is not available for PDF processing.",
            )
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        if doc.page_count == 0:
            raise HTTPException(status_code=400, detail="PDF contains no pages.")
        pages: list[Image.Image] = []
        matrix = fitz.Matrix(220 / 72.0, 220 / 72.0)
        for i in range(doc.page_count):
            page = doc.load_page(i)
            pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB)
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            pages.append(image)
        doc.close()
        return pages

    try:
        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        return [image]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unsupported or invalid file: {exc}")


def _images_from_pdf_bytes(file_bytes: bytes) -> list[Image.Image]:
    if fitz is None:
        raise HTTPException(
            status_code=500,
            detail="PyMuPDF (fitz) is not available for PDF processing.",
        )
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    if doc.page_count == 0:
        raise HTTPException(status_code=400, detail="PDF contains no pages.")
    pages: list[Image.Image] = []
    matrix = fitz.Matrix(220 / 72.0, 220 / 72.0)
    for i in range(doc.page_count):
        page = doc.load_page(i)
        pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB)
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        pages.append(image)
    doc.close()
    return pages


def _image_from_upload(file_bytes: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unsupported or invalid image: {exc}")


def create_app(runtime: _Runtime) -> FastAPI:
    app = FastAPI(title="Akshar MLX Local API", version="0.1.0")
    app.state.runtime = runtime

    @app.get("/health/live", response_model=HealthResponse)
    async def health_live() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/health/ready", response_model=HealthResponse)
    async def health_ready() -> HealthResponse:
        try:
            app.state.runtime.ensure_ready()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Model init failed: {exc}")
        return HealthResponse(status="ok")

    @app.post("/v1/process-document", response_model=ProcessDocumentResponse)
    async def process_document(
        file: UploadFile = File(...),
        language: str = Form("en-IN"),
        skip_tags: str = Form("header,footer,page-number,folio,placeholder-text"),
        max_tokens: int = Form(0),
    ) -> ProcessDocumentResponse:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing filename.")
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Empty uploaded file.")

        runtime.ensure_ready()
        assert runtime.yolo is not None
        assert runtime.ocr is not None

        pages = _images_from_upload(file_bytes, file.filename)
        source_type = "pdf" if file.filename.lower().endswith(".pdf") else "image"
        response = _process_images(
            runtime=runtime,
            filename=file.filename,
            pages=pages,
            language=language,
            skip_tags=skip_tags,
            max_tokens=max_tokens,
        )
        response.metadata["source_type"] = source_type
        return response

    @app.post("/v1/process-image", response_model=ProcessDocumentResponse)
    async def process_image(
        file: UploadFile = File(...),
        language: str = Form("en-IN"),
        skip_tags: str = Form("header,footer,page-number,folio,placeholder-text"),
        max_tokens: int = Form(0),
    ) -> ProcessDocumentResponse:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing filename.")
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Empty uploaded file.")
        image = _image_from_upload(file_bytes)
        response = _process_images(
            runtime=runtime,
            filename=file.filename,
            pages=[image],
            language=language,
            skip_tags=skip_tags,
            max_tokens=max_tokens,
        )
        response.metadata["source_type"] = "image"
        return response

    @app.post("/v1/process-images", response_model=ProcessDocumentResponse)
    async def process_images(
        files: list[UploadFile] = File(...),
        language: str = Form("en-IN"),
        skip_tags: str = Form("header,footer,page-number,folio,placeholder-text"),
        max_tokens: int = Form(0),
    ) -> ProcessDocumentResponse:
        if not files:
            raise HTTPException(status_code=400, detail="No files uploaded.")
        images: list[Image.Image] = []
        names: list[str] = []
        for file in files:
            if not file.filename:
                raise HTTPException(status_code=400, detail="One uploaded file has no filename.")
            file_bytes = await file.read()
            if not file_bytes:
                raise HTTPException(status_code=400, detail=f"Uploaded file is empty: {file.filename}")
            images.append(_image_from_upload(file_bytes))
            names.append(file.filename)
        combined_name = ",".join(names)
        response = _process_images(
            runtime=runtime,
            filename=combined_name,
            pages=images,
            language=language,
            skip_tags=skip_tags,
            max_tokens=max_tokens,
        )
        response.metadata["source_type"] = "images"
        response.metadata["input_filenames"] = names
        return response

    @app.post("/v1/process-pdf", response_model=ProcessDocumentResponse)
    async def process_pdf(
        file: UploadFile = File(...),
        language: str = Form("en-IN"),
        skip_tags: str = Form("header,footer,page-number,folio,placeholder-text"),
        max_tokens: int = Form(0),
    ) -> ProcessDocumentResponse:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing filename.")
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Empty uploaded file.")
        pages = _images_from_pdf_bytes(file_bytes)
        response = _process_images(
            runtime=runtime,
            filename=file.filename,
            pages=pages,
            language=language,
            skip_tags=skip_tags,
            max_tokens=max_tokens,
        )
        response.metadata["source_type"] = "pdf"
        return response

    def _process_images(
        runtime: _Runtime,
        filename: str,
        pages: list[Image.Image],
        language: str,
        skip_tags: str,
        max_tokens: int,
    ) -> ProcessDocumentResponse:
        runtime.ensure_ready()
        assert runtime.yolo is not None
        assert runtime.ocr is not None

        effective_max_tokens = max_tokens if max_tokens > 0 else len(pages) * 1024
        runtime.ocr.set_max_tokens(effective_max_tokens)
        skip_tag_set = {tag.strip() for tag in skip_tags.split(",") if tag.strip()}
        page_results: list[PageResult] = []
        combined_parts: list[str] = []
        for idx, image in enumerate(pages, start=1):
            blocks, markdown = run_pipeline_with_clients(
                image=image,
                yolo=runtime.yolo,
                ocr=runtime.ocr,
                source_label=f"{file.filename}:p{idx}",
                language=language,
                skip_tags=skip_tag_set,
            )
            block_models = [BlockResponse(**asdict(block)) for block in blocks]
            page_results.append(
                PageResult(
                    page_number=idx,
                    markdown=markdown,
                    blocks=block_models,
                )
            )
            combined_parts.append(markdown.strip())

        combined_markdown = "\n\n---\n\n".join(part for part in combined_parts if part)
        return ProcessDocumentResponse(
            filename=filename,
            page_count=len(page_results),
            pages=page_results,
            combined_markdown=combined_markdown,
            metadata={
                "language": language,
                "effective_max_tokens": effective_max_tokens,
                "yolo_model_path": runtime._yolo_model_path,
                "sarvam_model_path": runtime._sarvam_model_path,
            },
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local MLX OCR API server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--yolo-model", required=True)
    parser.add_argument("--sarvam-model", required=True)
    parser.add_argument("--yolo-confidence", type=float, default=0.25)
    parser.add_argument("--yolo-device", default="mps")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=1)
    args = parser.parse_args()

    runtime = _Runtime(
        yolo_model_path=args.yolo_model,
        sarvam_model_path=args.sarvam_model,
        yolo_confidence=args.yolo_confidence,
        yolo_device=args.yolo_device,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )
    app = create_app(runtime)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
