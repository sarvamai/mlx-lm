"""Offline OCR + layout pipeline using local YOLO and MLX Sarvam VLM.

This script ports the sample pipeline to run fully local on macOS:
- Layout detection: local YOLO model via ultralytics
- OCR/captioning: local Sarvam VLM on MLX (loaded through run_vlm.py)
- Output: JSON blocks + Markdown

No Pravah or other web services are used.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image

# Ensure repo root is importable when launched via relative path.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True, slots=True)
class DetectedBlock:
    block_id: str
    layout_tag: str
    confidence: float
    reading_order: int
    bbox: tuple[float, float, float, float]
    text: str


def _sorted_reading_order(
    detections: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Sort detections by top-to-bottom, then left-to-right."""
    return sorted(
        detections,
        key=lambda d: (
            float(d["bbox"][1]),
            float(d["bbox"][0]),
        ),
    )


def _ocr_prompt_for_tag(layout_tag: str, language: str) -> str:
    visual_tags = {"image", "chart", "diagram", "photograph"}
    table_tags = {"table"}
    if layout_tag in table_tags:
        return "Convert this table image to markdown."
    if layout_tag in visual_tags:
        if language == "en-IN":
            return "Describe this image."
        return f"Describe this image in {language}."
    return "Transcribe every visible character in this image. Output text only."


LAYOUT_TAG_TO_MARKDOWN_PREFIX: dict[str, str] = {
    "chapter-title": "#",
    "section-title": "##",
    "sub-section-title": "###",
    "subsub-section-title": "####",
    "headline": "##",
    "sub-headline": "###",
    "subsub-headline": "####",
    "quote": ">",
}


def _render_ordered_list(text: str) -> str:
    lines = text.strip().split("\n")
    items: list[str] = []
    for i, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        cleaned = re.sub(r"^[\d]+[.)]\s*", "", line)
        cleaned = re.sub(r"^[-•*]\s*", "", cleaned)
        if cleaned:
            items.append(f"{i}. {cleaned}")
    return "\n".join(items)


def _render_unordered_list(text: str) -> str:
    lines = text.strip().split("\n")
    items: list[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        cleaned = re.sub(r"^[\d]+[.)]\s*", "", line)
        cleaned = re.sub(r"^[-•*]\s*", "", cleaned)
        if cleaned:
            items.append(f"- {cleaned}")
    return "\n".join(items)


def _render_visual_block(
    block: DetectedBlock,
    pil_image: Image.Image | None,
    figure_max_dimension: int = 1200,
) -> str:
    alt_text = block.layout_tag.capitalize()
    caption = block.text.strip()
    if pil_image is None:
        return f"![{alt_text}]()"

    try:
        x1, y1, x2, y2 = block.bbox
        x1 = max(0, min(int(x1), pil_image.width))
        y1 = max(0, min(int(y1), pil_image.height))
        x2 = max(0, min(int(x2), pil_image.width))
        y2 = max(0, min(int(y2), pil_image.height))
        if x2 <= x1 or y2 <= y1:
            return f"![{alt_text}]()"

        cropped = pil_image.crop((x1, y1, x2, y2))
        if cropped.width > figure_max_dimension or cropped.height > figure_max_dimension:
            ratio = min(
                figure_max_dimension / cropped.width,
                figure_max_dimension / cropped.height,
            )
            new_size = (int(cropped.width * ratio), int(cropped.height * ratio))
            cropped = cropped.resize(new_size, Image.Resampling.LANCZOS)

        buffer = io.BytesIO()
        cropped.save(buffer, format="JPEG", quality=85)
        b64_data = base64.b64encode(buffer.getvalue()).decode("ascii")
        image_md = f"![{alt_text}](data:image/jpeg;base64,{b64_data})"
        if caption:
            return f"{image_md}\n\n*{caption}*"
        return image_md
    except Exception:
        return f"![{alt_text}]()"


def _render_markdown(
    blocks: list[DetectedBlock],
    pil_image: Image.Image | None = None,
) -> str:
    parts: list[str] = []
    footnote_counter = 0
    for block in blocks:
        text = block.text.strip()
        visual_tags = {"image", "chart", "diagram", "photograph"}
        if not text and block.layout_tag not in visual_tags:
            continue

        tag = block.layout_tag
        if tag in visual_tags:
            parts.append(_render_visual_block(block, pil_image))
        elif tag == "image-caption":
            parts.append(f"*{text}*")
        elif tag == "table":
            parts.append(text)
        elif tag in {"ordered-list", "sub-ordered-list", "subsub-ordered-list"}:
            parts.append(_render_ordered_list(text))
        elif tag in {"unordered-list", "sub-unordered-list", "subsub-unordered-list"}:
            parts.append(_render_unordered_list(text))
        elif tag == "formula":
            parts.append(text)
        elif tag == "footnote":
            footnote_counter += 1
            parts.append(f"[^{footnote_counter}]: {text}")
        else:
            prefix = LAYOUT_TAG_TO_MARKDOWN_PREFIX.get(tag)
            if prefix:
                parts.append(f"{prefix} {text}")
            else:
                parts.append(text)
    return "\n\n".join(parts)


class LocalSarvamMlxOCR:
    """Local OCR wrapper around MLX Sarvam VLM."""

    def __init__(
        self,
        model_path: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> None:
        # Imported lazily so --help and lightweight tooling do not require MLX stack.
        from run_vlm import generate, load_model, load_tokenizer

        self._generate = generate
        self._model, self._main_cfg, self._preproc_cfg = load_model(model_path)
        self._tokenizer = load_tokenizer(self._main_cfg, model_path)
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._top_k = top_k

    def extract_text(self, image_bytes: bytes, prompt: str) -> str:
        # run_vlm.generate currently accepts an image path, so we use a temporary file.
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
            tmp.write(image_bytes)
            tmp.flush()
            text = self._generate(
                model=self._model,
                tokenizer=self._tokenizer,
                image_path=tmp.name,
                prompt=prompt,
                main_cfg=self._main_cfg,
                preproc_cfg=self._preproc_cfg,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                top_p=self._top_p,
                top_k=self._top_k,
                repetition_penalty=1.08,
                repetition_window=256,
                no_repeat_ngram_size=8,
                stop_on_eot=True,
            )
            return text.strip()

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def set_max_tokens(self, max_tokens: int) -> None:
        self._max_tokens = max(1, int(max_tokens))


class LocalYoloDetector:
    """Local YOLO detector for document layout blocks."""

    def __init__(self, model_path: str, conf: float, device: str) -> None:
        from ultralytics import YOLO

        self._model = YOLO(model_path)
        self._conf = conf
        self._device = device
        self._names = self._model.names if isinstance(self._model.names, dict) else {}

    @property
    def names(self) -> dict[int, str]:
        return self._names

    def detect(self, image: Image.Image) -> list[dict[str, Any]]:
        results = self._model.predict(
            image,
            conf=self._conf,
            device=self._device,
            verbose=False,
        )
        if not results:
            return []
        result = results[0]
        if result.boxes is None:
            return []

        names = result.names or self._names
        detections: list[dict[str, Any]] = []
        for i in range(len(result.boxes)):
            box = result.boxes[i]
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            detections.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "layout_tag": str(names.get(cls_id, f"class-{cls_id}")),
                    "confidence": score,
                }
            )
        return _sorted_reading_order(detections)


def _looks_like_coco_labels(names: dict[int, str]) -> bool:
    if not names:
        return False
    known = {"person", "car", "bicycle", "dog", "toothbrush", "traffic light"}
    present = {v for v in names.values()}
    return len(known.intersection(present)) >= 3


def _clean_ocr_text(text: str) -> str:
    original = text.strip()
    cleaned = text.strip()
    # Remove common assistant framing to keep markdown useful.
    cleaned = re.sub(r"^\s*The provided image contains.*?\.\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(
        r"(?mi)^\s*The provided image contains.*(?:\n|$)",
        "",
        cleaned,
    )
    cleaned = re.sub(r"^\s*Here(?:'s| is).{0,40}:\s*", "", cleaned, flags=re.I)
    cleaned = cleaned.strip()
    return cleaned if cleaned else original


def _dedupe_neighbor_lines(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    deduped: list[str] = [lines[0]]
    for line in lines[1:]:
        if line != deduped[-1]:
            deduped.append(line)
    return "\n".join(deduped)


def _build_horizontal_strips(
    image: Image.Image,
    target_strip_height: int = 220,
    overlap_ratio: float = 0.2,
) -> list[tuple[int, int, int, int]]:
    if image.height <= target_strip_height:
        return [(0, 0, image.width, image.height)]

    strip_count = max(2, min(8, int(round(image.height / target_strip_height))))
    strip_height = max(120, image.height // strip_count)
    overlap = int(strip_height * overlap_ratio)
    step = max(1, strip_height - overlap)

    boxes: list[tuple[int, int, int, int]] = []
    y = 0
    while y < image.height:
        y2 = min(image.height, y + strip_height)
        boxes.append((0, y, image.width, y2))
        if y2 >= image.height:
            break
        y += step
    return boxes


def _extract_full_page_text(image: Image.Image, ocr: "LocalSarvamMlxOCR") -> str:
    strict_prompt = (
        "You are an OCR engine. Transcribe every visible character exactly as shown. "
        "Preserve line breaks. Do not summarize."
    )
    full_crop = _crop_to_jpeg_bytes(image, (0, 0, image.width, image.height))
    full_text = _clean_ocr_text(ocr.extract_text(full_crop, prompt=strict_prompt))

    strip_texts: list[str] = []
    strip_boxes = _build_horizontal_strips(image)
    for idx, strip_box in enumerate(strip_boxes, start=1):
        print(f"[STEP] Fallback strip OCR {idx}/{len(strip_boxes)}")
        crop = _crop_to_jpeg_bytes(image, strip_box)
        text = _clean_ocr_text(ocr.extract_text(crop, prompt=strict_prompt))
        if text and text.lower() not in {"[empty]", "empty"}:
            strip_texts.append(text)

    merged = _dedupe_neighbor_lines("\n".join(strip_texts))
    # Prefer tiled result if richer than one-shot full page.
    best = merged if len(merged) > len(full_text) else full_text
    return best.strip()


def _crop_to_jpeg_bytes(image: Image.Image, bbox: tuple[float, float, float, float]) -> bytes:
    x1, y1, x2, y2 = bbox
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(image.width, int(x2))
    y2 = min(image.height, int(y2))
    if x2 <= x1 or y2 <= y1:
        return b""
    crop = image.crop((x1, y1, x2, y2)).convert("RGB")
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def run_pipeline_with_clients(
    image: Image.Image,
    yolo: LocalYoloDetector,
    ocr: LocalSarvamMlxOCR,
    source_label: str,
    language: str,
    skip_tags: set[str],
) -> tuple[list[DetectedBlock], str]:
    print(f"[STEP] Loaded image: {source_label} ({image.width}x{image.height})")
    if _looks_like_coco_labels(yolo.names):
        print(
            "[WARN] YOLO model appears to be COCO (generic objects), not document layout labels."
        )
        print("[WARN] Fallback full-page OCR will be used if no detections are found.")

    print("[STEP] Running YOLO detection")
    detections = yolo.detect(image)
    print(f"[STEP] YOLO detections: {len(detections)}")
    blocks: list[DetectedBlock] = []

    if not detections:
        print("[STEP] No YOLO blocks found; running tiled full-page Sarvam OCR fallback.")
        full_text = _extract_full_page_text(image, ocr)
        if not full_text:
            full_text = "[NO_TEXT_EXTRACTED]"
        fallback_block = DetectedBlock(
            block_id="block_001",
            layout_tag="paragraph",
            confidence=1.0,
            reading_order=1,
            bbox=(0.0, 0.0, float(image.width), float(image.height)),
            text=full_text,
        )
        blocks.append(fallback_block)
        markdown = _render_markdown(blocks, image)
        print("[STEP] Fallback OCR complete.")
        return blocks, markdown

    for idx, det in enumerate(detections, start=1):
        layout_tag = det["layout_tag"]
        block_id = f"block_{idx:03d}"
        if layout_tag in skip_tags:
            block_text = ""
        else:
            crop_bytes = _crop_to_jpeg_bytes(image, det["bbox"])
            if crop_bytes:
                prompt = _ocr_prompt_for_tag(layout_tag, language)
                print(f"[STEP] OCR block {idx}/{len(detections)} tag={layout_tag}")
                block_text = _clean_ocr_text(ocr.extract_text(crop_bytes, prompt=prompt))
            else:
                block_text = ""
        blocks.append(
            DetectedBlock(
                block_id=block_id,
                layout_tag=layout_tag,
                confidence=float(det["confidence"]),
                reading_order=idx,
                bbox=(
                    float(det["bbox"][0]),
                    float(det["bbox"][1]),
                    float(det["bbox"][2]),
                    float(det["bbox"][3]),
                ),
                text=block_text,
            )
        )

    markdown = _render_markdown(blocks, image)
    if not markdown.strip():
        print("[STEP] Markdown is empty after block OCR; attempting tiled full-page fallback.")
        full_text = _extract_full_page_text(image, ocr)
        if full_text:
            markdown = full_text
    return blocks, markdown


def run_pipeline(
    image_path: str,
    yolo_model_path: str,
    sarvam_model_path: str,
    language: str,
    yolo_confidence: float,
    yolo_device: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    skip_tags: set[str],
) -> tuple[list[DetectedBlock], str]:
    image = Image.open(image_path).convert("RGB")
    yolo = LocalYoloDetector(
        model_path=yolo_model_path,
        conf=yolo_confidence,
        device=yolo_device,
    )
    ocr = LocalSarvamMlxOCR(
        model_path=sarvam_model_path,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )
    return run_pipeline_with_clients(
        image=image,
        yolo=yolo,
        ocr=ocr,
        source_label=image_path,
        language=language,
        skip_tags=skip_tags,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline MLX OCR + YOLO pipeline (no web services)",
    )
    parser.add_argument("--image", required=True, help="Input page/image path")
    parser.add_argument("--yolo-model", required=True, help="Local YOLO .pt model path")
    parser.add_argument(
        "--sarvam-model",
        required=True,
        help="Local Sarvam VLM checkpoint folder (same format as run_vlm.py)",
    )
    parser.add_argument("--language", default="en-IN")
    parser.add_argument("--yolo-confidence", type=float, default=0.25)
    parser.add_argument("--yolo-device", default="cpu", help="cpu, mps, or cuda")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument(
        "--skip-tags",
        default="header,footer,page-number,folio,placeholder-text",
        help="Comma-separated layout tags to skip OCR for",
    )
    parser.add_argument("--json-out", default="", help="Path to write JSON output")
    parser.add_argument("--markdown-out", default="", help="Path to write markdown output")
    args = parser.parse_args()

    skip_tags = {tag.strip() for tag in args.skip_tags.split(",") if tag.strip()}
    blocks, markdown = run_pipeline(
        image_path=args.image,
        yolo_model_path=args.yolo_model,
        sarvam_model_path=args.sarvam_model,
        language=args.language,
        yolo_confidence=args.yolo_confidence,
        yolo_device=args.yolo_device,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        skip_tags=skip_tags,
    )

    output = {"blocks": [asdict(block) for block in blocks], "markdown": markdown}

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(output, ensure_ascii=True, indent=2))
        print(f"Wrote JSON output to {json_path}")
    else:
        print(json.dumps(output, ensure_ascii=True, indent=2))

    if args.markdown_out:
        md_path = Path(args.markdown_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(markdown)
        print(f"Wrote markdown output to {md_path}")


if __name__ == "__main__":
    main()
