"""#6 & #7 Creative media inspection, OpenCV video frame extraction, and Pillow crop tool."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Literal

import cv2
from PIL import Image, ImageStat
from pydantic import BaseModel, Field

from campaign_agent.tools.data_loader import AdVariant, VideoSegmentMetric


class ImageMetadata(BaseModel):
    """Deterministic image inspection summary from Pillow."""

    file_name: str
    file_path: Path
    width: int
    height: int
    aspect_ratio: float
    mode: str
    mean_rgb: tuple[float, float, float]


class ExtractedFrame(BaseModel):
    """Single extracted video frame metadata and optional encoded bytes or saved path."""

    timestamp_ms: int
    timestamp_label: str
    width: int
    height: int
    saved_path: Path | None = None
    jpeg_bytes: bytes | None = Field(default=None, repr=False)


class VideoMetadata(BaseModel):
    """Deterministic video inspection summary from OpenCV."""

    file_name: str
    file_path: Path
    fps: float
    frame_count: int
    duration_ms: int
    width: int
    height: int
    extracted_frames: list[ExtractedFrame] = Field(default_factory=list)


class ImageCropResult(BaseModel):
    """Result of cropping an image region via Pillow."""

    source_path: Path
    crop_box_px: tuple[int, int, int, int]
    cropped_width: int
    cropped_height: int
    saved_path: Path | None = None
    jpeg_bytes: bytes | None = Field(default=None, repr=False)


class MediaInspectionReport(BaseModel):
    """Complete deterministic creative inspection report for an AdVariant."""

    ad_id: str
    brand: str
    ad_source: Literal["campaign", "peer"]
    media_kind: Literal["text_only", "image", "carousel", "video"]
    ad_copy: str | None = None
    sentences: list[str] = Field(default_factory=list)
    cta: str | None = None
    images: list[ImageMetadata] = Field(default_factory=list)
    video: VideoMetadata | None = None
    crop_preview: ImageCropResult | None = None


def format_ms(ms: int) -> str:
    """Format milliseconds into MM:SS or MM:SS.d matching output_json.md conventions."""
    total_sec = ms / 1000.0
    mins = int(total_sec // 60)
    rem = total_sec - mins * 60
    if abs(rem - round(rem)) < 0.05:
        return f"{mins:02d}:{int(round(rem)):02d}"
    return f"{mins:02d}:{rem:04.1f}"


def format_ms_range(start_ms: int, end_ms: int) -> str:
    """Format a [start_ms, end_ms] range using en-dash (e.g. 00:03–00:04)."""
    return f"{format_ms(start_ms)}–{format_ms(end_ms)}"


def _split_sentences(text: str | None) -> list[str]:
    if not text:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    return parts


def _resize_pil_max_dim(img: Image.Image, max_dim: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_dim:
        return img
    scale = max_dim / float(max(w, h))
    return img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)


def encode_pil_jpeg(img: Image.Image, max_dim: int = 1024, quality: int = 85) -> bytes:
    """Encode a PIL Image into compact JPEG bytes for multimodal inspection."""
    rgb = img.convert("RGB")
    resized = _resize_pil_max_dim(rgb, max_dim=max_dim)
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def inspect_image_file(image_path: Path) -> ImageMetadata:
    """Inspect an image file using Pillow without modifying the source file."""
    with Image.open(image_path) as img:
        w, h = img.size
        mode = img.mode
        rgb = img.convert("RGB")
        stat = ImageStat.Stat(rgb)
        mean_rgb = tuple(round(float(c), 2) for c in stat.mean[:3])
    return ImageMetadata(
        file_name=image_path.name,
        file_path=image_path,
        width=w,
        height=h,
        aspect_ratio=round(w / h, 4) if h > 0 else 0.0,
        mode=mode,
        mean_rgb=(mean_rgb[0], mean_rgb[1], mean_rgb[2]),
    )


def extract_image_crop(
    image_path: Path,
    top_pct: float = 1.0,
    left_pct: float = 0.0,
    right_pct: float = 1.0,
    top_start_pct: float = 0.0,
    out_path: Path | None = None,
    encode_jpeg: bool = True,
    max_dim: int = 1024,
) -> ImageCropResult:
    """Crop a normalized sub-region (e.g. top 76% height -> top_pct=0.76) using Pillow."""
    if not (0.0 <= top_start_pct < top_pct <= 1.0) or not (0.0 <= left_pct < right_pct <= 1.0):
        raise ValueError("Crop percentages must satisfy 0 <= start < end <= 1")

    with Image.open(image_path) as img:
        w, h = img.size
        box = (
            int(round(w * left_pct)),
            int(round(h * top_start_pct)),
            int(round(w * right_pct)),
            int(round(h * top_pct)),
        )
        cropped = img.crop(box)
        cw, ch = cropped.size
        saved: Path | None = None
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cropped.convert("RGB").save(out_path, format="JPEG", quality=90)
            saved = out_path
        jbytes = encode_pil_jpeg(cropped, max_dim=max_dim) if encode_jpeg else None

    return ImageCropResult(
        source_path=image_path,
        crop_box_px=box,
        cropped_width=cw,
        cropped_height=ch,
        saved_path=saved,
        jpeg_bytes=jbytes,
    )


def _select_video_timestamps(
    duration_ms: int,
    timestamps_ms: list[int] | None,
    video_segments: list[VideoSegmentMetric] | None,
) -> list[int]:
    if timestamps_ms:
        chosen = list(timestamps_ms)
    else:
        chosen = [0]
        if duration_ms > 1000:
            chosen.append(duration_ms // 2)
        if duration_ms > 200:
            chosen.append(max(0, duration_ms - 250))
        if video_segments:
            for seg in video_segments:
                chosen.append(seg.segment_start_ms)
                chosen.append((seg.segment_start_ms + seg.segment_end_ms) // 2)
                chosen.append(max(seg.segment_start_ms, seg.segment_end_ms - 50))
    clamped = sorted({max(0, min(t, max(0, duration_ms - 1))) for t in chosen})
    return clamped


def extract_video_frames(
    video_path: Path,
    timestamps_ms: list[int] | None = None,
    video_segments: list[VideoSegmentMetric] | None = None,
    out_dir: Path | None = None,
    encode_jpeg: bool = True,
    max_dim: int = 1024,
) -> VideoMetadata:
    """Inspect an .mp4 file and extract keyframes at requested/segment timestamps via OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Unable to open video file: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_ms = int(round((frame_count / fps) * 1000.0)) if (fps > 0 and frame_count > 0) else 0

        targets = _select_video_timestamps(duration_ms, timestamps_ms, video_segments)
        frames: list[ExtractedFrame] = []

        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)

        for ts in targets:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(ts))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            saved_path: Path | None = None
            if out_dir is not None:
                saved_path = out_dir / f"{video_path.stem}_t{ts}ms.jpg"
                _resize_pil_max_dim(pil_img, max_dim=max_dim).save(saved_path, format="JPEG", quality=88)
            jbytes = encode_pil_jpeg(pil_img, max_dim=max_dim) if encode_jpeg else None
            frames.append(
                ExtractedFrame(
                    timestamp_ms=ts,
                    timestamp_label=format_ms(ts),
                    width=pil_img.width,
                    height=pil_img.height,
                    saved_path=saved_path,
                    jpeg_bytes=jbytes,
                )
            )
    finally:
        cap.release()

    return VideoMetadata(
        file_name=video_path.name,
        file_path=video_path,
        fps=round(fps, 3),
        frame_count=frame_count,
        duration_ms=duration_ms,
        width=width,
        height=height,
        extracted_frames=frames,
    )


def inspect_ad_media(
    ad: AdVariant,
    video_segments: list[VideoSegmentMetric] | None = None,
    extract_frames: bool = True,
    encode_jpeg: bool = False,
    crop_top_pct: float | None = None,
    output_dir: Path | None = None,
) -> MediaInspectionReport:
    """Run deterministic OpenCV/Pillow inspection on an AdVariant's creative assets."""
    images: list[ImageMetadata] = []
    video_meta: VideoMetadata | None = None
    crop_res: ImageCropResult | None = None

    if ad.media_kind in ("image", "carousel"):
        for img_path in ad.media_files:
            images.append(inspect_image_file(img_path))
        if crop_top_pct is not None and ad.media_files:
            crop_out = (
                output_dir / f"{ad.ad_id}_crop_top{int(round(crop_top_pct * 100))}.jpg"
                if output_dir is not None
                else None
            )
            crop_res = extract_image_crop(
                ad.media_files[0],
                top_pct=crop_top_pct,
                out_path=crop_out,
                encode_jpeg=encode_jpeg,
            )
    elif ad.media_kind == "video" and ad.media_files:
        if extract_frames:
            video_meta = extract_video_frames(
                ad.media_files[0],
                video_segments=video_segments,
                out_dir=output_dir,
                encode_jpeg=encode_jpeg,
            )

    return MediaInspectionReport(
        ad_id=ad.ad_id,
        brand=ad.brand,
        ad_source=ad.ad_source,
        media_kind=ad.media_kind,
        ad_copy=ad.ad_copy,
        sentences=_split_sentences(ad.ad_copy),
        cta=ad.cta,
        images=images,
        video=video_meta,
        crop_preview=crop_res,
    )
