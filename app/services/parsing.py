import io
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    VlmConvertOptions,
    VlmPipelineOptions,
)
from docling.datamodel.vlm_engine_options import MlxVlmEngineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling.utils.accelerator_utils import decide_device

logger = logging.getLogger(__name__)

ParserName = Literal["layout_ocr", "granite_vlm"]


def _disable_hub_kernels_without_triton() -> None:
    """Skip Hugging Face hub kernels when Triton is not installed.

    Those kernels are optional CUDA replacements. On Windows the CUDA build of
    PyTorch does not ship Triton, and loading one aborts document parsing.
    """
    if os.environ.get("USE_HUB_KERNELS"):
        return
    try:
        import triton  # noqa: F401
    except ImportError:
        os.environ["USE_HUB_KERNELS"] = "0"


_disable_hub_kernels_without_triton()

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}
ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/octet-stream",
}


@dataclass
class PageText:
    page: int | None
    text: str
    source_type: str


def is_allowed_filename(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def source_type_for(filename: str) -> str:
    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix in {"pdf", "txt", "md", "docx"}:
        return suffix
    return "txt"


def _inference_device() -> str:
    """Pick an NVIDIA GPU, an Apple GPU, or the CPU.

    CUDA covers a normal GPU. MPS is the GPU on an Apple Silicon Mac.
    Granite on a Mac then uses the MLX build of the model when that
    package is installed.
    """
    import torch

    if torch.backends.cuda.is_built() and torch.cuda.is_available():
        requested = AcceleratorDevice.CUDA.value
    elif torch.backends.mps.is_built() and torch.backends.mps.is_available():
        requested = AcceleratorDevice.MPS.value
    else:
        requested = AcceleratorDevice.CPU.value
    device = decide_device(requested)
    logger.info("Docling inference device: %s", device)
    return device


def _accelerator() -> AcceleratorOptions:
    return AcceleratorOptions(device=_inference_device())


def _granite_options(device: str) -> VlmConvertOptions:
    if device == AcceleratorDevice.MPS.value:
        try:
            import mlx_vlm  # noqa: F401
        except ImportError:
            logger.info("Apple GPU is available, but mlx-vlm is not installed")
        else:
            return VlmConvertOptions.from_preset(
                "granite_docling",
                engine_options=MlxVlmEngineOptions(),
            )
    return VlmConvertOptions.from_preset("granite_docling")


def _converter(parser: ParserName) -> DocumentConverter:
    """Build a Docling converter for the selected parser.

    Layout and OCR is the existing PDF pipeline. Granite VLM reads each page
    image with the granite_docling preset instead. Both run on the GPU when
    this machine has one.
    """
    accelerator = _accelerator()
    if parser == "granite_vlm":
        pdf_option = PdfFormatOption(
            pipeline_cls=VlmPipeline,
            pipeline_options=VlmPipelineOptions(
                vlm_options=_granite_options(str(accelerator.device)),
                accelerator_options=accelerator,
            ),
        )
    else:
        pdf_option = PdfFormatOption(
            pipeline_options=PdfPipelineOptions(
                do_ocr=True,
                accelerator_options=accelerator,
            )
        )
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF, InputFormat.DOCX, InputFormat.MD],
        format_options={InputFormat.PDF: pdf_option},
    )


def extract_pages(
    filename: str,
    content: bytes,
    parser: ParserName = "layout_ocr",
) -> list[PageText]:
    suffix = Path(filename).suffix.lower()
    source_type = source_type_for(filename)

    if suffix == ".md":
        text = content.decode("utf-8", errors="ignore")
        return [PageText(page=None, text=text, source_type=source_type)]

    if suffix not in {".pdf", ".docx", ".txt"}:
        raise ValueError(f"Unsupported file type: {suffix}")

    if parser not in ("layout_ocr", "granite_vlm"):
        raise ValueError(f"Unsupported parser: {parser}")

    converter = _converter(parser)
    with io.BytesIO(content) as stream:
        result = converter.convert(DocumentStream(name=f"upload{suffix}", stream=stream))
    if result.status != ConversionStatus.SUCCESS:
        raise ValueError(
            f"Docling conversion did not complete for {filename}: {result.status.value}"
        )

    document = result.document
    if suffix == ".pdf":
        return [
            PageText(
                page=page,
                text=document.export_to_markdown(
                    page_no=page, traverse_pictures=True, image_placeholder=""
                ),
                source_type=source_type,
            )
            for page in sorted(document.pages)
        ]
    text = document.export_to_markdown(image_placeholder="")
    return [PageText(page=None, text=text, source_type=source_type)]


def extract_text(filename: str, content: bytes) -> str:
    pages = extract_pages(filename, content)
    return "\n".join(page.text for page in pages)
