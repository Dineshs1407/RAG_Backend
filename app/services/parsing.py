import io
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.pipeline_options import (
    ConvertPipelineOptions,
    PdfPipelineOptions,
    PictureDescriptionVlmEngineOptions,
    VlmConvertOptions,
    VlmPipelineOptions,
)
from docling.datamodel.vlm_engine_options import MlxVlmEngineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption, WordFormatOption
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling.utils.accelerator_utils import decide_device

logger = logging.getLogger(__name__)

ParserName = Literal["layout_ocr", "smol_docling"]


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

_LIBREOFFICE_CANDIDATES = (
    Path(r"C:\Program Files\LibreOffice\program\soffice.com"),
    Path(r"C:\Program Files\LibreOffice\program\soffice.exe"),
    Path(r"C:\Program Files (x86)\LibreOffice\program\soffice.com"),
    Path(r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"),
    Path("/Applications/LibreOffice.app/Contents/MacOS/soffice"),
)


def _enable_libreoffice() -> str | None:
    """Point Docling at LibreOffice so a legacy .doc can be converted to .docx.

    Windows uses soffice.com. A Mac uses the LibreOffice.app binary, and either
    platform can also expose soffice on PATH.
    """
    configured = os.environ.get("DOCLING_LIBREOFFICE_CMD")
    if configured:
        return configured
    for candidate in _LIBREOFFICE_CANDIDATES:
        if candidate.is_file():
            os.environ["DOCLING_LIBREOFFICE_CMD"] = str(candidate)
            logger.info("Using LibreOffice at %s", candidate)
            return str(candidate)
    found = shutil.which("soffice") or shutil.which("libreoffice")
    if found:
        os.environ["DOCLING_LIBREOFFICE_CMD"] = found
        logger.info("Using LibreOffice at %s", found)
        return found
    return None


ALLOWED_EXTENSIONS = {".pdf", ".doc", ".docx", ".txt", ".md"}
ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/msword",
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
    if suffix in {"pdf", "doc", "docx", "txt", "md"}:
        return suffix
    return "txt"


def _inference_device() -> str:
    """Pick an NVIDIA GPU, an Apple GPU, or the CPU.

    CUDA covers a normal GPU. MPS is the GPU on an Apple Silicon Mac.
    SmolDocling on a Mac then uses the MLX build of the model when that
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


_PICTURE_PROMPT = (
    "Describe this image so the description can stand in for it in a text search. "
    "Transcribe visible text, labels, and numbers, and explain charts, diagrams, and figures."
)


def _picture_description(device: str) -> PictureDescriptionVlmEngineOptions:
    """SmolVLM caption for each picture, matching the Semantic parser."""
    engine_options: dict[str, MlxVlmEngineOptions] = {}
    if device == AcceleratorDevice.MPS.value:
        try:
            import mlx_vlm  # noqa: F401
        except ImportError:
            logger.info("Apple GPU is available, but mlx-vlm is not installed")
        else:
            engine_options["engine_options"] = MlxVlmEngineOptions()
    return PictureDescriptionVlmEngineOptions.from_preset(
        "smolvlm",
        prompt=_PICTURE_PROMPT,
        generation_config={"max_new_tokens": 512, "do_sample": False},
        picture_area_threshold=0.0,
        **engine_options,
    )


def _smol_docling_options(device: str) -> VlmConvertOptions:
    if device == AcceleratorDevice.MPS.value:
        try:
            import mlx_vlm  # noqa: F401
        except ImportError:
            logger.info("Apple GPU is available, but mlx-vlm is not installed")
        else:
            return VlmConvertOptions.from_preset(
                "smoldocling",
                engine_options=MlxVlmEngineOptions(),
            )
    return VlmConvertOptions.from_preset("smoldocling")


def _converter(parser: ParserName) -> DocumentConverter:
    """Build a Docling converter for the selected parser.

    Layout and OCR finds regions, reads text, and describes each picture with
    SmolVLM. SmolDocling reads each page image with the smoldocling preset,
    then SmolVLM describes every picture region it found. Both run on the GPU
    when this machine has one.
    """
    accelerator = _accelerator()
    description = _picture_description(str(accelerator.device))
    if parser == "smol_docling":
        pdf_option = PdfFormatOption(
            pipeline_cls=VlmPipeline,
            pipeline_options=VlmPipelineOptions(
                vlm_options=_smol_docling_options(str(accelerator.device)),
                accelerator_options=accelerator,
                do_picture_description=True,
                generate_page_images=True,
                generate_picture_images=True,
                picture_description_options=description,
            ),
        )
    else:
        pdf_option = PdfFormatOption(
            pipeline_options=PdfPipelineOptions(
                do_ocr=True,
                do_picture_description=True,
                generate_picture_images=True,
                images_scale=2.0,
                picture_description_options=description,
                accelerator_options=accelerator,
            )
        )
    docx_option = WordFormatOption(
        pipeline_options=ConvertPipelineOptions(
            do_picture_description=True,
            picture_description_options=description.model_copy(deep=True),
            accelerator_options=accelerator,
        )
    )
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF, InputFormat.DOCX, InputFormat.DOC, InputFormat.MD],
        format_options={
            InputFormat.PDF: pdf_option,
            InputFormat.DOCX: docx_option,
        },
    )


def _picture_caption(picture: object) -> str:
    meta = getattr(picture, "meta", None)
    description = getattr(meta, "description", None) if meta is not None else None
    text = getattr(description, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    for annotation in getattr(picture, "annotations", None) or []:
        annotation_text = getattr(annotation, "text", None)
        if isinstance(annotation_text, str) and annotation_text.strip():
            return annotation_text.strip()
    return ""


def _with_picture_descriptions(document: object, markdown: str, page_no: int | None = None) -> str:
    """Keep picture captions in the text that gets indexed.

    Markdown export includes a caption when it is stored on the picture. This
    appends any caption the export left out, which is what happens when a page
    is only a picture and the image placeholder is removed.
    """
    captions: list[str] = []
    for picture in getattr(document, "pictures", None) or []:
        provenance = getattr(picture, "prov", None) or []
        if page_no is not None and provenance:
            pages = {getattr(item, "page_no", None) for item in provenance}
            if page_no not in pages:
                continue
        caption = _picture_caption(picture)
        if caption and caption not in markdown and caption not in captions:
            captions.append(caption)
    if not captions:
        return markdown
    body = markdown.strip()
    extra = "\n\n".join(captions)
    if not body:
        return extra
    return f"{body}\n\n{extra}"


def extract_pages(
    filename: str,
    content: bytes,
    parser: ParserName = "layout_ocr",
) -> list[PageText]:
    suffix = Path(filename).suffix.lower()
    source_type = source_type_for(filename)

    if suffix in {".txt", ".md"}:
        text = content.decode("utf-8", errors="ignore")
        return [PageText(page=None, text=text, source_type=source_type)]

    if suffix not in {".pdf", ".doc", ".docx"}:
        raise ValueError(f"Unsupported file type: {suffix}")

    if parser not in ("layout_ocr", "smol_docling"):
        raise ValueError(f"Unsupported parser: {parser}")

    if suffix == ".doc" and _enable_libreoffice() is None:
        raise ValueError(
            f"{filename} is a legacy Word file. "
            "LibreOffice is required to convert it before parsing."
        )
    _enable_libreoffice()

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
                text=_with_picture_descriptions(
                    document,
                    document.export_to_markdown(
                        page_no=page, traverse_pictures=True, image_placeholder=""
                    ),
                    page_no=page,
                ),
                source_type=source_type,
            )
            for page in sorted(document.pages)
        ]
    text = _with_picture_descriptions(document, document.export_to_markdown(image_placeholder=""))
    return [PageText(page=None, text=text, source_type=source_type)]


def extract_text(filename: str, content: bytes) -> str:
    pages = extract_pages(filename, content)
    return "\n".join(page.text for page in pages)
