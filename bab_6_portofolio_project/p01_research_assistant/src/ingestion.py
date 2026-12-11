from __future__ import annotations

import io
import re
from pathlib import Path
from pypdf import PdfReader


def extract_text_from_pdf(file_bytes: bytes) -> list[tuple[int, str]]:
    """Mengekstrak teks per halaman dari file PDF menggunakan pypdf."""
    pages: list[tuple[int, str]] = []
    reader = PdfReader(io.BytesIO(file_bytes))
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((page_num, text.strip()))
    return pages


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[str]:
    """Memecah teks menjadi potongan (chunks) dengan batas paragraf & overlap."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current_chunk = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""
            start = 0
            while start < len(para):
                end = start + chunk_size
                chunks.append(para[start:end].strip())
                start += chunk_size - chunk_overlap
            continue

        if len(current_chunk) + len(para) + 2 <= chunk_size:
            current_chunk = f"{current_chunk}\n\n{para}" if current_chunk else para
        else:
            chunks.append(current_chunk.strip())
            overlap_text = current_chunk[-chunk_overlap:] if chunk_overlap > 0 else ""
            current_chunk = f"{overlap_text}\n\n{para}".strip()

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


def ingest_file(
    file_bytes: bytes,
    filename: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[dict]:
    """Memproses file unggahan (.pdf, .txt, .md) menjadi daftar dictionary chunk."""
    ext = Path(filename).suffix.lower()
    pages: list[tuple[int, str]] = []

    if ext == ".pdf":
        pages = extract_text_from_pdf(file_bytes)
    elif ext in {".txt", ".md"}:
        decoded = file_bytes.decode("utf-8", errors="replace").strip()
        if decoded:
            pages = [(1, decoded)]
    else:
        raise ValueError(f"Format file tidak didukung: {ext}")

    all_chunks: list[dict] = []
    global_idx = 0

    for page_num, page_text in pages:
        raw_chunks = chunk_text(
            page_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for chunk_str in raw_chunks:
            all_chunks.append(
                {
                    "id": f"{filename}_p{page_num}_c{global_idx}",
                    "text": chunk_str,
                    "source": filename,
                    "page": page_num,
                    "chunk_index": global_idx,
                }
            )
            global_idx += 1

    return all_chunks
