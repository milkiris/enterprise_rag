import uuid

from api.models.schemas import Chunk

def chunk_text(text: str, chunk_size: int = 100):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size])

    return chunks

def pages_to_chunks(document_id: str, filename: str, pages: list[tuple[int, str]]) -> list[Chunk]:
    chunks = []
    for page_number, text in pages:
        page_chunks = chunk_text(text)
        for chunk_text_value in page_chunks:
            chunks.append(
                Chunk(
                    chunk_id = str(uuid.uuid4()),
                    document_id = document_id,
                    text = chunk_text_value,
                    page = page_number,
                    filename = filename,
                )
            )

    return chunks

