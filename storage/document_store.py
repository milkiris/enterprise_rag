from api.models.schemas import EmbeddedChunk

class DocumentStore:
    def __init__(self):
        self.chunks: list[EmbeddedChunk] = []

    def add(self, chunks: list[EmbeddedChunk]):
        self.chunks.extend(chunks)

    def get_all(self) -> list[EmbeddedChunk]:
        return self.chunks

    def clear(self):
        self.chunks.clear()