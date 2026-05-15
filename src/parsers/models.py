from dataclasses import asdict, dataclass, field


@dataclass
class ParsedChunk:
    chunk_id: str
    file_path: str
    language: str
    code_type: str
    name: str
    parent: str
    code: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)
