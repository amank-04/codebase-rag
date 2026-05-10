from dataclasses import asdict, dataclass, field


@dataclass
class ParsedChunk:
    file_path: str
    language: str
    code_type: str
    name: str
    parent: str
    code: str
    # ADDED: A dictionary to hold all the rich AST data
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)
