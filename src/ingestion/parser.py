from dataclasses import dataclass
from llama_index.core.node_parser.text.code import CodeSplitter
from core.config import Config

@dataclass
class Chunk:
    chunk_id: str
    code: str
    file_path: str
    function_name: str
    start_line: int
    end_line: int

def code_parser(code: str, lang: str):
    config = Config()

    splitter = CodeSplitter(
            language=lang,
            count_mode="token",
            max_tokens=config.chunk_size,
            chunk_lines=config.chunk_lines,
            chunk_lines_overlap=config.lines_overlap
        )

    parsed_code = splitter.split_text(code)

    return parsed_code
