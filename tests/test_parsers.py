"""Unit tests for AST parsers and overlapping text-chunk fallback."""

from unittest.mock import patch

from src.config import settings
from src.parsers.parser import GlobalParser
from src.parsers.python.parser import PythonParser
from src.parsers.typescript.parser import TypeScriptParser


class TestPythonParser:
    def setup_method(self):
        self.parser = PythonParser()

    def test_extracts_function(self):
        code = "def greet(name: str) -> str:\n    return f'Hello, {name}'"
        entities = self.parser.parse(code, "test.py")
        assert "greet" in [e.name for e in entities]

    def test_extracts_class_and_method(self):
        code = "class Repo:\n    def find_by_id(self, id: int):\n        return None\n"
        entities = self.parser.parse(code, "repo.py")
        names = [e.name for e in entities]
        assert "Repo" in names
        assert "find_by_id" in names

    def test_empty_file_returns_empty(self):
        assert self.parser.parse("", "empty.py") == []

    def test_extracts_decorator(self):
        code = "@property\ndef name(self):\n    return self._name"
        entities = self.parser.parse(code, "model.py")
        assert any(e.name == "name" for e in entities)

    def test_no_nested_functions(self):
        code = "def outer():\n    def inner():\n        pass\n    return inner\n"
        names = [e.name for e in self.parser.parse(code, "nested.py")]
        assert "outer" in names
        assert "inner" not in names


class TestTypeScriptParser:
    def setup_method(self):
        self.parser = TypeScriptParser()

    def test_extracts_class_interface_arrow(self):
        code = (
            "class UserService { constructor() {} }\n"
            "interface IUser { id: number; }\n"
            "const fetchUser = async (id: number) => { return null; };"
        )
        names = [e.name for e in self.parser.parse(code, "user.ts")]
        assert {"UserService", "IUser", "fetchUser"}.issubset(set(names))

    def test_empty_file(self):
        assert self.parser.parse("", "empty.ts") == []

    def test_arrow_const_is_not_duplicated_as_variable(self):
        code = "const fetchUser = async (id: number) => { return null; };"
        entities = self.parser.parse(code, "user.ts")
        fetch_chunks = [e for e in entities if e.name == "fetchUser"]
        assert len(fetch_chunks) == 1
        assert fetch_chunks[0].code_type == "ArrowFunction"


class TestGlobalParserFallback:
    def setup_method(self):
        self.gp = GlobalParser()

    def test_raw_file_splits_into_multiple_overlapping_chunks(self):
        content = "\n".join(f"line_{i}: some configuration value here" for i in range(60))
        with patch.object(settings, "chunk_size", 200), patch.object(settings, "chunk_overlap", 40):
            chunks = self.gp.parse_file("config.yaml", content)
        assert len(chunks) > 1
        assert all(c.code_type == "raw_text" for c in chunks)
        assert len({c.chunk_id for c in chunks}) == len(chunks)

    def test_ast_empty_falls_back_to_text_chunking(self):
        # Top-level call with no def/class/assignment yields 0 AST entities
        content = "print('hello')\nprint('world')\n"
        chunks = self.gp.parse_file("script.py", content)
        assert len(chunks) == 1
        assert chunks[0].code_type == "text_fallback"
        assert "hello" in chunks[0].code

    def test_ast_error_falls_back_to_text_chunking(self):
        with patch.object(self.gp.py_parser, "parse", side_effect=RuntimeError("boom")):
            chunks = self.gp.parse_file("broken.py", "def ok():\n    pass\n")
        assert len(chunks) == 1
        assert chunks[0].code_type == "text_fallback"
