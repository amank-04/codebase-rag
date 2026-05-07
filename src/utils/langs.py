def normalize_lang(lang: str) -> str:
    mapping = {
        "py": "python",
        "js": "javascript",
        "jsx": "javascript",
        "ts": "typescript",
        "tsx": "typescript",
        "cpp": "cpp",
        "rs": "rust",
        "go": "go",
        "java": "java",
        "php": "php",
        "cs": "csharp",
    }
    return mapping.get(lang, lang)


RAG_BLOCKS: dict[str, dict[str, list[str]]] = {
    "python": {
        "top_level": [
            "function_definition",
            "async_function_definition",
            "class_definition",
        ],
        "methods": [
            "function_definition",  # inside class
        ],
        "support": [
            "import_statement",
            "import_from_statement",
        ],
    },
    "javascript": {
        "top_level": [
            "function_declaration",
            "class_declaration",
        ],
        "methods": [
            "method_definition",
        ],
        "support": [
            "import_statement",
        ],
        "expressions": [
            "arrow_function",  # only if assigned to variable
        ],
    },
    "typescript": {
        "top_level": [
            "function_declaration",
            "class_declaration",
            "interface_declaration",
            "type_alias_declaration",
            "enum_declaration",
            "lexical_declaration",
            "export_statement",
        ],
        "methods": [
            "method_definition",
        ],
        "support": [
            "import_statement",
            "decorator",
        ],
        "expressions": [
            "arrow_function",
            "variable_declarator",
        ],
    },
    "go": {
        "top_level": [
            "function_declaration",
            "method_declaration",
            "type_declaration",
        ],
        "support": [
            "import_declaration",
        ],
    },
    "rust": {
        "top_level": [
            "function_item",
            "struct_item",
            "impl_item",
            "trait_item",
        ],
        "methods": [
            "function_item",  # inside impl
        ],
        "support": [
            "use_declaration",
        ],
    },
    "java": {
        "top_level": [
            "class_declaration",
            "interface_declaration",
        ],
        "methods": [
            "method_declaration",
            "constructor_declaration",
        ],
        "support": [
            "import_declaration",
        ],
    },
    "cpp": {
        "top_level": [
            "function_definition",
            "class_specifier",
            "struct_specifier",
        ],
        "support": [
            "preproc_include",
        ],
    },
}

BLOCK_TYPE_MAP = {
    "function_definition": "function",
    "async_function_definition": "function",
    "class_definition": "class",
    "method_definition": "method",
}
