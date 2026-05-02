def normalize_lang(lang: str) -> str:
    mapping = {
        "py": "python",
        "js": "javascript",
        "ts": "typescript",
        "cpp": "cpp",
        "rs": "rust",
        "go": "go",
        "java": "java",
    }
    return mapping.get(lang, lang)


FUNCTION_TYPES = {
    "python": ["function_definition", "class_definition"],
    "javascript": ["function", "method_definition", "class_declaration"],
    "typescript": ["function", "method_definition", "class_declaration"],
    "go": ["function_declaration", "method_declaration"],
    "java": ["method_declaration", "class_declaration"],
    "cpp": ["function_definition"],
    "rust": ["function_item", "impl_item"],
    "sql": ["statement"],
}
