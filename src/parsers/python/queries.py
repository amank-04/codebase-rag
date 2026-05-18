ENTITY_QUERY = """
;; Class definitions
(class_definition name: (identifier) @class.name) @class.def

;; Standard and Async Function/Method definitions
(function_definition name: (identifier) @function.name) @function.def

;; Decorated definitions (captures the decorators along with the class/function)
(decorated_definition) @decorated.def

;; Global assignments / constants (for smaller granular chunks)
(assignment left: (identifier) @variable.name) @variable.def
"""

DOCSTRING_QUERY = """
;; Python docstrings are typically the first expression inside a block containing a string
(expression_statement (string) @docstring)
"""
