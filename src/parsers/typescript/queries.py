ENTITY_QUERY = """
(class_declaration name: (type_identifier) @class.name) @class.def
(function_declaration name: (identifier) @function.name) @function.def
(method_definition name: (property_identifier) @method.name) @method.def
(interface_declaration name: (type_identifier) @interface.name) @interface.def
(type_alias_declaration name: (type_identifier) @typealias.name) @typealias.def
(enum_declaration name: (identifier) @enum.name) @enum.def

(public_field_definition name: [(property_identifier) (private_property_identifier)] @field.name) @field.def
(property_signature name: [(property_identifier) (private_property_identifier)] @field.name) @field.def

(variable_declarator name: (identifier) @arrow.name value: (arrow_function)) @arrow.def

;; Top-level variables / Lexical Declarations (const, let)
(lexical_declaration
  (variable_declarator name: (identifier) @variable.name)) @variable.def

;; Control Flow Blocks
(switch_statement) @switch.def
(for_in_statement) @forin.def
(for_statement) @for.def
(while_statement) @while.def
(do_statement) @do.def
(try_statement) @try.def
"""

IMPORT_QUERY = """
(import_statement source: (string) @import.source) @import.def
"""

DECORATOR_QUERY = """
(decorator [
    (identifier) @decorator.name
    (call_expression function: (identifier) @decorator.name)
])
"""


JSX_QUERY = """
[(jsx_element) (jsx_self_closing_element) (jsx_fragment)] @jsx
"""
