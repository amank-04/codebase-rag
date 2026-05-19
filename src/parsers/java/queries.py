ENTITY_QUERY = """
(class_declaration name: (identifier) @class.name) @class.def
(interface_declaration name: (identifier) @interface.name) @interface.def
(enum_declaration name: (identifier) @enum.name) @enum.def
(record_declaration name: (identifier) @record.name) @record.def

(method_declaration name: (identifier) @method.name) @method.def
(constructor_declaration name: (identifier) @constructor.name) @constructor.def

;; Global/Class fields
(field_declaration declarator: (variable_declarator name: (identifier) @field.name)) @field.def
"""
