; TOML: keys and tables.
(pair
  (bare_key) @name.definition.key) @definition.key

(pair
  (quoted_key) @name.definition.key) @definition.key

(pair
  (dotted_key) @name.definition.key) @definition.key

(table
  (bare_key) @name.definition.table) @definition.table

(table
  (dotted_key) @name.definition.table) @definition.table

(table_array_element
  (bare_key) @name.definition.table) @definition.table

(table_array_element
  (dotted_key) @name.definition.table) @definition.table
