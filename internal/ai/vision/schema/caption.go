package schema

import (
	"encoding/json"
)

// CaptionJsonSchemaDefault is the JSON Schema constraining caption responses of engines
// that support structured output, such as Ollama with a schema in the format field.
const CaptionJsonSchemaDefault = `{
  "type": "object",
  "properties": {
    "caption": {
      "type": "object",
      "properties": {
        "text": {
          "type": "string",
          "minLength": 1
        },
        "confidence": {
          "type": "number",
          "minimum": 0,
          "maximum": 1
        }
      },
      "required": ["text"],
      "additionalProperties": false
    }
  },
  "required": ["caption"],
  "additionalProperties": false
}`

// CaptionJsonDefault is a literal caption sample that prompt-only models can mirror.
const CaptionJsonDefault = "{\n  \"caption\": {\n    \"text\": \"\"\n  }\n}"

// CaptionJsonSchema returns the canonical caption JSON Schema for structured output.
//
// Related documentation and references:
// - https://json-schema.org/learn/miscellaneous-examples
// - https://docs.ollama.com/structured-output
func CaptionJsonSchema() json.RawMessage {
	return json.RawMessage(CaptionJsonSchemaDefault)
}

// CaptionJson returns the caption sample string for models that follow prompt
// instructions instead of consuming a JSON Schema.
func CaptionJson() string {
	return CaptionJsonDefault
}
