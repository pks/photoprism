package schema

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCaptionJsonSchema(t *testing.T) {
	raw := CaptionJsonSchema()

	require.True(t, json.Valid(raw), "caption schema must be valid JSON")

	var doc map[string]any
	require.NoError(t, json.Unmarshal(raw, &doc))

	assert.Equal(t, "object", doc["type"])

	props, ok := doc["properties"].(map[string]any)
	require.True(t, ok, "caption schema must define properties")

	caption, ok := props["caption"].(map[string]any)
	require.True(t, ok, "caption schema must define a caption object")

	assert.Equal(t, "object", caption["type"])
	assert.Contains(t, caption["required"], "text")

	t.Run("SampleMatchesSchema", func(t *testing.T) {
		assert.JSONEq(t, `{"caption":{"text":""}}`, CaptionJson())
	})

	t.Run("SchemaName", func(t *testing.T) {
		assert.Equal(t, "photoprism_vision_caption_v1", JsonSchemaName(raw, ""))
		assert.Equal(t, "photoprism_vision_caption_v2", JsonSchemaName(raw, "v2"))
	})
}
