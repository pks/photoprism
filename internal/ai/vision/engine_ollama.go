package vision

import (
	"context"
	"encoding/json"
	"os"
	"regexp"
	"sort"
	"strings"
	"sync"

	"golang.org/x/text/cases"
	"golang.org/x/text/language"

	"github.com/photoprism/photoprism/internal/ai/vision/ollama"
	"github.com/photoprism/photoprism/internal/ai/vision/schema"
	"github.com/photoprism/photoprism/internal/entity"
	"github.com/photoprism/photoprism/pkg/clean"
	"github.com/photoprism/photoprism/pkg/http/scheme"
	"github.com/photoprism/photoprism/pkg/media"
)

// thinkTagRegexp matches complete <think>...</think> blocks, including newlines.
var thinkTagRegexp = regexp.MustCompile(`(?si)<think>.*?</think>`)

type ollamaDefaults struct{}

type ollamaBuilder struct{}

type ollamaParser struct{}

func init() {
	RegisterEngine(ApiFormatOllama, Engine{
		Builder:  ollamaBuilder{},
		Parser:   ollamaParser{},
		Defaults: ollamaDefaults{},
	})

	registerOllamaEngineDefaults()
	Config = NewConfig()
}

// registerOllamaEngineDefaults registers the Ollama engine alias with the default model from OLLAMA_MODEL,
// or the cloud preset when OLLAMA_BASE_URL is the cloud host. The endpoint always comes from OLLAMA_BASE_URL,
// so the hosted service is never used without an explicit base URL.
func registerOllamaEngineDefaults() {
	ensureEnv()

	defaultModel := ollama.DefaultModel

	// Use the model set in the environment, or a different default model for the Ollama cloud service.
	if envDefault := envModelTagged(ollama.ModelEnv); envDefault != "" {
		defaultModel = envDefault
	} else if baseUrl := os.Getenv(ollama.BaseUrlEnv); baseUrl == ollama.CloudBaseUrl {
		defaultModel = ollama.CloudModel
	}

	// Register the human-friendly engine name so configuration can simply use
	// `Engine: "ollama"` and inherit adapter defaults.
	RegisterEngineAlias(ollama.EngineName, EngineInfo{
		Uri:               ollama.DefaultUri,
		RequestFormat:     ApiFormatOllama,
		ResponseFormat:    ApiFormatOllama,
		FileScheme:        scheme.Base64,
		DefaultModel:      defaultModel,
		DefaultResolution: ollama.DefaultResolution,
		DefaultKey:        ollama.APIKeyPlaceholder,
		DefaultThink:      ollama.DefaultThink,
		DefaultNormalize:  NormalizeWord,
	})

	// Keep the default caption model config aligned with the defaults.
	CaptionModel.ApplyEngineDefaults()
}

// SystemPrompt returns the Ollama system prompt for the specified model type.
func (ollamaDefaults) SystemPrompt(model *Model) string {
	if model == nil || model.Type != ModelTypeLabels {
		return ""
	}
	return ollama.LabelSystem
}

// UserPrompt returns the Ollama user prompt for the specified model type.
func (ollamaDefaults) UserPrompt(model *Model) string {
	if model == nil {
		return ""
	}

	switch model.Type {
	case ModelTypeCaption:
		return ollama.CaptionPrompt
	case ModelTypeLabels:
		if DetectNSFWLabels {
			return ollama.LabelPromptNSFW
		} else {
			return ollama.LabelPromptDefault
		}
	default:
		return ""
	}
}

// SchemaTemplate returns the Ollama JSON schema template.
func (ollamaDefaults) SchemaTemplate(model *Model) string {
	if model == nil {
		return ""
	}

	if model.Type == ModelTypeLabels {
		return ollama.SchemaLabels(model.PromptContains("nsfw"))
	}

	return ""
}

// Options returns the Ollama service request options.
func (ollamaDefaults) Options(model *Model) *ModelOptions {
	if model == nil {
		return nil
	}

	switch model.Type {
	case ModelTypeLabels:
		return &ModelOptions{
			Temperature: DefaultTemperature,
			TopP:        0.9,
			Stop:        []string{"\n\n"},
		}
	case ModelTypeCaption:
		return &ModelOptions{
			Temperature: DefaultTemperature,
		}
	default:
		return nil
	}
}

// Build builds the Ollama service request.
func (ollamaBuilder) Build(ctx context.Context, model *Model, files Files, mediaSrc media.Src) (*ApiRequest, error) {
	if model == nil {
		return nil, ErrInvalidModel
	}

	req, err := NewApiRequest(model.EndpointRequestFormat(), files, model.EndpointFileScheme(), mediaSrc)
	if err != nil {
		return nil, err
	}

	req.ResponseFormat = model.EndpointResponseFormat()

	if format := model.GetFormat(); format != "" {
		req.Format = format
	}

	if model.Service.RequestFormat == ApiFormatOllama {
		req.Model, _, _ = model.GetModel()
	} else {
		_, req.Model, req.Version = model.GetModel()
	}

	// Attach a JSON Schema for constrained generation only when StructuredOutput is
	// explicitly enabled — not every model supports it. Ollama expects the schema as an
	// object in the "format" field; ApiRequest.JSON() handles the serialisation.
	if opts := model.GetOptions(); opts != nil && opts.StructuredOutput {
		if raw := structuredSchema(model); len(raw) > 0 {
			if json.Valid(raw) {
				req.Schema = raw
			} else {
				log.Warnf("vision: %s (invalid structured output schema)", clean.Log(model.Name))
			}
		}
	}

	return req, nil
}

// structuredSchema returns the JSON Schema used for constrained generation, or nil for
// model types without a schema.
func structuredSchema(model *Model) json.RawMessage {
	if custom := strings.TrimSpace(model.SchemaTemplate()); isJsonSchema(custom) {
		return json.RawMessage(custom)
	}

	switch model.Type {
	case ModelTypeLabels:
		return schema.LabelsJsonSchema(model.PromptContains("nsfw"))
	case ModelTypeCaption:
		return schema.CaptionJsonSchema()
	default:
		return nil
	}
}

// isJsonSchema reports whether raw JSON is a JSON Schema rather than a sample payload, so a
// model-level Schema from vision.yml is not mistaken for an example document.
func isJsonSchema(raw string) bool {
	if raw == "" || !json.Valid([]byte(raw)) {
		return false
	}

	var obj map[string]any
	if err := json.Unmarshal([]byte(raw), &obj); err != nil {
		return false
	}

	_, hasType := obj["type"]
	_, hasProperties := obj["properties"]

	return hasType || hasProperties
}

// ollamaInvalidLabels holds the models whose invalid labels were logged until labels parse again.
var ollamaInvalidLabels sync.Map

// captionTextFromJSON extracts caption text from a structured JSON payload, preferring a caption,
// text, or description field and falling back to the remaining string values as "name: text".
func captionTextFromJSON(raw string) string {
	cleaned := clean.JSON(raw)
	if cleaned == "" || !strings.HasPrefix(cleaned, "{") {
		return ""
	}

	var payload map[string]any
	if err := json.Unmarshal([]byte(cleaned), &payload); err != nil {
		return ""
	}

	for _, key := range []string{"caption", "text", "description"} {
		if text := jsonStringValue(payload[key]); text != "" {
			return text
		}
	}

	keys := make([]string, 0, len(payload))
	for key := range payload {
		keys = append(keys, key)
	}
	sort.Strings(keys)

	parts := make([]string, 0, len(keys))
	for _, key := range keys {
		if text := jsonStringValue(payload[key]); text != "" {
			parts = append(parts, captionLabel(key)+": "+text)
		}
	}

	sort.Strings(parts)

	return strings.Join(parts, "\n")
}

// captionLabel turns a structured payload key into a readable label, so bilingual captions
// render as "English: …" and "German: …" instead of the raw JSON key.
func captionLabel(key string) string {
	return cases.Title(language.English).String(strings.TrimSpace(key))
}

// jsonStringValue returns the text of a JSON value, unwrapping nested caption objects.
func jsonStringValue(value any) string {
	switch v := value.(type) {
	case string:
		return strings.TrimSpace(v)
	case map[string]any:
		if text, ok := v["text"].(string); ok {
			return strings.TrimSpace(text)
		}
		return ""
	default:
		return ""
	}
}

// Parse processes the Ollama service response.
func (ollamaParser) Parse(ctx context.Context, req *ApiRequest, raw []byte, status int) (*ApiResponse, error) {
	// Return an error for a failed request, as its response text is not a result.
	if err := serviceStatusError(req.engineName(ollama.EngineName), ApiFormatOllama, req.Model, status); err != nil {
		return nil, err
	}

	ollamaResp, err := decodeOllamaResponse(raw)

	if err != nil {
		return nil, err
	}

	response := &ApiResponse{
		Id:    req.GetId(),
		Code:  status,
		Model: &Model{Name: ollamaResp.Model},
		Result: ApiResult{
			Labels:  convertOllamaLabels(ollamaResp.Result.Labels),
			Caption: convertOllamaCaption(ollamaResp.Result.Caption),
		},
	}

	parsedLabels := len(response.Result.Labels) > 0

	// Strip <think>...</think> blocks that some models (e.g. DeepSeek-R1) emit
	// inline in the Response field so reasoning tokens do not end up in captions.
	fallbackResponse := stripReasoningBlock(strings.TrimSpace(ollamaResp.Response))

	// Qwen3-VL models stream their JSON labels payload in the Thinking field.
	// Use it only for the JSON parse path; never as a plain-text caption so that
	// raw reasoning content from thinking models (gemma4, qwen3.5, etc.) cannot
	// leak into captions when the Response field is empty.
	fallbackThinking := stripReasoningBlock(strings.TrimSpace(ollamaResp.Thinking))

	fallbackJSON := fallbackResponse
	if fallbackJSON == "" {
		fallbackJSON = fallbackThinking
	}

	fallbackCaption := fallbackResponse

	if !parsedLabels && fallbackJSON != "" && (req.Format == FormatJSON || strings.HasPrefix(fallbackJSON, "{")) {
		if labels, parseErr := parseOllamaLabels(fallbackJSON); parseErr != nil {
			if _, warned := ollamaInvalidLabels.LoadOrStore(req.Model, struct{}{}); !warned {
				log.Warnf("vision: ollama returned invalid labels for model %s", clean.Log(req.Model))
			}
			log.Debugf("vision: %q (parse ollama labels)", parseErr.Error())
		} else if len(labels) > 0 {
			response.Result.Labels = append(response.Result.Labels, labels...)
			parsedLabels = true
		}
	}

	if parsedLabels {
		ollamaInvalidLabels.Delete(req.Model)
		normalize := req.GetNormalize()
		filtered := response.Result.Labels[:0]
		for i := range response.Result.Labels {
			if response.Result.Labels[i].Confidence <= 0 {
				response.Result.Labels[i].Confidence = ollama.LabelConfidenceDefault
			}

			if response.Result.Labels[i].Topicality <= 0 {
				response.Result.Labels[i].Topicality = response.Result.Labels[i].Confidence
			}

			// Apply thresholds and canonicalize the name.
			normalizeLabelResult(&response.Result.Labels[i], normalize)

			if response.Result.Labels[i].Name == "" {
				continue
			}

			if response.Result.Labels[i].Source == "" {
				response.Result.Labels[i].Source = entity.SrcOllama
			}

			filtered = append(filtered, response.Result.Labels[i])
		}
		response.Result.Labels = filtered
	} else if captionText := captionTextFromJSON(fallbackCaption); captionText != "" {
		response.Result.Caption = &CaptionResult{
			Text:   captionText,
			Source: entity.SrcOllama,
		}
	} else if strings.HasPrefix(fallbackCaption, "{") {
		// A JSON payload without any text field carries no caption; report none instead of
		// storing raw JSON, so the request retries with thinking disabled.
		log.Debugf("vision: ollama response contains no caption text")
	} else if fallbackCaption != "" {
		response.Result.Caption = &CaptionResult{
			Text:   fallbackCaption,
			Source: entity.SrcOllama,
		}
	}

	return response, nil
}

// stripReasoningBlock removes <think>... blocks from model response text, including inline and
// repeated blocks. A tag left open at the end of the response is dropped as well, since such a
// response carries no caption at all and the caller retries without thinking.
func stripReasoningBlock(s string) string {
	if !strings.Contains(strings.ToLower(s), "<think>") {
		return s
	}

	result := thinkTagRegexp.ReplaceAllString(s, "")

	if idx := strings.Index(strings.ToLower(result), "<think>"); idx >= 0 {
		result = result[:idx]
	}

	return strings.TrimSpace(result)
}

func convertOllamaLabels(payload []ollama.LabelPayload) []LabelResult {
	if len(payload) == 0 {
		return nil
	}

	labels := make([]LabelResult, len(payload))

	for i := range payload {
		labels[i] = LabelResult{
			Name:           payload[i].Name,
			Source:         payload[i].Source,
			Priority:       payload[i].Priority,
			Confidence:     payload[i].Confidence,
			Topicality:     payload[i].Topicality,
			Categories:     payload[i].Categories,
			NSFW:           payload[i].NSFW,
			NSFWConfidence: payload[i].NSFWConfidence,
		}
	}

	return labels
}

func convertOllamaCaption(payload *ollama.CaptionPayload) *CaptionResult {
	if payload == nil {
		return nil
	}

	return &CaptionResult{
		Text:       payload.Text,
		Source:     payload.Source,
		Confidence: payload.Confidence,
	}
}
