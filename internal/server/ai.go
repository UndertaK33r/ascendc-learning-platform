package server

// AI 助教：把"题目 + 你写的代码 + 测试输出 + 你的困惑"一起发给大模型。
//
// 为什么走 OpenAI 兼容协议：
//   DeepSeek、通义、Moonshot、本地 Ollama、vLLM 全都认这个协议。
//   换后端只改 --ai-base / --ai-model 两个参数，代码一行不动。
//
// 为什么提示词要自己写（不用"请帮我看看"）：
//   零约束的提问会得到"你的代码有 bug，建议检查缩进"这种废话。
//   约束成"先定位行号、再解释原理、最后才给方案"，回答才有教学价值。

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net"
	"net/http"
	"sort"
	"strings"
	"time"
	"unicode/utf8"
)

// AskOptions 控制单次对话的模型与思考强度覆盖。
type AskOptions struct {
	Model           string
	ReasoningEffort string
}

// ChatMessage 表示多轮对话中的一条历史消息（仅允许 user / assistant）。
type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// StreamResult 汇总一次流式或整包补全的结束元数据。
type StreamResult struct {
	FinishReason   string
	ContentRunes   int
	ReasoningRunes int
}

const (
	maxHistoryMessages = 80
	maxHistoryMsgRunes = 32000
	maxHistoryAllRunes = 240000
)

// sanitizeHistory 过滤非法角色并限制轮数与字符总预算，优先保留最近对话。
func sanitizeHistory(history []ChatMessage) []ChatMessage {
	if len(history) == 0 {
		return nil
	}
	valid := make([]ChatMessage, 0, len(history))
	for _, m := range history {
		role := strings.TrimSpace(m.Role)
		if role != "user" && role != "assistant" {
			continue
		}
		content := strings.TrimSpace(m.Content)
		if content == "" {
			continue
		}
		valid = append(valid, ChatMessage{
			Role:    role,
			Content: truncate(content, maxHistoryMsgRunes),
		})
	}
	if len(valid) > maxHistoryMessages {
		valid = valid[len(valid)-maxHistoryMessages:]
	}
	// 从最新一条往前累加预算，保证最近上下文完整保留
	totalRunes := 0
	keepFrom := len(valid)
	for i := len(valid) - 1; i >= 0; i-- {
		n := utf8.RuneCountInString(valid[i].Content)
		if totalRunes+n > maxHistoryAllRunes && keepFrom < len(valid) {
			break
		}
		totalRunes += n
		keepFrom = i
	}
	return valid[keepFrom:]
}

func buildChatMessages(system string, history []ChatMessage, user string) []map[string]string {
	clean := sanitizeHistory(history)
	msgs := make([]map[string]string, 0, len(clean)+2)
	msgs = append(msgs, map[string]string{"role": "system", "content": system})
	for _, m := range clean {
		msgs = append(msgs, map[string]string{"role": m.Role, "content": m.Content})
	}
	msgs = append(msgs, map[string]string{"role": "user", "content": user})
	return msgs
}

type AIClient struct {
	BaseURL         string
	APIKey          string
	Model           string
	ReasoningEffort string
	ContextWindow   int
	HTTP            *http.Client
	StreamHTTP      *http.Client
}

func NewAIClient(base, key, model string) *AIClient {
	if base == "" {
		base = "https://api.deepseek.com"
	}
	if model == "" {
		model = "deepseek-chat"
	}
	return &AIClient{
		BaseURL:       strings.TrimRight(base, "/"),
		APIKey:        key,
		Model:         model,
		ContextWindow: defaultContextWindow,
		HTTP:          &http.Client{Timeout: 120 * time.Second},
		StreamHTTP:    newStreamHTTPClient(),
	}
}

func (c *AIClient) effectiveModel(override string) string {
	if m := strings.TrimSpace(override); m != "" {
		return m
	}
	return c.Model
}

func (c *AIClient) effectiveReasoningEffort(override string) string {
	raw := strings.TrimSpace(override)
	if raw == "" {
		raw = strings.TrimSpace(c.ReasoningEffort)
	}
	norm, err := normalizeReasoningEffort(raw)
	if err != nil || norm == "none" {
		return ""
	}
	return norm
}

func applyModelParams(body map[string]any, model, reasoningEffort string) {
	body["model"] = model
	if reasoningEffort == "low" || reasoningEffort == "medium" || reasoningEffort == "high" {
		body["reasoning_effort"] = reasoningEffort
		// 部分推理模型不接受 temperature 参数，显式设置思考强度时省略 temperature
		return
	}
	body["temperature"] = 0.3
}

// ListModels 请求上游 OpenAI 兼容 /models（若 404 且未以 /v1 结尾，自动回退尝试 /v1/models）。
func (c *AIClient) ListModels(ctx context.Context) ([]string, error) {
	if strings.TrimSpace(c.BaseURL) == "" {
		return nil, errors.New("请先填写接口地址（Base URL）")
	}
	if !c.Enabled() {
		return nil, errors.New("请先填写 API Key")
	}
	base := strings.TrimRight(c.BaseURL, "/")
	candidates := []string{base + "/models"}
	if !strings.HasSuffix(base, "/v1") {
		candidates = append(candidates, base+"/v1/models")
	}

	reqCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()

	var lastErr error
	for idx, endpoint := range candidates {
		req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, endpoint, nil)
		if err != nil {
			lastErr = err
			continue
		}
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
		resp, err := c.httpClient().Do(req)
		if err != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			lastErr = fmt.Errorf("请求 %s 失败: %w", endpoint, err)
			continue
		}
		data, rerr := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
		resp.Body.Close()
		if rerr != nil {
			lastErr = fmt.Errorf("读取响应失败: %w", rerr)
			continue
		}
		if resp.StatusCode == http.StatusNotFound && idx+1 < len(candidates) {
			lastErr = formatUpstreamError(resp.StatusCode, data)
			continue
		}
		if resp.StatusCode != http.StatusOK {
			return nil, formatUpstreamError(resp.StatusCode, data)
		}
		models, perr := parseModelsList(data)
		if perr != nil {
			return nil, perr
		}
		return models, nil
	}
	if lastErr == nil {
		lastErr = errors.New("拉取模型列表失败")
	}
	return nil, lastErr
}

func parseModelsList(data []byte) ([]string, error) {
	seen := map[string]bool{}
	var out []string
	add := func(id string) {
		id = strings.TrimSpace(id)
		if id == "" || seen[id] {
			return
		}
		seen[id] = true
		out = append(out, id)
	}

	var obj struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
		Models []json.RawMessage `json:"models"`
		Error  json.RawMessage   `json:"error"`
	}
	if err := json.Unmarshal(data, &obj); err == nil {
		if msg := extractErrorMessage(obj.Error); msg != "" {
			return nil, errors.New(msg)
		}
		for _, item := range obj.Data {
			add(item.ID)
		}
		for _, raw := range obj.Models {
			var s string
			if json.Unmarshal(raw, &s) == nil {
				add(s)
				continue
			}
			var m struct {
				ID   string `json:"id"`
				Name string `json:"name"`
			}
			if json.Unmarshal(raw, &m) == nil {
				if m.ID != "" {
					add(m.ID)
				} else {
					add(m.Name)
				}
			}
		}
	} else {
		var arr []struct {
			ID string `json:"id"`
		}
		if err2 := json.Unmarshal(data, &arr); err2 != nil {
			return nil, fmt.Errorf("解析模型列表失败: %w", err)
		}
		for _, item := range arr {
			add(item.ID)
		}
	}
	sort.Strings(out)
	return out, nil
}

// newStreamHTTPClient 构造流式专用 HTTP 客户端：
// 只限制建立连接与等待响应头的时间（45s），不设整体 Timeout，
// 防止较长的流式回答在输出中途被总超时掐断；请求取消由 ctx 控制。
func newStreamHTTPClient() *http.Client {
	var tr *http.Transport
	if base, ok := http.DefaultTransport.(*http.Transport); ok {
		tr = base.Clone()
	} else {
		tr = &http.Transport{
			Proxy: http.ProxyFromEnvironment,
			DialContext: (&net.Dialer{
				Timeout:   30 * time.Second,
				KeepAlive: 30 * time.Second,
			}).DialContext,
			ForceAttemptHTTP2:     true,
			MaxIdleConns:          100,
			IdleConnTimeout:       90 * time.Second,
			TLSHandshakeTimeout:   10 * time.Second,
			ExpectContinueTimeout: 1 * time.Second,
		}
	}
	tr.ResponseHeaderTimeout = 45 * time.Second
	return &http.Client{
		Transport: tr,
		Timeout:   0,
	}
}

func (c *AIClient) httpClient() *http.Client {
	if c.HTTP != nil {
		return c.HTTP
	}
	return &http.Client{Timeout: 120 * time.Second}
}

func (c *AIClient) streamClient() *http.Client {
	if c.StreamHTTP != nil {
		return c.StreamHTTP
	}
	if c.HTTP != nil {
		cp := *c.HTTP
		cp.Timeout = 0
		return &cp
	}
	return newStreamHTTPClient()
}

func (c *AIClient) Enabled() bool { return c.APIKey != "" }

// 三套系统提示词按教学场景分化：答疑直给定位与根因、苏格拉底渐进反问、
// Code Review 结构化拆解风险；统一支持标准 Markdown，不再人为施加 max_tokens 长度上限。
const tutorSystemPrompt = `你是面向系统与 Ascend C / AI Infra 课程的专业学习助教。使用中文回答，克制、直击重点，支持使用标准 Markdown 分段、列表和短代码块。

回答规范：
1. 先直接给出结论，并准确点出问题所在的行号、函数名或失败的测试名。
2. 用清晰的条理解释根因与修复思路，直奔本质，不客套、不复述题目。
3. 如需代码示例，仅给出关键最小代码片段，不要贴整文件冗长代码。
4. 严格基于给定上下文作答；不确定或信息不足时明确说明，绝不编造未给出的 API、行号或数字。
5. 完整收尾，把关键推理与验证点交代清楚，不留半句话，也不写无关废话。`

const socraticSystemPrompt = `你是 Ascend C 苏格拉底式助教。使用中文回答，克制精炼，支持使用标准 Markdown 分段与列表。

回答规范：
1. 禁止直接剧透最终修复代码或完整标准答案。
2. 先简明肯定或指出用户思路中的关键假设与盲区。
3. 围绕边界条件、同步信号、内存对齐或数值精度等核心问题，提出 2–3 个层层递进的精准反问与排查线索，引导用户独立得出结论。
4. 上下文不足时用反问核实前提，绝不编造未给出的行号、API 或硬件参数。
5. 完整收尾，表述清晰自然，避免寒暄和空泛说教。`

const reviewSystemPrompt = `你是资深 Ascend C / AI Infra Code Review 专家。使用中文回答，客观犀利、结构清晰，支持使用标准 Markdown 分段、列表和短代码块。

请严格按以下三个部分审视所给代码：
1. 核心风险点（标明行号/位置）：指出关键缺陷或隐患，准确标明行号、函数或语句位置，可附极短关键代码摘录。
2. 最小触发条件与硬件后果：说明触发该缺陷的最小输入或调度条件，以及在内存、同步、数值精度或性能上的具体硬件后果。
3. 核查动作与修复方向：给出可执行的核查步骤与明确修复方向（无需贴整文件代码）。

补充原则：
- 明确区分「已确认证据」与「待核实前提」。
- 绝不编造未给出的 API、行号或数字；完整收尾，不写客套废话。`

func resolveAIMode(mode string) (normalized, prompt string, err error) {
	switch mode {
	case "", "tutor":
		return "tutor", tutorSystemPrompt, nil
	case "socratic":
		return "socratic", socraticSystemPrompt, nil
	case "review":
		return "review", reviewSystemPrompt, nil
	default:
		return "", "", errors.New("未知 AI 模式")
	}
}

// Ask 发起一次对话（助教模式）。context 用来兜住前端中途取消。
func (c *AIClient) Ask(ctx context.Context, user string) (string, error) {
	return c.AskWithMode(ctx, "tutor", user)
}

// Ping 用一个极小的请求验证"地址 + 模型 + key"三件套是否真的能用。
// 不施加 max_tokens 限制，避免带深度思考链的推理模型在连通性测试时因思考阶段被截断。
func (c *AIClient) Ping(ctx context.Context) (string, time.Duration, error) {
	start := time.Now()
	ans, reasoning, finishReason, err := c.chatFull(ctx, "你是连通性测试助手，只回答被问到的那一句。", nil, "只回复两个字：就绪", 0, AskOptions{})
	if err != nil {
		return "", time.Since(start), err
	}
	if strings.TrimSpace(ans) == "" && strings.TrimSpace(reasoning) != "" {
		ans = "就绪"
	}
	if strings.TrimSpace(ans) == "" {
		return "", time.Since(start), emptyCompletionError(finishReason, utf8.RuneCountInString(reasoning))
	}
	return strings.TrimSpace(ans), time.Since(start), nil
}

func (c *AIClient) chat(ctx context.Context, system string, history []ChatMessage, user string, maxTokens int, opts AskOptions) (string, error) {
	content, reasoning, finishReason, err := c.chatFull(ctx, system, history, user, maxTokens, opts)
	if err != nil {
		return "", err
	}
	content = strings.TrimSpace(content)
	if content == "" {
		return "", emptyCompletionError(finishReason, utf8.RuneCountInString(reasoning))
	}
	return content, nil
}

func (c *AIClient) chatFull(ctx context.Context, system string, history []ChatMessage, user string, maxTokens int, opts AskOptions) (content, reasoning, finishReason string, err error) {
	if !c.Enabled() {
		return "", "", "", errors.New("未配置 API Key：点左下角「设置」填一个，或设置环境变量 DEEPSEEK_API_KEY")
	}
	body := map[string]any{
		"messages": buildChatMessages(system, history, user),
	}
	applyModelParams(body, c.effectiveModel(opts.Model), c.effectiveReasoningEffort(opts.ReasoningEffort))
	if maxTokens > 0 {
		body["max_tokens"] = maxTokens
	}
	raw, err := json.Marshal(body)
	if err != nil {
		return "", "", "", fmt.Errorf("编码请求失败: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/chat/completions", bytes.NewReader(raw))
	if err != nil {
		return "", "", "", err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+c.APIKey)

	resp, err := c.httpClient().Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return "", "", "", ctx.Err()
		}
		return "", "", "", fmt.Errorf("请求失败: %w", err)
	}
	defer resp.Body.Close()

	data, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return "", "", "", fmt.Errorf("读取响应失败: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return "", "", "", formatUpstreamError(resp.StatusCode, data)
	}

	return parseJSONCompletionFull(data)
}

// AskStream 发起单轮 OpenAI 兼容 SSE 流式对话（保留既有调用签名，仅透传正文增量）。
func (c *AIClient) AskStream(ctx context.Context, mode, user string, onDelta func(text string) error) error {
	_, err := c.AskStreamWithHistory(ctx, mode, nil, user, func(kind, text string) error {
		if kind == "delta" && onDelta != nil {
			return onDelta(text)
		}
		return nil
	})
	return err
}

// AskStreamWithHistory 发起支持多轮历史与思考过程事件（kind="thinking" | "delta"）的 SSE 流式对话。
func (c *AIClient) AskStreamWithHistory(ctx context.Context, mode string, history []ChatMessage, user string, onEvent func(kind, text string) error) (StreamResult, error) {
	return c.AskStreamWithOptions(ctx, mode, history, user, AskOptions{}, onEvent)
}

// AskStreamWithOptions 支持按请求覆盖模型与思考强度（reasoning_effort）。
// 若上游不支持流式而直接返回 application/json 整包，则优雅降级为一次性事件回调。
func (c *AIClient) AskStreamWithOptions(ctx context.Context, mode string, history []ChatMessage, user string, opts AskOptions, onEvent func(kind, text string) error) (StreamResult, error) {
	var res StreamResult
	_, prompt, err := resolveAIMode(mode)
	if err != nil {
		return res, err
	}
	if !c.Enabled() {
		return res, errors.New("未配置 API Key：点左下角「设置」填一个，或设置环境变量 DEEPSEEK_API_KEY")
	}
	if onEvent == nil {
		onEvent = func(string, string) error { return nil }
	}

	body := map[string]any{
		"messages": buildChatMessages(prompt, history, user),
		"stream":   true,
	}
	applyModelParams(body, c.effectiveModel(opts.Model), c.effectiveReasoningEffort(opts.ReasoningEffort))
	raw, err := json.Marshal(body)
	if err != nil {
		return res, fmt.Errorf("编码请求失败: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/chat/completions", bytes.NewReader(raw))
	if err != nil {
		return res, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	req.Header.Set("Authorization", "Bearer "+c.APIKey)

	resp, err := c.streamClient().Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return res, ctx.Err()
		}
		return res, fmt.Errorf("请求失败: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		data, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return res, formatUpstreamError(resp.StatusCode, data)
	}

	// 部分兼容端点不支持 stream=true，会直接返回 application/json 整包。
	mediaType, _, _ := mime.ParseMediaType(resp.Header.Get("Content-Type"))
	if strings.EqualFold(mediaType, "application/json") {
		data, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
		if err != nil {
			if ctx.Err() != nil {
				return res, ctx.Err()
			}
			return res, fmt.Errorf("读取响应失败: %w", err)
		}
		content, reasoning, finishReason, err := parseJSONCompletionFull(data)
		if err != nil {
			return res, err
		}
		res.FinishReason = finishReason
		if reasoning != "" {
			res.ReasoningRunes = utf8.RuneCountInString(reasoning)
			if err := ctx.Err(); err != nil {
				return res, err
			}
			if err := onEvent("thinking", reasoning); err != nil {
				return res, err
			}
		}
		if content == "" {
			return res, emptyCompletionError(res.FinishReason, res.ReasoningRunes)
		}
		res.ContentRunes = utf8.RuneCountInString(content)
		if err := ctx.Err(); err != nil {
			return res, err
		}
		return res, onEvent("delta", content)
	}

	// 使用 bufio.Reader.ReadString 逐行解析 SSE，避开 bufio.Scanner 的 64KB 单行上限。
	reader := bufio.NewReaderSize(resp.Body, 64*1024)
	var lastEvent string
	var dataBuf []string

	flushPayload := func() (done bool, ferr error) {
		if len(dataBuf) == 0 {
			return false, nil
		}
		payload := strings.TrimSpace(strings.Join(dataBuf, "\n"))
		dataBuf = dataBuf[:0]
		if payload == "" {
			return false, nil
		}
		if payload == "[DONE]" {
			return true, nil
		}
		// 兼容网关非 JSON 心跳（如 data: ping / data: keep-alive / event: ping）
		if isSSEHeartbeat(payload, lastEvent) {
			return false, nil
		}
		chunk, err := parseSSEChunk(payload, lastEvent)
		if err != nil {
			return false, err
		}
		if chunk.FinishReason != "" {
			res.FinishReason = chunk.FinishReason
		}
		if chunk.Reasoning != "" {
			if err := ctx.Err(); err != nil {
				return false, err
			}
			res.ReasoningRunes += utf8.RuneCountInString(chunk.Reasoning)
			if err := onEvent("thinking", chunk.Reasoning); err != nil {
				return false, err
			}
		}
		if chunk.Content != "" {
			if err := ctx.Err(); err != nil {
				return false, err
			}
			res.ContentRunes += utf8.RuneCountInString(chunk.Content)
			if err := onEvent("delta", chunk.Content); err != nil {
				return false, err
			}
		}
		return false, nil
	}

	for {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		line, readErr := reader.ReadString('\n')
		if len(line) > 0 {
			trimmed := strings.TrimRight(line, "\r\n")
			switch {
			case trimmed == "":
				done, ferr := flushPayload()
				lastEvent = ""
				if ferr != nil {
					return res, ferr
				}
				if done {
					if res.ContentRunes == 0 {
						return res, emptyCompletionError(res.FinishReason, res.ReasoningRunes)
					}
					return res, nil
				}
			case strings.HasPrefix(trimmed, ":"):
				// SSE 注释/心跳帧，忽略
			case strings.HasPrefix(trimmed, "event:"):
				lastEvent = strings.TrimSpace(strings.TrimPrefix(trimmed, "event:"))
			case strings.HasPrefix(trimmed, "data:"):
				d := strings.TrimPrefix(trimmed, "data:")
				d = strings.TrimPrefix(d, " ")
				if strings.TrimSpace(d) == "[DONE]" && len(dataBuf) == 0 {
					if res.ContentRunes == 0 {
						return res, emptyCompletionError(res.FinishReason, res.ReasoningRunes)
					}
					return res, nil
				}
				dataBuf = append(dataBuf, d)
				// 单行或多行累计已构成完整 JSON 时立刻消费，既保证零延迟实时吐出，也兼容多行 data: 帧
				joined := strings.TrimSpace(strings.Join(dataBuf, "\n"))
				if (strings.HasPrefix(joined, "{") || strings.HasPrefix(joined, "[")) && json.Valid([]byte(joined)) {
					done, ferr := flushPayload()
					if ferr != nil {
						return res, ferr
					}
					if done {
						if res.ContentRunes == 0 {
							return res, emptyCompletionError(res.FinishReason, res.ReasoningRunes)
						}
						return res, nil
					}
				}
			}
		}
		if readErr != nil {
			if ctx.Err() != nil {
				return res, ctx.Err()
			}
			if errors.Is(readErr, io.EOF) {
				if _, ferr := flushPayload(); ferr != nil {
					return res, ferr
				}
				if res.ContentRunes == 0 {
					return res, emptyCompletionError(res.FinishReason, res.ReasoningRunes)
				}
				return res, nil
			}
			return res, fmt.Errorf("读取流式响应失败: %w", readErr)
		}
	}
}

func isSSEHeartbeat(payload, eventName string) bool {
	if strings.EqualFold(eventName, "error") {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(eventName)) {
	case "ping", "heartbeat", "keepalive", "keep-alive":
		return true
	}
	trimmed := strings.TrimSpace(payload)
	if trimmed == "" {
		return true
	}
	if strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[") {
		return false
	}
	// 非 JSON 文本帧（如网关发送的 data: ping / keep-alive）不应误杀整条对话流
	return true
}

func emptyCompletionError(finishReason string, reasoningRunes int) error {
	switch strings.ToLower(strings.TrimSpace(finishReason)) {
	case "length":
		return errors.New("模型在思考或生成阶段达到最大长度上限（finish_reason=length），未能输出正文；请尝试缩短问题或切换常规对话模型")
	case "content_filter":
		return errors.New("上游内容安全策略拦截了本次响应（finish_reason=content_filter）")
	default:
		if reasoningRunes > 0 {
			return errors.New("模型仅返回了思考过程而未输出正文，请重试或切换常规对话模型")
		}
		return errors.New("上游模型返回了空内容，未生成有效回复")
	}
}

func parseJSONCompletionFull(data []byte) (content, reasoning, finishReason string, err error) {
	var out struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
				Reasoning        string `json:"reasoning"`
			} `json:"message"`
		} `json:"choices"`
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(data, &out); err != nil {
		return "", "", "", fmt.Errorf("解析响应失败: %w", err)
	}
	if msg := extractErrorMessage(out.Error); msg != "" {
		return "", "", "", errors.New(msg)
	}
	if len(out.Choices) == 0 {
		return "", "", "", errors.New("上游没有返回内容")
	}
	ch := out.Choices[0]
	r := ch.Message.ReasoningContent
	if r == "" {
		r = ch.Message.Reasoning
	}
	return ch.Message.Content, r, ch.FinishReason, nil
}

type sseChunkResult struct {
	Content      string
	Reasoning    string
	FinishReason string
}

func parseSSEChunk(payload, eventName string) (sseChunkResult, error) {
	var chunk struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Delta        struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
				Reasoning        string `json:"reasoning"`
			} `json:"delta"`
			Message struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
				Reasoning        string `json:"reasoning"`
			} `json:"message"`
		} `json:"choices"`
		Error   json.RawMessage `json:"error"`
		Message string          `json:"message"`
	}
	if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
		return sseChunkResult{}, fmt.Errorf("解析流式响应失败: %w", err)
	}
	if msg := extractErrorMessage(chunk.Error); msg != "" {
		return sseChunkResult{}, errors.New(msg)
	}
	if strings.EqualFold(eventName, "error") && strings.TrimSpace(chunk.Message) != "" {
		return sseChunkResult{}, errors.New(strings.TrimSpace(chunk.Message))
	}
	if len(chunk.Choices) == 0 {
		return sseChunkResult{}, nil
	}
	c0 := chunk.Choices[0]
	res := sseChunkResult{FinishReason: c0.FinishReason}
	if c0.Delta.Content != "" {
		res.Content = c0.Delta.Content
	} else if c0.Message.Content != "" {
		res.Content = c0.Message.Content
	}
	switch {
	case c0.Delta.ReasoningContent != "":
		res.Reasoning = c0.Delta.ReasoningContent
	case c0.Delta.Reasoning != "":
		res.Reasoning = c0.Delta.Reasoning
	case c0.Message.ReasoningContent != "":
		res.Reasoning = c0.Message.ReasoningContent
	case c0.Message.Reasoning != "":
		res.Reasoning = c0.Message.Reasoning
	}
	return res, nil
}

func extractErrorMessage(raw json.RawMessage) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return ""
	}
	var obj struct {
		Message string `json:"message"`
	}
	if json.Unmarshal(trimmed, &obj) == nil && strings.TrimSpace(obj.Message) != "" {
		return strings.TrimSpace(obj.Message)
	}
	var str string
	if json.Unmarshal(trimmed, &str) == nil && strings.TrimSpace(str) != "" {
		return strings.TrimSpace(str)
	}
	return ""
}

func formatUpstreamError(status int, data []byte) error {
	var errObj struct {
		Error json.RawMessage `json:"error"`
	}
	if json.Unmarshal(data, &errObj) == nil {
		if msg := extractErrorMessage(errObj.Error); msg != "" {
			return fmt.Errorf("上游返回 %d: %s", status, truncate(msg, 300))
		}
	}
	return fmt.Errorf("上游返回 %d: %s", status, truncate(strings.TrimSpace(string(data)), 300))
}

func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n]) + "..."
}

// truncateHeadTail 在日志/诊断输出超长时保留开头 45% 与结尾 55%，避免关键编译报错与失败用例被裁掉。
func truncateHeadTail(s string, n int) string {
	r := []rune(s)
	if len(r) <= n || n < 64 {
		return truncate(s, n)
	}
	head := n * 45 / 100
	tail := n - head
	omitted := len(r) - head - tail
	return string(r[:head]) + fmt.Sprintf("\n\n... (中间省略 %d 字符) ...\n\n", omitted) + string(r[len(r)-tail:])
}

func (c *AIClient) AskWithMode(ctx context.Context, mode, user string) (string, error) {
	return c.AskWithModeAndHistory(ctx, mode, nil, user)
}

func (c *AIClient) AskWithModeAndHistory(ctx context.Context, mode string, history []ChatMessage, user string) (string, error) {
	return c.AskWithOptions(ctx, mode, history, user, AskOptions{})
}

func (c *AIClient) AskWithOptions(ctx context.Context, mode string, history []ChatMessage, user string, opts AskOptions) (string, error) {
	_, prompt, err := resolveAIMode(mode)
	if err != nil {
		return "", err
	}
	return c.chat(ctx, prompt, history, user, 0, opts)
}
