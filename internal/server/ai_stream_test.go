package server

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"
)

type sseFrame struct {
	Event string
	Data  string
}

func parseSSEFrames(t *testing.T, r io.Reader) []sseFrame {
	t.Helper()
	br := bufio.NewReader(r)
	var frames []sseFrame
	var cur sseFrame
	for {
		line, err := br.ReadString('\n')
		if len(line) > 0 {
			trimmed := strings.TrimRight(line, "\r\n")
			switch {
			case trimmed == "":
				if cur.Event != "" || cur.Data != "" {
					frames = append(frames, cur)
					cur = sseFrame{}
				}
			case strings.HasPrefix(trimmed, "event:"):
				cur.Event = strings.TrimSpace(strings.TrimPrefix(trimmed, "event:"))
			case strings.HasPrefix(trimmed, "data:"):
				d := strings.TrimPrefix(trimmed, "data:")
				d = strings.TrimPrefix(d, " ")
				if cur.Data != "" {
					cur.Data += "\n"
				}
				cur.Data += d
			}
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				if cur.Event != "" || cur.Data != "" {
					frames = append(frames, cur)
				}
				return frames
			}
			t.Fatalf("read SSE stream failed: %v", err)
		}
	}
}

func TestAIClientStreamHTTPConfig(t *testing.T) {
	cli := NewAIClient("https://example.com/", "sk-test", "deepseek-chat")
	if cli.StreamHTTP == nil {
		t.Fatalf("expected StreamHTTP to be initialized")
	}
	if cli.StreamHTTP.Timeout != 0 {
		t.Fatalf("StreamHTTP.Timeout = %v, want 0 (unbounded stream duration)", cli.StreamHTTP.Timeout)
	}
	tr, ok := cli.StreamHTTP.Transport.(*http.Transport)
	if !ok {
		t.Fatalf("StreamHTTP.Transport type = %T, want *http.Transport", cli.StreamHTTP.Transport)
	}
	if tr.ResponseHeaderTimeout != 45*time.Second {
		t.Fatalf("ResponseHeaderTimeout = %v, want 45s", tr.ResponseHeaderTimeout)
	}
}

func TestAskStreamIncrementalUTF8MarkdownAndNoTruncation(t *testing.T) {
	chunks := []string{
		"## 1. 结论与定位\n\n问题出在 `kernel.asc` 第 42 行的 `CopyIn` 与 `Compute` 之间，缺少 `MTE2 -> V` 同步屏障导致向量计算读取到了尚未搬运完成的 Unified Buffer 旧数据。\n\n",
		"## 2. 根因分析\n\n- 异步搬运指令 `DataCopy` 投递到 MTE2 流水线后立即返回，CPU/Scalar 侧继续向 Vector 流水线发射算术指令。\n",
		"- 当数据块长度达到 1024 个 half 元素且开启双缓冲切换时，若未通过 `TQue` 的 `EnQue/DeQue` 或显式 `SetFlag/WaitFlag` 建立依赖，第二拍就会覆盖第一拍尚未消费的 UB 区域。\n",
		"- 额外需要注意 32B 地址对齐要求：当尾部 `tileLength` 不是 16 个 half（32 字节）的整数倍时，必须向上对齐分配缓冲并在归约时做有效长度掩码。\n\n",
		"## 3. 最小修复示例\n\n```cpp\n// 搬运完成后显式入队，触发 MTE2 -> V 依赖\nDataCopy(inLocal, xGm[offset], tileLen);\ninQueueX.EnQue(inLocal);\nauto ready = inQueueX.DeQue<half>();\nAdd(outLocal, ready, yLocal, tileLen);\n```\n\n",
		"## 4. 验证建议\n\n1. 先用非 32B 对齐的尾块输入（例如 `N = 257`）跑单核功能校验，确认误差 `max_abs_err <= 1e-3`。\n",
		"2. 再将迭代次数放大到 64 轮并开启竞态检测，观察时序图中的 `MTE2` 与 `VECTOR` 是否形成稳定流水重叠而非数据冒险。这样即可彻底定位并验证修复是否生效。",
	}
	wantFull := strings.Join(chunks, "")
	if utf8.RuneCountInString(wantFull) <= 600 {
		t.Fatalf("test fixture must exceed 600 runes, got %d", utf8.RuneCountInString(wantFull))
	}

	var (
		mu          sync.Mutex
		capturedReq map[string]any
	)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer sk-stream-key" {
			t.Errorf("unexpected auth header: %q", got)
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode upstream request failed: %v", err)
			http.Error(w, "bad request", 400)
			return
		}
		mu.Lock()
		capturedReq = body
		mu.Unlock()

		w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)

		// 发送心跳注释与 reasoning_content（应当被忽略，不得混入正文）
		fmt.Fprint(w, ": keep-alive\n\n")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"内部思考不应泄漏\"}}]}\n\n")
		flusher.Flush()

		for _, part := range chunks {
			frame, _ := json.Marshal(map[string]any{
				"choices": []map[string]any{
					{"delta": map[string]any{"content": part}},
				},
			})
			fmt.Fprintf(w, "data: %s\n\n", frame)
			flusher.Flush()
		}
		// 模拟带空 choices 的 usage 尾帧 + [DONE]
		fmt.Fprint(w, "data: {\"choices\":[],\"usage\":{\"total_tokens\":900}}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer upstream.Close()

	cli := NewAIClient(upstream.URL, "sk-stream-key", "deepseek-chat")
	var gotChunks []string
	err := cli.AskStream(context.Background(), "review", "请审查这段 Ascend C 核函数", func(text string) error {
		gotChunks = append(gotChunks, text)
		return nil
	})
	if err != nil {
		t.Fatalf("AskStream returned error: %v", err)
	}

	if len(gotChunks) != len(chunks) {
		t.Fatalf("received %d chunks, want %d", len(gotChunks), len(chunks))
	}
	gotFull := strings.Join(gotChunks, "")
	if gotFull != wantFull {
		t.Fatalf("assembled stream text mismatch:\ngot (%d runes): %q\nwant (%d runes): %q",
			utf8.RuneCountInString(gotFull), gotFull, utf8.RuneCountInString(wantFull), wantFull)
	}
	if strings.Contains(gotFull, "内部思考不应泄漏") {
		t.Fatalf("reasoning_content leaked into streamed output")
	}

	mu.Lock()
	defer mu.Unlock()
	if streamVal, ok := capturedReq["stream"].(bool); !ok || !streamVal {
		t.Fatalf("expected stream=true in upstream payload, got %#v", capturedReq["stream"])
	}
	if _, hasMaxTok := capturedReq["max_tokens"]; hasMaxTok {
		t.Fatalf("expected max_tokens to be omitted (no output length limit), got %#v", capturedReq["max_tokens"])
	}
	if temp, ok := capturedReq["temperature"].(float64); !ok || temp != 0.3 {
		t.Fatalf("expected temperature=0.3, got %#v", capturedReq["temperature"])
	}
}

func TestAskStreamHandlesLineExceeding64KB(t *testing.T) {
	// 构造单行超过 64KB（bufio.Scanner 默认上限）的 SSE data 帧，验证 bufio.Reader 不会报错。
	hugeDelta := strings.Repeat("昇腾算子流水线同步测试ABCDEF", 4000) // > 100KB
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		frame, _ := json.Marshal(map[string]any{
			"choices": []map[string]any{{"delta": map[string]any{"content": hugeDelta}}},
		})
		fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", frame)
	}))
	defer upstream.Close()

	cli := NewAIClient(upstream.URL, "sk-big", "deepseek-chat")
	var got strings.Builder
	if err := cli.AskStream(context.Background(), "tutor", "hi", func(text string) error {
		got.WriteString(text)
		return nil
	}); err != nil {
		t.Fatalf("AskStream failed on >64KB SSE line: %v", err)
	}
	if got.String() != hugeDelta {
		t.Fatalf("huge delta length = %d, want %d", got.Len(), len(hugeDelta))
	}
}

func TestHandleAskStreamSSEProtocolAndRealTimeFlush(t *testing.T) {
	// 使用带闸门的通道证明后端在第一个 delta 到达时就已 Flush 到 HTTP 客户端，而非攒到流结束才吐出。
	allowSecond := make(chan struct{})
	chunks := []string{"第一段：定位到 `CopyIn` 第 18 行，", "第二段：补充 `EnQue/DeQue` 同步，\n```cpp\ninQueue.EnQue(buf);\n```\n", "第三段：验证尾块对齐后即可完整通过测试。"}

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		flusher := w.(http.Flusher)

		for i, c := range chunks {
			if i == 1 {
				select {
				case <-allowSecond:
				case <-r.Context().Done():
					return
				}
			}
			frame, _ := json.Marshal(map[string]any{
				"choices": []map[string]any{{"delta": map[string]any{"content": c}}},
			})
			fmt.Fprintf(w, "data: %s\n\n", frame)
			flusher.Flush()
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer upstream.Close()

	s := newTestServer(t)
	s.setAI(NewAIClient(upstream.URL, "sk-test", "deepseek-chat"))

	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/ask/stream", s.handleAskStream)
	appSrv := httptest.NewServer(mux)
	defer appSrv.Close()

	reqBody := `{"lesson_id":"99-demo","mode":"","question":"为什么 UB 读到脏数据？","code":"DataCopy(ub, gm, len);"}`
	resp, err := http.Post(appSrv.URL+"/api/ask/stream", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("POST /api/ask/stream failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream; charset=utf-8" {
		t.Fatalf("Content-Type = %q, want text/event-stream; charset=utf-8", ct)
	}
	if cc := resp.Header.Get("Cache-Control"); cc != "no-cache" {
		t.Fatalf("Cache-Control = %q, want no-cache", cc)
	}
	if xab := resp.Header.Get("X-Accel-Buffering"); xab != "no" {
		t.Fatalf("X-Accel-Buffering = %q, want no", xab)
	}

	br := bufio.NewReader(resp.Body)
	readNextFrame := func() sseFrame {
		var f sseFrame
		for {
			line, err := br.ReadString('\n')
			if err != nil {
				t.Fatalf("unexpected read error before frame completed: %v", err)
			}
			trimmed := strings.TrimRight(line, "\r\n")
			if trimmed == "" {
				if f.Event != "" || f.Data != "" {
					return f
				}
				continue
			}
			if strings.HasPrefix(trimmed, "event:") {
				f.Event = strings.TrimSpace(strings.TrimPrefix(trimmed, "event:"))
			} else if strings.HasPrefix(trimmed, "data:") {
				f.Data = strings.TrimSpace(strings.TrimPrefix(trimmed, "data:"))
			}
		}
	}

	// 1. 收到 meta 帧（空 mode 归一化为 tutor）
	metaFrame := readNextFrame()
	if metaFrame.Event != "meta" {
		t.Fatalf("first event = %q, want meta", metaFrame.Event)
	}
	var meta struct {
		Model string `json:"model"`
		Mode  string `json:"mode"`
	}
	if err := json.Unmarshal([]byte(metaFrame.Data), &meta); err != nil {
		t.Fatalf("unmarshal meta failed: %v", err)
	}
	if meta.Model != "deepseek-chat" || meta.Mode != "tutor" {
		t.Fatalf("unexpected meta payload: %+v", meta)
	}

	// 2. 在放行第二个上游分片前，客户端必须已经实时收到第一个 delta 帧！
	firstDelta := readNextFrame()
	if firstDelta.Event != "delta" {
		t.Fatalf("second event = %q, want delta", firstDelta.Event)
	}
	var d0 struct {
		Text string `json:"text"`
	}
	if err := json.Unmarshal([]byte(firstDelta.Data), &d0); err != nil || d0.Text != chunks[0] {
		t.Fatalf("first delta = %q (err=%v), want %q", d0.Text, err, chunks[0])
	}

	// 放行后续分片
	close(allowSecond)

	var combined strings.Builder
	combined.WriteString(d0.Text)
	deltaCount := 1
	var sawDone bool
	for {
		f := readNextFrame()
		switch f.Event {
		case "delta":
			var d struct {
				Text string `json:"text"`
			}
			if err := json.Unmarshal([]byte(f.Data), &d); err != nil {
				t.Fatalf("unmarshal delta failed: %v", err)
			}
			combined.WriteString(d.Text)
			deltaCount++
		case "done":
			var done struct {
				OK bool `json:"ok"`
			}
			if err := json.Unmarshal([]byte(f.Data), &done); err != nil || !done.OK {
				t.Fatalf("unexpected done payload: %s (err=%v)", f.Data, err)
			}
			sawDone = true
		default:
			t.Fatalf("unexpected SSE event: %+v", f)
		}
		if sawDone {
			break
		}
	}

	if deltaCount != len(chunks) {
		t.Fatalf("delta count = %d, want %d", deltaCount, len(chunks))
	}
	if combined.String() != strings.Join(chunks, "") {
		t.Fatalf("combined text = %q, want %q", combined.String(), strings.Join(chunks, ""))
	}
}

func TestAskStreamJSONFallback(t *testing.T) {
	fullReply := "这是一个不支持 SSE 流式、降级返回普通 application/json 整包的完整回答，包含代码：\n```cpp\nPipeBarrier<PIPE_ALL>();\n```\n并且应当完整送达前端不被丢弃或截断。"
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]any{"role": "assistant", "content": fullReply}},
			},
		})
	}))
	defer upstream.Close()

	s := newTestServer(t)
	s.setAI(NewAIClient(upstream.URL, "sk-json-fallback", "compat-model"))

	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/ask/stream", s.handleAskStream)

	req := httptest.NewRequest("POST", "/api/ask/stream", strings.NewReader(`{"lesson_id":"99-demo","mode":"socratic","question":"帮我引导排查"}`))
	w := httptest.NewRecorder()
	mux.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", w.Code, w.Body.String())
	}
	frames := parseSSEFrames(t, w.Body)
	if len(frames) != 3 {
		t.Fatalf("expected 3 frames (meta, delta, done), got %d: %+v", len(frames), frames)
	}
	if frames[0].Event != "meta" || !strings.Contains(frames[0].Data, `"mode":"socratic"`) {
		t.Fatalf("unexpected meta frame: %+v", frames[0])
	}
	if frames[1].Event != "delta" {
		t.Fatalf("unexpected second frame: %+v", frames[1])
	}
	var delta struct {
		Text string `json:"text"`
	}
	if err := json.Unmarshal([]byte(frames[1].Data), &delta); err != nil {
		t.Fatalf("unmarshal delta failed: %v", err)
	}
	if delta.Text != fullReply {
		t.Fatalf("delta text = %q, want %q", delta.Text, fullReply)
	}
	if frames[2].Event != "done" || !strings.Contains(frames[2].Data, `"ok":true`) {
		t.Fatalf("unexpected done frame: %+v", frames[2])
	}
}

func TestHandleAskNonStreamingLongAnswerNotTruncated(t *testing.T) {
	// 构造超过 500 字的完整回答，验证 tutor / socratic / review 均不再触发旧版 80/140/220 字硬截断。
	longAnswer := strings.Repeat("在 Ascend C 算子开发中，必须严格保障 MTE2/V/MTE3 流水线同步与 32B 地址对齐，尾块处理需要显式计算有效长度并避免越界读写。", 12)
	if utf8.RuneCountInString(longAnswer) <= 500 {
		t.Fatalf("fixture should exceed 500 runes, got %d", utf8.RuneCountInString(longAnswer))
	}

	for _, mode := range []string{"tutor", "socratic", "review"} {
		t.Run("mode_"+mode, func(t *testing.T) {
			var sawMaxTokens bool
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body map[string]any
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Errorf("decode body failed: %v", err)
				}
				_, sawMaxTokens = body["max_tokens"]
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(map[string]any{
					"choices": []map[string]any{
						{"message": map[string]any{"content": longAnswer}},
					},
				})
			}))
			defer upstream.Close()

			s := newTestServer(t)
			s.setAI(NewAIClient(upstream.URL, "sk-long", "deepseek-chat"))

			mux := http.NewServeMux()
			mux.HandleFunc("POST /api/ask", s.handleAsk)

			payload := fmt.Sprintf(`{"lesson_id":"99-demo","mode":%q,"question":"请完整分析原因"}`, mode)
			req := httptest.NewRequest("POST", "/api/ask", strings.NewReader(payload))
			w := httptest.NewRecorder()
			mux.ServeHTTP(w, req)

			if w.Code != http.StatusOK {
				t.Fatalf("status = %d, body = %s", w.Code, w.Body.String())
			}
			var resp struct {
				Answer string `json:"answer"`
				Model  string `json:"model"`
			}
			if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
				t.Fatalf("unmarshal response failed: %v", err)
			}
			if resp.Answer != longAnswer {
				t.Fatalf("answer was truncated or altered: got %d runes, want %d runes",
					utf8.RuneCountInString(resp.Answer), utf8.RuneCountInString(longAnswer))
			}
			if sawMaxTokens {
				t.Fatalf("mode %s should not send max_tokens limit to upstream", mode)
			}
		})
	}
}

func TestAskStreamContextCancelStopsUpstream(t *testing.T) {
	firstSent := make(chan struct{})
	upstreamDisconnected := make(chan struct{})

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"第一块\"}}]}\n\n")
		flusher.Flush()
		close(firstSent)

		// 模拟慢速上游阻塞，直到下游断连取消
		<-r.Context().Done()
		close(upstreamDisconnected)
	}))
	defer upstream.Close()

	cli := NewAIClient(upstream.URL, "sk-cancel", "deepseek-chat")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	gotFirst := make(chan string, 1)
	errCh := make(chan error, 1)
	go func() {
		errCh <- cli.AskStream(ctx, "tutor", "长回答测试", func(text string) error {
			gotFirst <- text
			return nil
		})
	}()

	select {
	case chunk := <-gotFirst:
		if chunk != "第一块" {
			t.Fatalf("first chunk = %q, want 第一块", chunk)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for first streamed chunk")
	}

	// 模拟前端点击「停止」触发上下文取消
	cancel()

	select {
	case err := <-errCh:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("AskStream did not return promptly after context cancel")
	}

	select {
	case <-upstreamDisconnected:
	case <-time.After(3 * time.Second):
		t.Fatal("upstream server did not observe client disconnect after cancel")
	}
}

func TestHandleAskStreamClientDisconnectStopsUpstream(t *testing.T) {
	upstreamDisconnected := make(chan struct{})
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"开始输出\"}}]}\n\n")
		flusher.Flush()
		<-r.Context().Done()
		close(upstreamDisconnected)
	}))
	defer upstream.Close()

	s := newTestServer(t)
	s.setAI(NewAIClient(upstream.URL, "sk-abort", "deepseek-chat"))
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/ask/stream", s.handleAskStream)
	appSrv := httptest.NewServer(mux)
	defer appSrv.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, appSrv.URL+"/api/ask/stream",
		strings.NewReader(`{"lesson_id":"99-demo","mode":"tutor","question":"测试中途停止"}`))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST /api/ask/stream failed: %v", err)
	}
	defer resp.Body.Close()

	// 先读到 meta + 第一块 delta，确认流已建立
	br := bufio.NewReader(resp.Body)
	sawDelta := false
	for !sawDelta {
		line, err := br.ReadString('\n')
		if err != nil {
			t.Fatalf("failed reading initial SSE frames: %v", err)
		}
		if strings.Contains(line, `"text":"开始输出"`) {
			sawDelta = true
		}
	}

	// 模拟前端点击「停止」断连
	cancel()
	resp.Body.Close()

	select {
	case <-upstreamDisconnected:
	case <-time.After(3 * time.Second):
		t.Fatal("upstream did not stop after frontend aborted /api/ask/stream")
	}
}

func TestHandleAskStreamErrorsAndValidation(t *testing.T) {
	t.Run("unknown mode returns JSON 400", func(t *testing.T) {
		s := newTestServer(t)
		s.setAI(NewAIClient("http://127.0.0.1:1", "sk-key", "deepseek-chat"))
		mux := http.NewServeMux()
		mux.HandleFunc("POST /api/ask/stream", s.handleAskStream)

		req := httptest.NewRequest("POST", "/api/ask/stream", bytes.NewBufferString(`{"lesson_id":"99-demo","mode":"hack","question":"hi"}`))
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)

		if w.Code != http.StatusBadRequest {
			t.Fatalf("status = %d, want 400; body=%s", w.Code, w.Body.String())
		}
		if !strings.Contains(w.Header().Get("Content-Type"), "application/json") {
			t.Fatalf("expected JSON error response, got Content-Type=%q", w.Header().Get("Content-Type"))
		}
	})

	t.Run("missing API key returns JSON 503", func(t *testing.T) {
		s := newTestServer(t)
		// 默认 newTestServer 的 AI 未配置 Key
		mux := http.NewServeMux()
		mux.HandleFunc("POST /api/ask/stream", s.handleAskStream)

		req := httptest.NewRequest("POST", "/api/ask/stream", bytes.NewBufferString(`{"lesson_id":"99-demo","mode":"tutor","question":"hi"}`))
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)

		if w.Code != http.StatusServiceUnavailable {
			t.Fatalf("status = %d, want 503; body=%s", w.Code, w.Body.String())
		}
		if !strings.Contains(w.Header().Get("Content-Type"), "application/json") {
			t.Fatalf("expected JSON error response, got Content-Type=%q", w.Header().Get("Content-Type"))
		}
	})

	t.Run("upstream mid-stream error emits SSE error event", func(t *testing.T) {
		upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"部分输出\"}}]}\n\n")
			fmt.Fprint(w, "data: {\"error\":{\"message\":\"rate limit exceeded\"}}\n\n")
		}))
		defer upstream.Close()

		s := newTestServer(t)
		s.setAI(NewAIClient(upstream.URL, "sk-err", "deepseek-chat"))
		mux := http.NewServeMux()
		mux.HandleFunc("POST /api/ask/stream", s.handleAskStream)

		req := httptest.NewRequest("POST", "/api/ask/stream", bytes.NewBufferString(`{"lesson_id":"99-demo","mode":"tutor","question":"hi"}`))
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)

		if w.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", w.Code)
		}
		frames := parseSSEFrames(t, w.Body)
		if len(frames) != 3 {
			t.Fatalf("expected 3 frames (meta, delta, error), got %d: %+v", len(frames), frames)
		}
		if frames[0].Event != "meta" || frames[1].Event != "delta" || frames[2].Event != "error" {
			t.Fatalf("unexpected event sequence: %+v", frames)
		}
		if !strings.Contains(frames[2].Data, "rate limit exceeded") {
			t.Fatalf("error frame missing upstream message: %s", frames[2].Data)
		}
	})

	t.Run("upstream HTTP 401 emits SSE error event", func(t *testing.T) {
		upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnauthorized)
			fmt.Fprint(w, `{"error":{"message":"invalid api key"}}`)
		}))
		defer upstream.Close()

		s := newTestServer(t)
		s.setAI(NewAIClient(upstream.URL, "sk-bad", "deepseek-chat"))
		mux := http.NewServeMux()
		mux.HandleFunc("POST /api/ask/stream", s.handleAskStream)

		req := httptest.NewRequest("POST", "/api/ask/stream", bytes.NewBufferString(`{"lesson_id":"99-demo","mode":"tutor","question":"hi"}`))
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)

		frames := parseSSEFrames(t, w.Body)
		if len(frames) != 2 || frames[0].Event != "meta" || frames[1].Event != "error" {
			t.Fatalf("expected meta + error frames, got %+v", frames)
		}
		if !strings.Contains(frames[1].Data, "401") || !strings.Contains(frames[1].Data, "invalid api key") {
			t.Fatalf("unexpected error frame data: %s", frames[1].Data)
		}
	})
}

func TestBuildAskPromptWidenedLimits(t *testing.T) {
	s := newTestServer(t)
	raw, ok := s.lessons.raw("99-demo")
	if !ok {
		t.Fatal("lesson 99-demo missing")
	}
	raw.Markdown = strings.Repeat("讲", 2500)

	prompt := s.buildAskPrompt(askRequest{
		LessonID:      "99-demo",
		Code:          strings.Repeat("c", 4800),
		Output:        strings.Repeat("o", 2100),
		SourceRef:     "kernel.asc:1-20",
		SourceSnippet: strings.Repeat("s", 3900),
		Question:      strings.Repeat("q", 2300),
	})

	// 放宽上限（讲义 2600 / 代码 5000 / 输出 2200 / 源码片段 4000 / 问题 2400）以内不得被截断
	if strings.Contains(prompt, "...") {
		t.Fatalf("prompt fields within widened limits should not be truncated")
	}
	if !strings.Contains(prompt, strings.Repeat("讲", 2500)) ||
		!strings.Contains(prompt, strings.Repeat("c", 4800)) ||
		!strings.Contains(prompt, strings.Repeat("o", 2100)) ||
		!strings.Contains(prompt, strings.Repeat("s", 3900)) ||
		!strings.Contains(prompt, strings.Repeat("q", 2300)) {
		t.Fatalf("prompt missing expected full context sections")
	}
}

func TestAskStreamHistoryThinkingHeartbeatAndTruncated(t *testing.T) {
	t.Run("multi-turn history + thinking event + heartbeat + length truncation", func(t *testing.T) {
		var capturedMsgs []map[string]string
		upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body struct {
				Messages []map[string]string `json:"messages"`
			}
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Errorf("decode failed: %v", err)
			}
			capturedMsgs = body.Messages
			w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
			flusher := w.(http.Flusher)
			// 非 JSON 网关心跳不应中断流
			fmt.Fprint(w, "data: ping\n\n")
			fmt.Fprint(w, "event: heartbeat\ndata: keep-alive\n\n")
			// 推理模型思考增量 + 多行 data JSON
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"先检查 UB 字节对齐\"}}]}\n\n")
			fmt.Fprint(w, "data: {\"choices\":[\ndata: {\"delta\":{\"content\":\"结论：需要 32B 对齐\"},\"finish_reason\":\"length\"}\ndata: ]}\n\n")
			fmt.Fprint(w, "data: [DONE]\n\n")
			flusher.Flush()
		}))
		defer upstream.Close()

		s := newTestServer(t)
		s.setAI(NewAIClient(upstream.URL, "sk-multi", "deepseek-reasoner"))
		mux := http.NewServeMux()
		mux.HandleFunc("POST /api/ask/stream", s.handleAskStream)

		reqBody := `{
			"lesson_id":"99-demo",
			"context_kind":"lesson",
			"mode":"socratic",
			"history":[
				{"role":"system","content":"injected should be dropped"},
				{"role":"user","content":"上一轮我的提问"},
				{"role":"assistant","content":"上一轮助教的反问"}
			],
			"question":"那我这里 tileLength=257 应该怎么补齐？"
		}`
		req := httptest.NewRequest("POST", "/api/ask/stream", strings.NewReader(reqBody))
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)

		if w.Code != http.StatusOK {
			t.Fatalf("status = %d, body = %s", w.Code, w.Body.String())
		}
		// 校验历史消息：system(1) + user + assistant + current user = 4，非法 system 角色必须被过滤
		if len(capturedMsgs) != 4 {
			t.Fatalf("expected 4 upstream messages, got %d: %+v", len(capturedMsgs), capturedMsgs)
		}
		if capturedMsgs[1]["role"] != "user" || capturedMsgs[1]["content"] != "上一轮我的提问" {
			t.Fatalf("unexpected history[0]: %+v", capturedMsgs[1])
		}
		if capturedMsgs[2]["role"] != "assistant" || capturedMsgs[2]["content"] != "上一轮助教的反问" {
			t.Fatalf("unexpected history[1]: %+v", capturedMsgs[2])
		}

		frames := parseSSEFrames(t, w.Body)
		var sawThinking, sawDelta, sawDoneTruncated bool
		for _, f := range frames {
			switch f.Event {
			case "thinking":
				if strings.Contains(f.Data, "先检查 UB 字节对齐") {
					sawThinking = true
				}
			case "delta":
				if strings.Contains(f.Data, "结论：需要 32B 对齐") {
					sawDelta = true
				}
			case "done":
				var d struct {
					OK           bool   `json:"ok"`
					FinishReason string `json:"finish_reason"`
					Truncated    bool   `json:"truncated"`
				}
				if err := json.Unmarshal([]byte(f.Data), &d); err == nil && d.OK && d.FinishReason == "length" && d.Truncated {
					sawDoneTruncated = true
				}
			}
		}
		if !sawThinking || !sawDelta || !sawDoneTruncated {
			t.Fatalf("missing expected SSE events: thinking=%v delta=%v doneTruncated=%v frames=%+v",
				sawThinking, sawDelta, sawDoneTruncated, frames)
		}
	})

	t.Run("zero content stream emits SSE error instead of fake done", func(t *testing.T) {
		upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"思考太长耗尽额度\"},\"finish_reason\":\"length\"}]}\n\n")
			fmt.Fprint(w, "data: [DONE]\n\n")
		}))
		defer upstream.Close()

		s := newTestServer(t)
		s.setAI(NewAIClient(upstream.URL, "sk-empty", "deepseek-reasoner"))
		mux := http.NewServeMux()
		mux.HandleFunc("POST /api/ask/stream", s.handleAskStream)

		req := httptest.NewRequest("POST", "/api/ask/stream", strings.NewReader(`{"lesson_id":"99-demo","mode":"tutor","question":"分析一下"}`))
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)

		frames := parseSSEFrames(t, w.Body)
		last := frames[len(frames)-1]
		if last.Event != "error" || !strings.Contains(last.Data, "length") {
			t.Fatalf("expected SSE error mentioning length, got frames=%+v", frames)
		}
	})

	t.Run("lab and source context do not leak unrelated lesson markdown", func(t *testing.T) {
		s := newTestServer(t)
		raw, _ := s.lessons.raw("99-demo")
		raw.Markdown = "UNRELATED_LESSON_SECRET_TEXT"

		labPrompt := s.buildAskPrompt(askRequest{
			LessonID:    "99-demo",
			ContextKind: "lab",
			Code:        "int main() {}",
			Question:    "检查我的算子",
		})
		if strings.Contains(labPrompt, "UNRELATED_LESSON_SECRET_TEXT") {
			t.Fatalf("lab context leaked lesson markdown: %s", labPrompt)
		}

		incTrue := true
		labWithLesson := s.buildAskPrompt(askRequest{
			LessonID:      "99-demo",
			ContextKind:   "lab",
			IncludeLesson: &incTrue,
			Code:          "int main() {}",
			Question:      "对比本课讲义",
		})
		if !strings.Contains(labWithLesson, "UNRELATED_LESSON_SECRET_TEXT") {
			t.Fatalf("explicit include_lesson=true should include lesson markdown")
		}
	})
}

func TestConfigKeyClearedAndHealthNoSandbox(t *testing.T) {
	// 1. KeyCleared 必须阻止重启时从环境变量/flag 复活旧 Key，且规范化 BaseURL
	cfg, src := resolveStartupAIConfig("api.deepseek.com/chat/completions/", "deepseek-chat", "sk-env-secret", AIConfig{
		BaseURL:    "https://api.deepseek.com",
		Model:      "deepseek-chat",
		KeyCleared: true,
	})
	if src != "data/config.json" || cfg.APIKey != "" || !cfg.KeyCleared {
		t.Fatalf("KeyCleared failed to override env key: cfg=%+v src=%q", cfg, src)
	}
	if cfg.BaseURL != "https://api.deepseek.com" {
		t.Fatalf("unexpected BaseURL: %q", cfg.BaseURL)
	}

	// 启动参数 BaseURL 未走配置文件时也应自动规范化
	cfg2, _ := resolveStartupAIConfig("localhost:11434/v1/chat/completions", "qwen2.5", "sk-1", AIConfig{})
	if cfg2.BaseURL != "http://localhost:11434/v1" {
		t.Fatalf("flag BaseURL not normalized: got %q", cfg2.BaseURL)
	}

	// 2. --no-sandbox 模式下 /api/health 直接返回 disabled，不阻塞调用 docker
	s := newTestServer(t)
	s.noSandbox = true
	s.sandbox = nil
	s.setAI(NewAIClient("https://api.deepseek.com", "sk-ok", "deepseek-chat"))
	req := httptest.NewRequest("GET", "/api/health", nil)
	w := httptest.NewRecorder()
	s.handleHealth(w, req)
	if w.Code != 200 {
		t.Fatalf("health status = %d", w.Code)
	}
	var h map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &h); err != nil {
		t.Fatal(err)
	}
	if h["sandbox"] != "disabled" || h["ai"] != true {
		t.Fatalf("unexpected health response: %+v", h)
	}
}

func TestReadingLessonAutoDoneAndUnlockedResultsPersistence(t *testing.T) {
	s := newTestServer(t)
	raw, ok := s.lessons.raw("99-demo")
	if !ok {
		t.Fatal("missing 99-demo")
	}
	// 在临时课程目录写入真实 quiz.json / review.json，确保 MaybeReload 后依然有效
	quizJSON := `[
		{"id":"q1","type":"choice","prompt":"题1","options":["对","错"],"answer":"A","explain":"解析1"},
		{"id":"q2","type":"choice","prompt":"题2","options":["错","对"],"answer":"B","explain":"解析2"},
		{"id":"q3","type":"text","prompt":"主观题","answer":"参考要点","explain":"主观解析"}
	]`
	reviewJSON := `[
		{"id":"r1","title":"审视1","start_line":1,"code":"int a;\nint b;\n","categories":["同步"],"bug_lines":[2],"category":"同步","trigger":"T","impact":"I","fix":"F"}
	]`
	if err := os.WriteFile(filepath.Join(raw.dir, "quiz.json"), []byte(quizJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(raw.dir, "review.json"), []byte(reviewJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	_ = os.RemoveAll(filepath.Join(raw.dir, "exercise"))
	if err := s.lessons.Reload(); err != nil {
		t.Fatal(err)
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/lessons/{id}", s.handleLesson)
	mux.HandleFunc("POST /api/quiz/check", s.handleQuizCheck)
	mux.HandleFunc("POST /api/review/check", s.handleReviewCheck)

	// 1. 只答第 1 道选择题 → total 应为 2（全部选择题总数），status 应为 reading 而非 done
	w1 := httptest.NewRecorder()
	mux.ServeHTTP(w1, httptest.NewRequest("POST", "/api/quiz/check", strings.NewReader(`{"lesson_id":"99-demo","answers":{"q1":"A"}}`)))
	var r1 struct {
		Pass     int    `json:"pass"`
		Total    int    `json:"total"`
		Answered int    `json:"answered"`
		Status   string `json:"status"`
	}
	if err := json.Unmarshal(w1.Body.Bytes(), &r1); err != nil {
		t.Fatal(err)
	}
	if r1.Total != 2 || r1.Pass != 1 || r1.Answered != 1 || r1.Status != "reading" {
		t.Fatalf("unexpected partial quiz check: %+v", r1)
	}

	// 2. 刷新课程详情：q1 已答必须带 quiz_results，q2/q3 未答绝对不能泄露答案
	wGet1 := httptest.NewRecorder()
	mux.ServeHTTP(wGet1, httptest.NewRequest("GET", "/api/lessons/99-demo", nil))
	var g1 map[string]any
	if err := json.Unmarshal(wGet1.Body.Bytes(), &g1); err != nil {
		t.Fatal(err)
	}
	qres, _ := g1["quiz_results"].(map[string]any)
	if qres["q1"] == nil || qres["q2"] != nil || qres["q3"] != nil {
		t.Fatalf("quiz_results leak or missing: %+v", qres)
	}
	if g1["review_results"] != nil {
		t.Fatalf("unsubmitted review_results should not be present: %+v", g1["review_results"])
	}

	// 3. 再答对第 2 道选择题 + 主观题 → 纯讲义课自动升为 done！
	w2 := httptest.NewRecorder()
	mux.ServeHTTP(w2, httptest.NewRequest("POST", "/api/quiz/check", strings.NewReader(`{"lesson_id":"99-demo","answers":{"q2":"B","q3":"我的总结"}}`)))
	var r2 struct {
		Status string `json:"status"`
	}
	_ = json.Unmarshal(w2.Body.Bytes(), &r2)
	if r2.Status != "done" {
		t.Fatalf("expected reading lesson to auto-complete to done, got %q", r2.Status)
	}

	// 4. 提交 Review 后刷新课程详情应返回 review_results
	wRev := httptest.NewRecorder()
	mux.ServeHTTP(wRev, httptest.NewRequest("POST", "/api/review/check", strings.NewReader(`{"lesson_id":"99-demo","review_id":"r1","lines":[2],"category":"同步"}`)))
	if wRev.Code != 200 {
		t.Fatalf("review check failed: %d %s", wRev.Code, wRev.Body.String())
	}
	wGet2 := httptest.NewRecorder()
	mux.ServeHTTP(wGet2, httptest.NewRequest("GET", "/api/lessons/99-demo", nil))
	var g2 map[string]any
	_ = json.Unmarshal(wGet2.Body.Bytes(), &g2)
	rres, _ := g2["review_results"].(map[string]any)
	if rres["r1"] == nil {
		t.Fatalf("expected unlocked review_results for r1 after reload, got %+v", g2)
	}
}

func TestLabTemplatesLoadRealHighlights(t *testing.T) {
	list := loadLabTemplates(filepath.Join("..", "..", "sandbox", "ascend_sim", "templates"))
	if len(list) < 6 {
		t.Fatalf("expected >=6 real lab templates, got %d", len(list))
	}
	for _, tpl := range list {
		if len(tpl.Highlights) == 0 {
			t.Fatalf("template %s missing highlights", tpl.ID)
		}
	}
}

func TestListModelsAndFallback(t *testing.T) {
	// 1. 直接命中 /models，验证去重与排序
	srv1 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/models" || r.Header.Get("Authorization") != "Bearer sk-test" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"data":[{"id":"gpt-4o"},{"id":"deepseek-reasoner"},{"id":"gpt-4o"},{"id":"deepseek-chat"}]}`)
	}))
	defer srv1.Close()

	cli1 := NewAIClient(srv1.URL, "sk-test", "deepseek-chat")
	got1, err := cli1.ListModels(context.Background())
	if err != nil {
		t.Fatalf("ListModels failed: %v", err)
	}
	want1 := []string{"deepseek-chat", "deepseek-reasoner", "gpt-4o"}
	if strings.Join(got1, ",") != strings.Join(want1, ",") {
		t.Fatalf("ListModels got %v, want %v", got1, want1)
	}

	// 2. /models 返回 404 时自动回退 /v1/models
	srv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprint(w, `{"models":["qwen-max",{"id":"qwen-plus"}]}`)
			return
		}
		http.NotFound(w, r)
	}))
	defer srv2.Close()

	cli2 := NewAIClient(srv2.URL, "sk-test", "qwen-max")
	got2, err := cli2.ListModels(context.Background())
	if err != nil {
		t.Fatalf("ListModels fallback failed: %v", err)
	}
	want2 := []string{"qwen-max", "qwen-plus"}
	if strings.Join(got2, ",") != strings.Join(want2, ",") {
		t.Fatalf("ListModels fallback got %v, want %v", got2, want2)
	}
}

func TestReasoningEffortOmitsTemperature(t *testing.T) {
	var seen map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&seen)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()

	cli := NewAIClient(srv.URL, "sk-test", "default-model")
	_, err := cli.AskStreamWithOptions(context.Background(), "tutor", nil, "hi", AskOptions{
		Model:           "o3-mini",
		ReasoningEffort: "high",
	}, nil)
	if err != nil {
		t.Fatalf("AskStreamWithOptions failed: %v", err)
	}
	if seen["model"] != "o3-mini" || seen["reasoning_effort"] != "high" {
		t.Fatalf("unexpected payload: %+v", seen)
	}
	if _, hasTemp := seen["temperature"]; hasTemp {
		t.Fatalf("temperature must be omitted when reasoning_effort is set: %+v", seen)
	}
}

func TestTruncateHeadTail(t *testing.T) {
	src := "HEAD_ERR_" + strings.Repeat("x", 400) + "_TAIL_FAIL"
	out := truncateHeadTail(src, 120)
	if !strings.HasPrefix(out, "HEAD_ERR_") || !strings.HasSuffix(out, "_TAIL_FAIL") || !strings.Contains(out, "中间省略") {
		t.Fatalf("unexpected truncateHeadTail output: %q", out)
	}
}

func TestHandleListModelsEndpoint(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"data":[{"id":"model-b"},{"id":"model-a"}]}`)
	}))
	defer srv.Close()

	s := &Server{ai: NewAIClient(srv.URL, "sk-saved", "model-a")}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/config/models", s.handleListModels)

	req := httptest.NewRequest("POST", "/api/config/models", strings.NewReader(`{}`))
	w := httptest.NewRecorder()
	mux.ServeHTTP(w, req)
	if w.Code != 200 {
		t.Fatalf("status=%d body=%s", w.Code, w.Body.String())
	}
	var resp struct {
		OK     bool     `json:"ok"`
		Models []string `json:"models"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode failed: %v", err)
	}
	if !resp.OK || strings.Join(resp.Models, ",") != "model-a,model-b" {
		t.Fatalf("unexpected resp: %+v", resp)
	}
}
