package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestChatStorePersistenceOrderingAndConcurrency(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "chats.json")

	cs, err := NewChatStore(path)
	if err != nil {
		t.Fatalf("NewChatStore failed: %v", err)
	}
	if _, err := cs.Upsert(ChatSession{
		ID:           "s_old",
		Title:        "旧对话：UB 32B 对齐",
		ContextKind:  "lesson",
		ContextKey:   "lesson:61-ascendc-first-vector-op",
		ContextLabel: "课程 · 第一个 Ascend C 算子",
		UpdatedAt:    1000,
		Messages: []ChatEntry{
			{Role: "user", Content: "为什么 170 float 不对齐？", Timestamp: 1000},
			{Role: "assistant", Content: "因为 170*4=680 不能被 32 整除。", Timestamp: 1001},
			{Role: "system", Content: "非法角色应被过滤", Timestamp: 1002},
		},
	}); err != nil {
		t.Fatalf("Upsert s_old failed: %v", err)
	}
	if _, err := cs.Upsert(ChatSession{
		ID:           "s_new",
		Title:        "新对话：CopyOut 参数顺序",
		ContextKind:  "zen",
		ContextKey:   "lesson:61-ascendc-first-vector-op",
		UpdatedAt:    2000,
		Messages:     []ChatEntry{{Role: "user", Content: "DataCopy 参数顺序？", Timestamp: 2000}},
	}); err != nil {
		t.Fatalf("Upsert s_new failed: %v", err)
	}

	list := cs.List()
	if len(list) != 2 || list[0].ID != "s_new" || list[1].ID != "s_old" {
		t.Fatalf("unexpected sorted order: %+v", list)
	}
	if len(list[1].Messages) != 2 {
		t.Fatalf("invalid role not filtered: %+v", list[1].Messages)
	}

	// 验证深拷贝：修改 List 结果不污染仓库
	list[0].Messages[0].Content = "MUTATED"
	fresh := cs.List()
	if fresh[0].Messages[0].Content != "DataCopy 参数顺序？" {
		t.Fatalf("List did not deep-copy messages")
	}

	// 验证重启重新加载持久文件 + 原子写无 .tmp 残留
	if _, err := os.Stat(path + ".tmp"); !os.IsNotExist(err) {
		t.Fatalf("leftover .tmp file")
	}
	cs2, err := NewChatStore(path)
	if err != nil {
		t.Fatalf("reload failed: %v", err)
	}
	if len(cs2.List()) != 2 {
		t.Fatalf("expected 2 sessions after reload, got %d", len(cs2.List()))
	}

	// 并发读写竞态验证
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 40; i++ {
			_, _ = cs2.Upsert(ChatSession{ID: "s_new", Title: "并发写", UpdatedAt: int64(3000 + i), Messages: []ChatEntry{{Role: "user", Content: "hi"}}})
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 40; i++ {
			_ = cs2.List()
		}
	}()
	wg.Wait()
}

func TestChatStoreHTTPAPI(t *testing.T) {
	dir := t.TempDir()
	cs, err := NewChatStore(filepath.Join(dir, "chats.json"))
	if err != nil {
		t.Fatal(err)
	}
	s := newTestServer(t)
	s.chats = cs

	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/chats", s.handleListChats)
	mux.HandleFunc("PUT /api/chats/{id}", s.handleUpsertChat)
	mux.HandleFunc("DELETE /api/chats/{id}", s.handleDeleteChat)

	// 1. PUT 创建会话
	putBody := `{"title":"61课对齐推导","context_kind":"lesson","context_key":"lesson:61","messages":[{"role":"user","content":"Q1","ts":10}]}`
	w := httptest.NewRecorder()
	mux.ServeHTTP(w, httptest.NewRequest("PUT", "/api/chats/sess_1", strings.NewReader(putBody)))
	if w.Code != 200 {
		t.Fatalf("PUT status=%d body=%s", w.Code, w.Body.String())
	}

	// 2. GET 列表包含该会话
	w2 := httptest.NewRecorder()
	mux.ServeHTTP(w2, httptest.NewRequest("GET", "/api/chats", nil))
	var resp struct {
		Sessions []ChatSession `json:"sessions"`
	}
	if err := json.Unmarshal(w2.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if len(resp.Sessions) != 1 || resp.Sessions[0].ID != "sess_1" || resp.Sessions[0].Title != "61课对齐推导" {
		t.Fatalf("unexpected GET /api/chats: %+v", resp.Sessions)
	}

	// 3. 非法 ID 被拒绝
	wBad := httptest.NewRecorder()
	mux.ServeHTTP(wBad, httptest.NewRequest("PUT", "/api/chats/bad%20id", strings.NewReader(putBody)))
	if wBad.Code != 400 {
		t.Fatalf("expected 400 for bad id, got %d", wBad.Code)
	}

	// 4. DELETE 删除会话
	wDel := httptest.NewRecorder()
	mux.ServeHTTP(wDel, httptest.NewRequest("DELETE", "/api/chats/sess_1", nil))
	if wDel.Code != 200 {
		t.Fatalf("DELETE status=%d", wDel.Code)
	}
	if len(cs.List()) != 0 {
		t.Fatalf("expected 0 sessions after delete")
	}
}
