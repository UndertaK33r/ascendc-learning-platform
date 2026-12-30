package server

// AI 历史聊天会话存储（data/chats.json）。
//
// 与 progress.json 同级采用原子写（.tmp + rename）+ 深拷贝快照，
// 保证多轮问答沉淀不会因为清理浏览器缓存或切换浏览器而丢失。

import (
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	maxChatSessions = 200
	maxChatEntries  = 120
)

type ChatEntry struct {
	Role      string `json:"role"` // user | assistant
	Content   string `json:"content"`
	Thinking  string `json:"thinking,omitempty"`
	Model     string `json:"model,omitempty"`
	Mode      string `json:"mode,omitempty"`
	Truncated bool   `json:"truncated,omitempty"`
	Aborted   bool   `json:"aborted,omitempty"`
	Error     string `json:"error,omitempty"`
	Timestamp int64  `json:"ts"`
}

type ChatSession struct {
	ID           string      `json:"id"`
	Title        string      `json:"title"`
	ContextKind  string      `json:"context_kind,omitempty"`  // lesson | lab | source | zen
	ContextKey   string      `json:"context_key,omitempty"`   // e.g. lesson:61-ascendc-first-vector-op
	ContextLabel string      `json:"context_label,omitempty"` // e.g. 课程 · 01｜第一个 Ascend C 算子
	Mode         string      `json:"mode,omitempty"`
	UpdatedAt    int64       `json:"updated_at"`
	Messages     []ChatEntry `json:"messages"`
}

type chatFile struct {
	Updated  time.Time               `json:"updated"`
	Sessions map[string]*ChatSession `json:"sessions"`
}

type ChatStore struct {
	mu   sync.Mutex
	path string
	data chatFile
}

func NewChatStore(path string) (*ChatStore, error) {
	s := &ChatStore{path: path, data: chatFile{Sessions: map[string]*ChatSession{}}}
	if b, err := os.ReadFile(path); err == nil {
		if err := json.Unmarshal(b, &s.data); err != nil {
			return nil, err
		}
	} else if !os.IsNotExist(err) {
		return nil, err
	}
	if s.data.Sessions == nil {
		s.data.Sessions = map[string]*ChatSession{}
	}
	return s, nil
}

func isValidChatID(id string) bool {
	if id == "" || len(id) > 96 {
		return false
	}
	for _, r := range id {
		ok := (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') ||
			(r >= '0' && r <= '9') || r == '_' || r == '-' || r == '.' || r == ':'
		if !ok {
			return false
		}
	}
	return true
}

func cloneChatSession(src *ChatSession) ChatSession {
	cp := *src
	if src.Messages != nil {
		cp.Messages = make([]ChatEntry, len(src.Messages))
		copy(cp.Messages, src.Messages)
	} else {
		cp.Messages = []ChatEntry{}
	}
	return cp
}

// List 返回所有历史会话的深拷贝，按 UpdatedAt 倒序排列。
func (s *ChatStore) List() []ChatSession {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]ChatSession, 0, len(s.data.Sessions))
	for _, sess := range s.data.Sessions {
		out = append(out, cloneChatSession(sess))
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].UpdatedAt != out[j].UpdatedAt {
			return out[i].UpdatedAt > out[j].UpdatedAt
		}
		return out[i].ID < out[j].ID
	})
	return out
}

// Upsert 保存或更新一条会话记录，并原子落盘。
func (s *ChatStore) Upsert(in ChatSession) (ChatSession, error) {
	in.ID = strings.TrimSpace(in.ID)
	if !isValidChatID(in.ID) {
		return ChatSession{}, errors.New("非法的会话 ID")
	}
	in.Title = truncate(strings.TrimSpace(in.Title), 120)
	if in.Title == "" {
		in.Title = "未命名对话"
	}
	in.ContextKind = strings.TrimSpace(in.ContextKind)
	in.ContextKey = truncate(strings.TrimSpace(in.ContextKey), 160)
	in.ContextLabel = truncate(strings.TrimSpace(in.ContextLabel), 160)
	if in.UpdatedAt <= 0 {
		in.UpdatedAt = time.Now().UnixMilli()
	}

	cleaned := make([]ChatEntry, 0, len(in.Messages))
	for _, m := range in.Messages {
		role := strings.TrimSpace(m.Role)
		if role != "user" && role != "assistant" {
			continue
		}
		cleaned = append(cleaned, ChatEntry{
			Role:      role,
			Content:   m.Content,
			Thinking:  m.Thinking,
			Model:     m.Model,
			Mode:      m.Mode,
			Truncated: m.Truncated,
			Aborted:   m.Aborted,
			Error:     m.Error,
			Timestamp: m.Timestamp,
		})
	}
	if len(cleaned) > maxChatEntries {
		cleaned = cleaned[len(cleaned)-maxChatEntries:]
	}
	in.Messages = cleaned

	s.mu.Lock()
	defer s.mu.Unlock()
	cp := cloneChatSession(&in)
	s.data.Sessions[cp.ID] = &cp

	// 超过上限时淘汰最旧会话，控制单文件体积
	if len(s.data.Sessions) > maxChatSessions {
		type kv struct {
			id string
			ts int64
		}
		all := make([]kv, 0, len(s.data.Sessions))
		for k, v := range s.data.Sessions {
			all = append(all, kv{id: k, ts: v.UpdatedAt})
		}
		sort.Slice(all, func(i, j int) bool { return all[i].ts < all[j].ts })
		for i := 0; i < len(all)-maxChatSessions; i++ {
			if all[i].id != cp.ID {
				delete(s.data.Sessions, all[i].id)
			}
		}
	}

	s.data.Updated = time.Now()
	if err := s.flush(); err != nil {
		return ChatSession{}, err
	}
	return cloneChatSession(&cp), nil
}

// Delete 删除指定会话（不存在视作幂等成功）。
func (s *ChatStore) Delete(id string) error {
	id = strings.TrimSpace(id)
	if !isValidChatID(id) {
		return errors.New("非法的会话 ID")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.data.Sessions, id)
	s.data.Updated = time.Now()
	return s.flush()
}

func (s *ChatStore) flush() error {
	b, err := json.MarshalIndent(s.data, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(s.path), 0o755); err != nil {
		return err
	}
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, s.path)
}

// ---------------------------------------------------------------------------
// HTTP API: GET /api/chats | PUT /api/chats/{id} | DELETE /api/chats/{id}
// ---------------------------------------------------------------------------

func (s *Server) handleListChats(w http.ResponseWriter, r *http.Request) {
	if s.chats == nil {
		writeJSON(w, 200, map[string]any{"sessions": []ChatSession{}})
		return
	}
	writeJSON(w, 200, map[string]any{"sessions": s.chats.List()})
}

func (s *Server) handleUpsertChat(w http.ResponseWriter, r *http.Request) {
	if s.chats == nil {
		writeErr(w, 503, "聊天历史存储未初始化")
		return
	}
	id := strings.TrimSpace(r.PathValue("id"))
	if !isValidChatID(id) {
		writeErr(w, 400, "非法的会话 ID")
		return
	}
	in, ok := decode[ChatSession](w, r)
	if !ok {
		return
	}
	in.ID = id
	saved, err := s.chats.Upsert(in)
	if err != nil {
		writeErr(w, 500, "保存会话失败: %v", err)
		return
	}
	writeJSON(w, 200, map[string]any{"ok": true, "session": saved})
}

func (s *Server) handleDeleteChat(w http.ResponseWriter, r *http.Request) {
	if s.chats == nil {
		writeErr(w, 503, "聊天历史存储未初始化")
		return
	}
	id := strings.TrimSpace(r.PathValue("id"))
	if !isValidChatID(id) {
		writeErr(w, 400, "非法的会话 ID")
		return
	}
	if err := s.chats.Delete(id); err != nil {
		writeErr(w, 500, "删除会话失败: %v", err)
		return
	}
	writeJSON(w, 200, map[string]any{"ok": true})
}
