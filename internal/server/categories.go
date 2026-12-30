package server

// 课程分类（手动归类的覆盖层）。
//
// 为什么分两层：
//   meta.json 里的 category 是"作者给的默认归类"（跟着内容走，进 git）；
//   data/categories.json 是"我看的时候顺手改的"（跟着人走，不进 git）。
//   页面上的手动归类只写后一层，这样以后更新讲义也不会把你的归类冲掉。
//
// 分类本身不是实体，是**从课程上归纳出来的**：
//   有课属于它，它就存在；最后一节课搬走了，它就自动消失。
//   所以没有"新建空文件夹"这一步——先有课，再归类。

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

type CategoryStore struct {
	mu        sync.Mutex
	path      string
	overrides map[string]string // lessonID -> category
}

func NewCategoryStore(path string) (*CategoryStore, error) {
	s := &CategoryStore{path: path, overrides: map[string]string{}}
	b, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return s, nil
	}
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(b, &s.overrides); err != nil {
		return nil, err
	}
	if s.overrides == nil {
		s.overrides = map[string]string{}
	}
	return s, nil
}

// Get 返回手动归类；没有则为空。
func (s *CategoryStore) Get(lessonID string) (string, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	v, ok := s.overrides[lessonID]
	return v, ok
}

// Set 写入手动归类。category 为空表示"清除覆盖，回到 meta.json 给的值"。
func (s *CategoryStore) Set(lessonID, category string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	category = strings.TrimSpace(category)
	if category == "" {
		delete(s.overrides, lessonID)
	} else {
		s.overrides[lessonID] = category
	}
	return s.flush()
}

func (s *CategoryStore) All() map[string]string {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make(map[string]string, len(s.overrides))
	for k, v := range s.overrides {
		out[k] = v
	}
	return out
}

func (s *CategoryStore) flush() error {
	b, err := json.MarshalIndent(s.overrides, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(s.path), 0o755); err != nil {
		return err
	}
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, s.path)
}
