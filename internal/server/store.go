package server

// 学习进度存储。
//
// 为什么是 JSON 文件而不是 SQLite：
//   这是单人单机的工具，写入频率是"人点按钮"级别（每天几十次），
//   JSON + 原子重命名已经够用，而且进度文件可以直接 git diff / 手动编辑 / 拷走。
//   什么时候该换 SQLite：多人共用、要按时间维度做统计、或者文件超过几 MB。
//
// 原子写：先写 .tmp 再 rename。否则进程在写到一半被杀，进度就全丢了。

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// QuizAnswer 学生某道自测题的作答。
type QuizAnswer struct {
	Answer  string    `json:"answer"`
	Correct *bool     `json:"correct,omitempty"` // text 题没有标准判定，留空
	At      time.Time `json:"at"`
}

// ReviewAnswer 学生的一次审视提交。
type ReviewAnswer struct {
	SelectedLines []int     `json:"selected_lines"`
	Category      string    `json:"category"`
	LineCorrect   bool      `json:"line_correct"`
	CatCorrect    bool      `json:"cat_correct"`
	Passed        bool      `json:"passed"`
	At            time.Time `json:"at"`
}

// LessonProgress 一节课的进度。
type LessonProgress struct {
	Status  string                  `json:"status"` // todo | reading | done
	Runs    int                     `json:"runs"`
	Passed  bool                    `json:"passed"`
	LastRun *time.Time              `json:"last_run,omitempty"`
	Quiz    map[string]QuizAnswer   `json:"quiz,omitempty"`
	Review  map[string]ReviewAnswer `json:"review,omitempty"`
	Code    map[string]string       `json:"code,omitempty"` // 上次写的代码，刷新不丢
}

type progressFile struct {
	Updated time.Time                  `json:"updated"`
	Lessons map[string]*LessonProgress `json:"lessons"`
}

// ProgressStore 带锁的进度仓库。
type ProgressStore struct {
	mu   sync.Mutex
	path string
	data progressFile
}

func NewProgressStore(path string) (*ProgressStore, error) {
	s := &ProgressStore{path: path, data: progressFile{Lessons: map[string]*LessonProgress{}}}
	if b, err := os.ReadFile(path); err == nil {
		if err := json.Unmarshal(b, &s.data); err != nil {
			return nil, err
		}
	}
	if s.data.Lessons == nil {
		s.data.Lessons = map[string]*LessonProgress{}
	}
	return s, nil
}

func (s *ProgressStore) get(lesson string) *LessonProgress {
	p, ok := s.data.Lessons[lesson]
	if !ok {
		p = &LessonProgress{Status: "todo"}
		s.data.Lessons[lesson] = p
	}
	if p.Quiz == nil {
		p.Quiz = map[string]QuizAnswer{}
	}
	if p.Review == nil {
		p.Review = map[string]ReviewAnswer{}
	}
	if p.Code == nil {
		p.Code = map[string]string{}
	}
	return p
}

// Snapshot 返回只读快照（给前端一次性拉全量进度）。
//
// **必须深拷贝**——这是个坑：
// 浅拷贝（c := *v）只复制了结构体，里面的 Code / Quiz 两个 map
// 仍然和 s.data.Lessons 里的是同一张表。而调用方拿到快照之后
// 才去做 JSON 序列化，那是在**锁外面**的；这时候另一个 goroutine
// 正在 Update 里往同一张表写。
//
// 后果不是"读到旧值"这种 benign race，而是 Go runtime 直接抛
// fatal error: concurrent map iteration and map write ——
// 那是 fatal error 不是 panic，recover 都救不回来，整个进程当场退出。
//
// 所以这里把两个 map 都复制一份，锁外随便读。
func (s *ProgressStore) Snapshot() map[string]*LessonProgress {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make(map[string]*LessonProgress, len(s.data.Lessons))
	for k, v := range s.data.Lessons {
		c := *v
		c.Code = copyStrMap(v.Code)
		c.Quiz = copyQuizMap(v.Quiz)
		c.Review = copyReviewMap(v.Review)
		out[k] = &c
	}
	return out
}

func copyStrMap(m map[string]string) map[string]string {
	if m == nil {
		return nil
	}
	out := make(map[string]string, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}

func copyQuizMap(m map[string]QuizAnswer) map[string]QuizAnswer {
	if m == nil {
		return nil
	}
	out := make(map[string]QuizAnswer, len(m))
	for k, v := range m {
		// Correct 是 *bool，得再深一层，否则指向的还是同一个 bool
		if v.Correct != nil {
			b := *v.Correct
			v.Correct = &b
		}
		out[k] = v
	}
	return out
}

// Update 在锁内改一条记录并落盘。
func (s *ProgressStore) Update(lesson string, fn func(*LessonProgress)) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	fn(s.get(lesson))
	s.data.Updated = time.Now()
	return s.flush()
}

func (s *ProgressStore) flush() error {
	b, err := json.MarshalIndent(s.data, "", "  ")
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

func copyReviewMap(m map[string]ReviewAnswer) map[string]ReviewAnswer {
	if m == nil {
		return nil
	}
	out := make(map[string]ReviewAnswer, len(m))
	for k, v := range m {
		v.SelectedLines = append([]int(nil), v.SelectedLines...)
		out[k] = v
	}
	return out
}
