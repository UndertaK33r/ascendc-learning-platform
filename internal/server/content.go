package server

// 课程内容的加载层。
//
// 设计决定：**内容是文件，不是数据库。**
//   一节课程 = content/<dir>/ 一个目录，里面是 meta.json / lesson.md / quiz.json / exercise/
//   好处：git diff 就是学习记录；用编辑器或脚本批量生成内容；迁移/备份就是把目录拷走。
//   代价：不能在线编辑（故意的——这是学习平台，不是 CMS）。
//
// 安全要点：quiz 的答案和 exercise 的 tests.py **永远不下发到前端**。
//   前端拿不到答案，作弊就不需要靠自觉来防。

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

// Question 一道自测题。
type Question struct {
	ID      string   `json:"id"`
	Type    string   `json:"type"` // choice | text
	Prompt  string   `json:"prompt"`
	Options []string `json:"options,omitempty"`
	Answer  string   `json:"answer,omitempty"`  // choice: "A"/"B"...；text: 参考答案
	Explain string   `json:"explain,omitempty"` // 答完才下发
}

// ExerciseCase 是一条不含答案的测试用例摘要（仅展示用例名与输入概要）。
type ExerciseCase struct {
	Name  string `json:"name"`
	Input string `json:"input,omitempty"`
}

// Exercise 一次编码练习。
type Exercise struct {
	Language string         `json:"language"`
	Editable []string       `json:"editable"`        // 学生能改的文件，同时是路径白名单
	Timeout  int            `json:"timeout_sec"`     // 容器超时，0 表示用默认值
	Tests    string         `json:"-"`               // tests.py 的内容，只留在服务端
	Entry    string         `json:"entry"`           // 从哪个文件开始跑，默认 tests.py
	Cases    []ExerciseCase `json:"cases,omitempty"` // 脱敏后的输入用例列表
}

// ReviewItem 是一道服务端判分的代码审视题；答案字段仅留在 raw Lesson 中。
type ReviewItem struct {
	ID         string   `json:"id"`
	Title      string   `json:"title"`
	SourceRef  string   `json:"source_ref"`
	Scenario   string   `json:"scenario"`
	StartLine  int      `json:"start_line"`
	Code       string   `json:"code"`
	Categories []string `json:"categories"`
	BugLines   []int    `json:"bug_lines,omitempty"`
	Category   string   `json:"category,omitempty"`
	Trigger    string   `json:"trigger,omitempty"`
	Impact     string   `json:"impact,omitempty"`
	Fix        string   `json:"fix,omitempty"`
}

func (r ReviewItem) prompt() ReviewItem {
	r.BugLines = nil
	r.Category = ""
	r.Trigger = ""
	r.Impact = ""
	r.Fix = ""
	return r
}

// Lesson 一节课程（对外的视图）。
type Lesson struct {
	ID       string       `json:"id"`
	Title    string       `json:"title"`
	Order    int          `json:"order"`
	Tags     []string     `json:"tags,omitempty"`
	Category string       `json:"category,omitempty"` // meta.json 给的默认归类
	Summary  string       `json:"summary,omitempty"`
	Markdown string       `json:"markdown,omitempty"`
	Quiz     []Question   `json:"quiz,omitempty"`
	Review   []ReviewItem `json:"review,omitempty"`
	Exercise *Exercise    `json:"exercise,omitempty"`

	// 运行时字段，不参与 JSON
	dir    string
	quiz   []Question // 带答案的副本，只给服务端用
	review []ReviewItem
}

// stub 是列表接口用的瘦身版：不带讲义正文，省带宽。
func (l *Lesson) stub() Lesson {
	c := *l
	c.Markdown = ""
	c.Review = make([]ReviewItem, len(l.review))
	for i, r := range l.review {
		c.Review[i] = r.prompt()
	}
	// 自测题只下发题干和选项，不下发答案
	if len(l.Quiz) > 0 {
		qs := make([]Question, len(l.Quiz))
		for i, q := range l.Quiz {
			qs[i] = Question{ID: q.ID, Type: q.Type, Prompt: q.Prompt, Options: q.Options}
		}
		c.Quiz = qs
	}
	if l.Exercise != nil {
		e := *l.Exercise
		e.Tests = ""
		if l.Exercise.Editable != nil {
			e.Editable = append([]string(nil), l.Exercise.Editable...)
		}
		if l.Exercise.Cases != nil {
			e.Cases = append([]ExerciseCase(nil), l.Exercise.Cases...)
		}
		c.Exercise = &e
	}
	return c
}

// LessonStore 管理 content/ 目录，支持热重载（改完 md 刷页面即可）。
type LessonStore struct {
	mu   sync.RWMutex
	dir  string
	byID map[string]*Lesson

	lessons []*Lesson

	// 热重载节流：最多每秒扫一次目录，避免每个请求都读一遍文件。
	reloadMu   sync.Mutex
	lastReload time.Time
}

func NewLessonStore(dir string) *LessonStore {
	return &LessonStore{dir: dir, byID: map[string]*Lesson{}}
}

// MaybeReload 让"改完讲义刷页面就能看到、删掉目录就不见了"成立。
// 调用方（HTTP 处理函数）不需要关心细节，最多多花 1ms 读几个小文件。
func (s *LessonStore) MaybeReload() {
	s.reloadMu.Lock()
	defer s.reloadMu.Unlock()
	if time.Since(s.lastReload) < time.Second {
		return
	}
	s.lastReload = time.Now()
	_ = s.Reload()
}

func (s *LessonStore) Reload() error {
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return err
	}
	var out []*Lesson
	for _, e := range entries {
		if !e.IsDir() || strings.HasPrefix(e.Name(), ".") {
			continue
		}
		l, err := loadLesson(filepath.Join(s.dir, e.Name()), e.Name())
		if err != nil {
			return fmt.Errorf("加载 %s: %w", e.Name(), err)
		}
		out = append(out, l)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Order != out[j].Order {
			return out[i].Order < out[j].Order
		}
		return out[i].ID < out[j].ID
	})
	byID := make(map[string]*Lesson, len(out))
	for _, l := range out {
		byID[l.ID] = l
	}
	s.mu.Lock()
	s.lessons, s.byID = out, byID
	s.mu.Unlock()
	return nil
}

func loadLesson(dir, name string) (*Lesson, error) {
	l := &Lesson{ID: name, dir: dir}

	if b, err := os.ReadFile(filepath.Join(dir, "meta.json")); err == nil {
		if err := json.Unmarshal(b, l); err != nil {
			return nil, fmt.Errorf("meta.json 解析失败: %w", err)
		}
		if l.ID == "" {
			l.ID = name
		}
	}
	l.dir = dir

	if b, err := os.ReadFile(filepath.Join(dir, "lesson.md")); err == nil {
		l.Markdown = string(b)
	} else if !os.IsNotExist(err) {
		return nil, err
	}

	if b, err := os.ReadFile(filepath.Join(dir, "quiz.json")); err == nil {
		if err := json.Unmarshal(b, &l.quiz); err != nil {
			return nil, fmt.Errorf("quiz.json 解析失败: %w", err)
		}
		for i := range l.quiz {
			if l.quiz[i].ID == "" {
				l.quiz[i].ID = fmt.Sprintf("q%d", i+1)
			}
		}
		l.Quiz = l.quiz // 对外视图；stub()/Get 会剥掉答案
	}

	if b, err := os.ReadFile(filepath.Join(dir, "review.json")); err == nil {
		if err := json.Unmarshal(b, &l.review); err != nil {
			return nil, fmt.Errorf("review.json 解析失败: %w", err)
		}
		l.Review = l.review
	} else if !os.IsNotExist(err) {
		return nil, err
	}

	exDir := filepath.Join(dir, "exercise")
	if st, err := os.Stat(exDir); err == nil && st.IsDir() {
		ex := &Exercise{Language: "python", Entry: "tests.py"}
		if b, err := os.ReadFile(filepath.Join(exDir, "exercise.json")); err == nil {
			if err := json.Unmarshal(b, ex); err != nil {
				return nil, fmt.Errorf("exercise.json 解析失败: %w", err)
			}
		}
		if strings.TrimSpace(ex.Language) == "" {
			ex.Language = "python"
		}
		if strings.TrimSpace(ex.Entry) == "" {
			ex.Entry = "tests.py"
		}
		if ex.Timeout <= 0 {
			if strings.EqualFold(strings.TrimSpace(ex.Language), "ascendc") {
				ex.Timeout = 35
			} else {
				ex.Timeout = 20
			}
		}
		if b, err := os.ReadFile(filepath.Join(exDir, "tests.py")); err == nil {
			ex.Tests = string(b)
			ex.Cases = extractExerciseCases(ex.Tests)
		}
		if len(ex.Editable) == 0 {
			if strings.EqualFold(strings.TrimSpace(ex.Language), "ascendc") {
				ex.Editable = []string{"kernel.cpp"}
			} else {
				ex.Editable = []string{"solution.py"}
			}
		}
		l.Exercise = ex
	}
	return l, nil
}

// List 返回课程列表（无正文、无答案）。
func (s *LessonStore) List() []Lesson {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]Lesson, 0, len(s.lessons))
	for _, l := range s.lessons {
		out = append(out, l.stub())
	}
	return out
}

// Get 返回带正文的课程，但自测题仍然剥掉答案。
func (s *LessonStore) Get(id string) (*Lesson, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	l, ok := s.byID[id]
	if !ok {
		return nil, false
	}
	c := *l
	c.Markdown = l.Markdown
	c.Review = make([]ReviewItem, len(l.review))
	for i, r := range l.review {
		c.Review[i] = r.prompt()
	}
	if len(l.quiz) > 0 {
		qs := make([]Question, len(l.quiz))
		// 注意：这里连 Explain 都不给——解析里往往已经把答案说破了，只能判完再下发
		for i, q := range l.quiz {
			qs[i] = Question{ID: q.ID, Type: q.Type, Prompt: q.Prompt, Options: q.Options}
		}
		c.Quiz = qs
	}
	if l.Exercise != nil {
		e := *l.Exercise
		e.Tests = ""
		if l.Exercise.Editable != nil {
			e.Editable = append([]string(nil), l.Exercise.Editable...)
		}
		if l.Exercise.Cases != nil {
			e.Cases = append([]ExerciseCase(nil), l.Exercise.Cases...)
		}
		c.Exercise = &e
	}
	return &c, true
}

// raw 取原始课程（含答案与测试），只给服务端内部用。
func (s *LessonStore) raw(id string) (*Lesson, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	l, ok := s.byID[id]
	return l, ok
}

// starter 读取练习的起始代码，供前端预填编辑器。
func (l *Lesson) starter() map[string]string {
	files := map[string]string{}
	if l.Exercise == nil {
		return files
	}
	for _, name := range l.Exercise.Editable {
		if name == "" || strings.ContainsAny(name, `/\`) || strings.Contains(name, "..") {
			continue
		}
		p := filepath.Join(l.dir, "exercise", name)
		if b, err := os.ReadFile(p); err == nil {
			files[name] = string(b)
		}
	}
	return files
}

var (
	rePyDef          = regexp.MustCompile(`^def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(`)
	rePyRunCallD     = regexp.MustCompile(`^\s*run\(\s*"([^"]*)"\s*,\s*(.+?)\s*\)\s*$`)
	rePyRunCallS     = regexp.MustCompile(`^\s*run\(\s*'([^']*)'\s*,\s*(.+?)\s*\)\s*$`)
	rePyTestsTupleD  = regexp.MustCompile(`^\s*\(\s*"([^"]*)"\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*,?\s*$`)
	rePyTestsTupleS  = regexp.MustCompile(`^\s*\(\s*'([^']*)'\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*,?\s*$`)
	rePyRunCaseCall      = regexp.MustCompile(`run_case\(\s*["']([^"']+)["']`)
	reCppOfficialRunCase = regexp.MustCompile(`^\s*ok\s*&=\s*run_case\(\s*"([^"]+)"\s*(?:,\s*([^;)]+))?\)\s*;`)
	reCppRunCaseSig      = regexp.MustCompile(`static\s+bool\s+run_case\s*\(\s*const\s+char\s*\*\s*\w+\s*,\s*([^)]+)\)`)
	reCppCaseBranch  = regexp.MustCompile(`(?:else\s+)?if\s*\(\s*cname\s*==\s*"([^"]+)"\s*\)`)
	reCppUintAssign  = regexp.MustCompile(`\b(?:uint32_t|int32_t|size_t|int|uint64_t)\s+(N|M|K|E|B|T|D|H|S|Bc|Br|blocks|aicBlocks|tileLen|tileM|tileN|tileK|rows|cols|numBlocks|seqLen|batch|headDim)\s*=\s*([0-9]+)[uUlL]*\s*;`)
	reCppRunCallArgs = regexp.MustCompile(`\brun_[a-zA-Z0-9_]*case\s*\(([^;]+)\);`)
	reIdentOnly      = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)
	reUnsafeCaseWord = regexp.MustCompile(`(?i)\b(assert|equal|expect|expected|raises|want|assert_array_equal|assert_allclose|assert_raises)\b`)
)

// extractExerciseCases 从 tests.py 中提取不含答案的测试用例名与输入参数摘要。
// 安全原则：绝不返回期望值、断言语句或完整测试脚本源码。
func extractExerciseCases(testsPy string) []ExerciseCase {
	if strings.TrimSpace(testsPy) == "" {
		return nil
	}
	norm := strings.ReplaceAll(testsPy, "\r\n", "\n")
	lines := strings.Split(norm, "\n")

	defs := parsePyDefs(lines)
	harness := parseHarnessCases(norm)

	var out []ExerciseCase
	inTestsList := false
	seen := map[string]bool{}

	appendCase := func(name, expr string) {
		name = strings.TrimSpace(name)
		if name == "" {
			return
		}
		key := name + "|" + expr
		if seen[key] {
			return
		}
		seen[key] = true
		input := summarizeCaseInput(strings.TrimSpace(expr), defs, harness)
		out = append(out, ExerciseCase{Name: name, Input: input})
	}

	for _, ln := range lines {
		trimmed := strings.TrimSpace(ln)
		if strings.HasPrefix(trimmed, "#") || strings.HasPrefix(trimmed, "def run(") {
			continue
		}
		if m := rePyRunCallD.FindStringSubmatch(ln); m != nil {
			appendCase(m[1], m[2])
			continue
		}
		if m := rePyRunCallS.FindStringSubmatch(ln); m != nil {
			appendCase(m[1], m[2])
			continue
		}
		if strings.HasPrefix(trimmed, "tests = [") || strings.HasPrefix(trimmed, "tests=[") {
			inTestsList = true
			continue
		}
		if inTestsList {
			if strings.HasPrefix(trimmed, "]") {
				inTestsList = false
				continue
			}
			if m := rePyTestsTupleD.FindStringSubmatch(ln); m != nil {
				appendCase(m[1], m[2])
				continue
			}
			if m := rePyTestsTupleS.FindStringSubmatch(ln); m != nil {
				appendCase(m[1], m[2])
			}
		}
	}
	if len(out) == 0 {
		var paramNames []string
		if sm := reCppRunCaseSig.FindStringSubmatch(norm); sm != nil {
			for _, part := range strings.Split(sm[1], ",") {
				toks := strings.Fields(strings.TrimSpace(part))
				if len(toks) > 0 {
					paramNames = append(paramNames, strings.TrimLeft(toks[len(toks)-1], "*&"))
				}
			}
		}
		for _, ln := range lines {
			m := reCppOfficialRunCase.FindStringSubmatch(ln)
			if m == nil {
				continue
			}
			name := strings.TrimSpace(m[1])
			if name == "" {
				continue
			}
			rawArgs := strings.TrimSpace(m[2])
			key := name + "|" + rawArgs
			if seen[key] {
				continue
			}
			seen[key] = true
			input := ""
			if rawArgs != "" {
				args := strings.Split(rawArgs, ",")
				if len(paramNames) == len(args) {
					parts := make([]string, 0, len(args))
					for i, a := range args {
						parts = append(parts, paramNames[i]+"="+strings.TrimSpace(a))
					}
					input = sanitizeCaseInput(strings.Join(parts, ", "))
				} else {
					input = sanitizeCaseInput(rawArgs)
				}
			}
			out = append(out, ExerciseCase{Name: name, Input: input})
		}
	}
	return out
}

func parsePyDefs(lines []string) map[string][]string {
	defs := map[string][]string{}
	cur := ""
	for _, ln := range lines {
		if m := rePyDef.FindStringSubmatch(ln); m != nil {
			cur = m[1]
			defs[cur] = nil
			continue
		}
		if cur != "" {
			if strings.TrimSpace(ln) == "" {
				continue
			}
			if !strings.HasPrefix(ln, " ") && !strings.HasPrefix(ln, "\t") {
				cur = ""
				continue
			}
			defs[cur] = append(defs[cur], strings.TrimSpace(ln))
		}
	}
	return defs
}

func parseHarnessCases(src string) map[string]string {
	idx := strings.Index(src, "HARNESS_CPP")
	if idx < 0 {
		return nil
	}
	h := src[idx:]
	matches := reCppCaseBranch.FindAllStringSubmatchIndex(h, -1)
	if len(matches) == 0 {
		return nil
	}
	out := map[string]string{}
	for i, loc := range matches {
		cname := h[loc[2]:loc[3]]
		bodyStart := loc[1]
		bodyEnd := len(h)
		if i+1 < len(matches) {
			bodyEnd = matches[i+1][0]
		}
		body := h[bodyStart:bodyEnd]
		if cut := strings.Index(body, "} else {"); cut >= 0 {
			body = body[:cut]
		}
		var parts []string
		seenVar := map[string]bool{}
		for _, vm := range reCppUintAssign.FindAllStringSubmatch(body, -1) {
			k, v := vm[1], vm[2]
			if !seenVar[k] {
				seenVar[k] = true
				parts = append(parts, k+"="+v)
			}
			if len(parts) >= 5 {
				break
			}
		}
		if len(parts) < 3 {
			if rm := reCppRunCallArgs.FindStringSubmatch(body); rm != nil {
				args := splitTopLevelArgs(rm[1])
				for _, a := range args {
					a = strings.TrimSpace(a)
					if isSimpleNumericToken(a) && len(parts) < 5 {
						parts = append(parts, a)
					}
				}
			}
		}
		if len(parts) > 0 {
			out[cname] = strings.Join(parts, ", ")
		} else {
			out[cname] = "case=" + cname
		}
	}
	return out
}

func isSimpleNumericToken(s string) bool {
	if s == "" {
		return false
	}
	if strings.HasPrefix(s, "0x") || strings.HasPrefix(s, "0X") {
		if len(s) == 2 {
			return false
		}
		for _, r := range s[2:] {
			if !((r >= '0' && r <= '9') || (r >= 'a' && r <= 'f') || (r >= 'A' && r <= 'F')) {
				return false
			}
		}
		return true
	}
	hasDigit := false
	for i, r := range s {
		if r >= '0' && r <= '9' {
			hasDigit = true
			continue
		}
		if r == '.' || (r == '-' && i == 0) {
			continue
		}
		if (r == 'u' || r == 'U' || r == 'f' || r == 'F' || r == 'l' || r == 'L') && i == len(s)-1 && hasDigit {
			continue
		}
		return false
	}
	return hasDigit
}

func summarizeCaseInput(expr string, defs map[string][]string, harness map[string]string) string {
	if expr == "" {
		return ""
	}
	if m := rePyRunCaseCall.FindStringSubmatch(expr); m != nil {
		cname := m[1]
		if v, ok := harness[cname]; ok && v != "" {
			return truncateRunes(v, 140)
		}
		return "case=" + cname
	}
	if strings.HasPrefix(expr, "lambda:") {
		body := strings.TrimSpace(strings.TrimPrefix(expr, "lambda:"))
		cleaned := stripAssertWrapperFirstArg(body)
		return sanitizeCaseInput(cleaned)
	}
	if reIdentOnly.MatchString(expr) {
		body, ok := defs[expr]
		if !ok {
			return ""
		}
		var picked []string
		for _, ln := range body {
			if ln == "" || strings.HasPrefix(ln, "#") {
				continue
			}
			low := strings.ToLower(ln)
			if strings.HasPrefix(low, "print(") ||
				strings.HasPrefix(low, "global ") ||
				strings.HasPrefix(low, "import ") ||
				strings.HasPrefix(low, "from ") ||
				strings.HasPrefix(low, "def ") ||
				strings.HasPrefix(low, "class ") ||
				strings.HasPrefix(low, "try:") ||
				strings.HasPrefix(low, "except") ||
				strings.HasPrefix(low, "else:") ||
				strings.HasPrefix(low, "return ") ||
				strings.HasPrefix(low, "with ") ||
				strings.HasPrefix(low, "raise ") ||
				strings.HasPrefix(low, "assert ") ||
				low == "pass" {
				continue
			}
			if reUnsafeCaseWord.MatchString(ln) {
				if first := stripAssertWrapperFirstArg(ln); first != "" && first != ln {
					if safe := sanitizeCaseInput(first); safe != "" {
						picked = append(picked, safe)
						if len(picked) >= 2 {
							break
						}
					}
				}
				continue
			}
			if strings.Contains(ln, "want") || strings.Contains(ln, "expected") || strings.Contains(ln, "==") || strings.Contains(ln, "error") {
				continue
			}
			if safe := sanitizeCaseInput(ln); safe != "" {
				picked = append(picked, safe)
				if len(picked) >= 2 {
					break
				}
			}
		}
		if len(picked) > 0 {
			return truncateRunes(strings.Join(picked, " · "), 140)
		}
		return ""
	}
	return sanitizeCaseInput(stripAssertWrapperFirstArg(expr))
}

func stripAssertWrapperFirstArg(s string) string {
	s = strings.TrimSpace(s)
	wrappers := []string{
		"np.testing.assert_array_equal(",
		"np.testing.assert_allclose(",
		"assert_array_equal(",
		"assert_allclose(",
		"equal(",
	}
	for _, w := range wrappers {
		if strings.HasPrefix(s, w) && strings.HasSuffix(s, ")") {
			inner := s[len(w) : len(s)-1]
			args := splitTopLevelArgs(inner)
			if len(args) >= 1 {
				return strings.TrimSpace(args[0])
			}
		}
	}
	return s
}

func splitTopLevelArgs(s string) []string {
	var args []string
	depth := 0
	start := 0
	var quote byte
	for i := 0; i < len(s); i++ {
		c := s[i]
		if quote != 0 {
			if c == '\\' && i+1 < len(s) {
				i++
				continue
			}
			if c == quote {
				quote = 0
			}
			continue
		}
		switch c {
		case '\'', '"':
			quote = c
		case '(', '[', '{':
			depth++
		case ')', ']', '}':
			if depth > 0 {
				depth--
			}
		case ',':
			if depth == 0 {
				args = append(args, s[start:i])
				start = i + 1
			}
		}
	}
	if start <= len(s) {
		args = append(args, s[start:])
	}
	return args
}

func sanitizeCaseInput(s string) string {
	s = strings.TrimSpace(strings.TrimRight(s, ",;"))
	if s == "" {
		return ""
	}
	if reUnsafeCaseWord.MatchString(s) || strings.Contains(s, "==") {
		return ""
	}
	return truncateRunes(s, 140)
}

func truncateRunes(s string, max int) string {
	r := []rune(s)
	if len(r) <= max {
		return s
	}
	return string(r[:max-1]) + "…"
}
