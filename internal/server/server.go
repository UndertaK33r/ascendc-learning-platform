package server

// 学习平台的主程序：HTTP 服务 + 六个 API + 一个单页前端。
//
// 目录约定：
//   content/   课程（文件即内容，可 git 版本化）
//   data/      进度与临时目录（不在版本库里）
//   web/       前端（编译时用 go:embed 打进二进制）
//   sandbox/   判题用的容器镜像定义
//
// 端口默认 8788，避开 GPU 监控板的 8080。

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io/fs"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"learnplatform/web"
)

type Server struct {
	sourceDir  string
	labDir     string
	cannLabDir string
	mediaDir   string
	lessons    *LessonStore
	prog       *ProgressStore
	sandbox    *Sandbox

	// noSandbox = 只读模式：点「运行测试」直接拒绝，不起容器。
	// 放在 Server 上是因为 handleRun 也要看它，
	// 光在 main 里跳过启动检查是不够的（那只是不检查，判题照跑）。
	noSandbox bool

	// AI 客户端可以在运行期被页面上的「设置」整体替换，
	// 所以不能像其他字段一样裸指针读——用读写锁包一层。
	aiMu         sync.RWMutex
	ai           *AIClient
	aiCfgPath    string
	aiKeyCleared bool

	cats  *CategoryStore
	chats *ChatStore
}

func (s *Server) getAI() *AIClient {
	s.aiMu.RLock()
	defer s.aiMu.RUnlock()
	return s.ai
}

func (s *Server) getAIKeyCleared() bool {
	s.aiMu.RLock()
	defer s.aiMu.RUnlock()
	return s.aiKeyCleared
}

func (s *Server) setAI(c *AIClient) {
	s.aiMu.Lock()
	s.ai = c
	s.aiMu.Unlock()
}

func (s *Server) setAIState(c *AIClient, keyCleared bool) {
	s.aiMu.Lock()
	s.ai = c
	s.aiKeyCleared = keyCleared
	s.aiMu.Unlock()
}

func Run() {
	var (
		addr      = flag.String("addr", "127.0.0.1:8789", "监听地址（默认 8789，方便与原版 8788 并行对比）")
		contentD  = flag.String("content", "content", "课程目录")
		dataD     = flag.String("data", "data", "数据目录（进度、临时文件）")
		image     = flag.String("image", "learn-py:3.11", "判题镜像")
		cannImage = flag.String("cann-image", "cann-cpu-sim:8.5.0", "官方 CANN CPU/camodel 镜像")
		aiKey     = flag.String("ai-key", os.Getenv("DEEPSEEK_API_KEY"), "AI Key（默认读环境变量）")
		aiBase    = flag.String("ai-base", envOr("AI_BASE_URL", "https://api.deepseek.com"), "OpenAI 兼容端点")
		aiModel   = flag.String("ai-model", envOr("AI_MODEL", "deepseek-chat"), "模型名")
		timeoutS  = flag.Int("timeout", 20, "单次判题超时（秒）")
		noSandbox = flag.Bool("no-sandbox", false, "只读模式：禁用容器判题")
	)
	flag.Parse()

	ls := NewLessonStore(*contentD)
	if err := ls.Reload(); err != nil {
		log.Fatalf("加载课程失败: %v", err)
	}
	n := len(ls.List())
	if n == 0 {
		log.Printf("警告：%s 里没有课程", *contentD)
	}

	ps, err := NewProgressStore(filepath.Join(*dataD, "progress.json"))
	if err != nil {
		log.Fatalf("加载进度失败: %v", err)
	}

	sbx := NewSandbox(*image, filepath.Join(*dataD, "tmp"), *timeoutS)
	sbx.CannImage = *cannImage
	if !*noSandbox {
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		if err := sbx.Available(ctx); err != nil {
			log.Printf("⚠️  判题不可用：%v", err)
		} else {
			log.Printf("✅ 判题沙箱就绪（镜像 %s）", *image)
		}
		if err := sbx.CannAvailable(ctx); err != nil {
			log.Printf("⚠️  官方 CANN 引擎不可用：%v", err)
		} else {
			log.Printf("✅ 官方 CANN 引擎就绪（镜像 %s）", *cannImage)
		}
		cancel()

		// 清掉上次进程被杀时留下的容器——它们在后台白烧 CPU。
		// （正常退出的容器由 --rm 收拾，只有强杀才会漏。）
		if n := sbx.CleanupStaleContainers(context.Background()); n > 0 {
			log.Printf("🧹 清理了 %d 个上次残留的判题容器", n)
		}
	}

	// 配置优先级：data/config.json > 启动参数/环境变量 > 内置默认。
	// 文件优先是有意的：页面上改完就该生效，而不是"重启又变回去"。
	cfgPath := filepath.Join(*dataD, "config.json")
	fileCfg, ferr := LoadAIConfig(cfgPath)
	if ferr != nil {
		log.Printf("⚠️  读取 %s 失败，忽略：%v", cfgPath, ferr)
	}
	cfg, src := resolveStartupAIConfig(*aiBase, *aiModel, *aiKey, fileCfg)

	catsPath := filepath.Join(*dataD, "categories.json")
	cats, err := NewCategoryStore(catsPath)
	if err != nil {
		log.Fatalf("加载分类失败: %v", err)
	}

	chatsPath := filepath.Join(*dataD, "chats.json")
	chats, err := NewChatStore(chatsPath)
	if err != nil {
		log.Fatalf("加载 AI 历史会话失败: %v", err)
	}

	s := &Server{lessons: ls, prog: ps, sandbox: sbx, aiCfgPath: cfgPath, cats: cats, chats: chats, noSandbox: *noSandbox}
	initAI := NewAIClient(cfg.BaseURL, cfg.APIKey, cfg.Model)
	initAI.ReasoningEffort = cfg.ReasoningEffort
	initAI.ContextWindow = cfg.ContextWindow
	s.setAIState(initAI, cfg.KeyCleared)
	if s.ai.Enabled() {
		log.Printf("✅ AI 助教已启用：%s @ %s（来源：%s）", cfg.Model, cfg.BaseURL, src)
	} else {
		log.Printf("ℹ️  AI 未启用（页面左下角「设置」里填 Key 即可，无需重启）")
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/health", s.handleHealth)
	mux.HandleFunc("GET /api/sources", s.handleSources)
	mux.HandleFunc("GET /api/source/{name}", s.handleSource)
	mux.HandleFunc("POST /api/review/check", s.handleReviewCheck)
	mux.HandleFunc("GET /api/lessons", s.handleLessons)
	mux.HandleFunc("GET /api/lessons/{id}", s.handleLesson)
	mux.HandleFunc("POST /api/category", s.handleSetCategory)
	mux.HandleFunc("GET /api/progress", s.handleProgress)
	mux.HandleFunc("POST /api/progress", s.handleSaveProgress)
	mux.HandleFunc("POST /api/run", s.handleRun)
	mux.HandleFunc("GET /api/lab/templates", s.handleLabTemplates)
	mux.HandleFunc("POST /api/lab/run", s.handleLabRun)
	mux.HandleFunc("POST /api/quiz/check", s.handleQuizCheck)
	mux.HandleFunc("POST /api/ask", s.handleAsk)
	mux.HandleFunc("POST /api/ask/stream", s.handleAskStream)
	mux.HandleFunc("GET /api/chats", s.handleListChats)
	mux.HandleFunc("PUT /api/chats/{id}", s.handleUpsertChat)
	mux.HandleFunc("DELETE /api/chats/{id}", s.handleDeleteChat)
	mux.HandleFunc("GET /api/config", s.handleGetConfig)
	mux.HandleFunc("POST /api/config", s.handleSetConfig)
	mux.HandleFunc("POST /api/config/test", s.handleTestConfig)
	mux.HandleFunc("POST /api/config/models", s.handleListModels)
	mux.HandleFunc("GET /media/{path...}", s.handleMedia)

	sub, _ := fs.Sub(web.DistFS, "dist")
	fileServer := http.FileServer(http.FS(sub))
	mux.Handle("GET /", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p := strings.TrimPrefix(r.URL.Path, "/")
		if p == "" {
			fileServer.ServeHTTP(w, r)
			return
		}
		if _, err := fs.Stat(sub, p); err == nil {
			fileServer.ServeHTTP(w, r)
			return
		}
		// SPA fallback
		r2 := r.Clone(r.Context())
		r2.URL.Path = "/"
		fileServer.ServeHTTP(w, r2)
	}))

	log.Printf("🚀 http://%s  （%d 节课程）", *addr, n)
	srv := &http.Server{
		Addr:              *addr,
		Handler:           logRequests(mux),
		ReadHeaderTimeout: 10 * time.Second,
	}
	if err := srv.ListenAndServe(); err != nil {
		log.Fatal(err)
	}
}

func envOr(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

// logRequests 只打印 API 调用，静态资源太吵。
func logRequests(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/") {
			start := time.Now()
			next.ServeHTTP(w, r)
			log.Printf("%s %s (%s)", r.Method, r.URL.Path, time.Since(start).Round(time.Millisecond))
			return
		}
		next.ServeHTTP(w, r)
	})
}

// ---------------------------------------------------------------------------
// 响应工具
// ---------------------------------------------------------------------------

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(v)
}

func writeErr(w http.ResponseWriter, code int, format string, a ...any) {
	writeJSON(w, code, map[string]string{"error": fmt.Sprintf(format, a...)})
}

func decode[T any](w http.ResponseWriter, r *http.Request) (T, bool) {
	var v T
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 2<<20)).Decode(&v); err != nil {
		writeErr(w, 400, "请求体解析失败: %v", err)
		return v, false
	}
	return v, true
}

// ---------------------------------------------------------------------------
// GET /api/health
// ---------------------------------------------------------------------------

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	sbxErr := "ok"
	cannErr := "ok"
	switch {
	case s.noSandbox:
		sbxErr = "disabled"
		cannErr = "disabled"
	case s.sandbox == nil:
		sbxErr = "判题沙箱未初始化"
		cannErr = "判题沙箱未初始化"
	default:
		ctx, cancel := context.WithTimeout(r.Context(), 8*time.Second)
		defer cancel()
		if err := s.sandbox.Available(ctx); err != nil {
			sbxErr = err.Error()
		}
		if err := s.sandbox.CannAvailable(ctx); err != nil {
			cannErr = err.Error()
		}
	}
	ai := s.getAI()
	aiEnabled := ai != nil && ai.Enabled()
	aiModel, aiBase := "", ""
	if ai != nil {
		aiModel, aiBase = ai.Model, ai.BaseURL
	}
	lessonCount := 0
	if s.lessons != nil {
		lessonCount = len(s.lessons.List())
	}
	writeJSON(w, 200, map[string]any{
		"ok":           true,
		"lessons":      lessonCount,
		"sandbox":      sbxErr,
		"cann_sandbox": cannErr,
		"ai":           aiEnabled,
		"ai_model":     aiModel,
		"ai_base":      aiBase,
	})
}

// ---------------------------------------------------------------------------
// GET /api/lessons  |  GET /api/lessons/{id}
// ---------------------------------------------------------------------------

func (s *Server) handleLessons(w http.ResponseWriter, r *http.Request) {
	s.lessons.MaybeReload()
	list := s.lessons.List()
	for i := range list {
		list[i].Category = s.resolveCategory(list[i].ID, list[i].Category)
	}
	writeJSON(w, 200, map[string]any{
		"lessons":  list,
		"progress": s.prog.Snapshot(),
	})
}

// resolveCategory 决定一节课最终显示在哪个分组：
// data/categories.json 的手动归类 > meta.json 的默认归类 > "未分类"。
func (s *Server) resolveCategory(id, fallback string) string {
	if ov, ok := s.cats.Get(id); ok && ov != "" {
		return ov
	}
	if c := strings.TrimSpace(fallback); c != "" {
		return c
	}
	return "未分类"
}

func (s *Server) handleLesson(w http.ResponseWriter, r *http.Request) {
	s.lessons.MaybeReload()
	id := r.PathValue("id")
	l, ok := s.lessons.Get(id)
	if !ok {
		writeErr(w, 404, "没有这节课: %s", id)
		return
	}
	l.Category = s.resolveCategory(l.ID, l.Category)
	raw, _ := s.lessons.raw(id)
	resp := map[string]any{"lesson": l}
	if raw != nil && raw.Exercise != nil {
		resp["starter"] = raw.starter()
	}
	// 上次写的代码优先于起始代码；同时仅对已作答过的 Quiz / Review 题回传已解锁解析（未答题目严格剥离）
	if p := s.prog.Snapshot()[id]; p != nil {
		if len(p.Code) > 0 {
			saved := p.Code
			if raw != nil && raw.Exercise != nil && strings.EqualFold(raw.Exercise.Language, "ascendc") {
				allowed := make(map[string]bool, len(raw.Exercise.Editable))
				for _, fn := range raw.Exercise.Editable {
					allowed[fn] = true
				}
				filtered := make(map[string]string, len(p.Code))
				for fn, src := range p.Code {
					if len(allowed) > 0 && !allowed[fn] {
						continue
					}
					if strings.Contains(src, "ascendc_sim.h") || strings.Contains(src, "AscendSim::") {
						continue
					}
					filtered[fn] = src
				}
				saved = filtered
			}
			if len(saved) > 0 {
				resp["saved"] = saved
			}
		}
		if raw != nil && len(raw.quiz) > 0 && len(p.Quiz) > 0 {
			quizRes := map[string]map[string]any{}
			for _, q := range raw.quiz {
				ans, answered := p.Quiz[q.ID]
				if !answered || strings.TrimSpace(ans.Answer) == "" {
					continue
				}
				entry := map[string]any{
					"id":      q.ID,
					"answer":  ans.Answer,
					"correct": ans.Correct,
					"explain": q.Explain,
				}
				if q.Type == "choice" {
					if ans.Correct != nil && !*ans.Correct {
						entry["expected"] = q.Answer
					}
				} else {
					entry["expected"] = q.Answer
				}
				quizRes[q.ID] = entry
			}
			if len(quizRes) > 0 {
				resp["quiz_results"] = quizRes
			}
		}
		if raw != nil && len(raw.review) > 0 && len(p.Review) > 0 {
			reviewRes := map[string]map[string]any{}
			for _, item := range raw.review {
				ans, submitted := p.Review[item.ID]
				if !submitted {
					continue
				}
				reviewRes[item.ID] = map[string]any{
					"id":                item.ID,
					"selected_lines":    ans.SelectedLines,
					"category":          ans.Category,
					"line_correct":      ans.LineCorrect,
					"cat_correct":       ans.CatCorrect,
					"passed":            ans.Passed,
					"expected_lines":    item.BugLines,
					"expected_category": item.Category,
					"trigger":           item.Trigger,
					"impact":            item.Impact,
					"fix":               item.Fix,
				}
			}
			if len(reviewRes) > 0 {
				resp["review_results"] = reviewRes
			}
		}
	}
	writeJSON(w, 200, resp)
}

// ---------------------------------------------------------------------------
// GET /api/progress  |  POST /api/progress
// ---------------------------------------------------------------------------

func (s *Server) handleProgress(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, 200, s.prog.Snapshot())
}

func (s *Server) handleSaveProgress(w http.ResponseWriter, r *http.Request) {
	s.lessons.MaybeReload()
	type req struct {
		LessonID string            `json:"lesson_id"`
		Status   string            `json:"status"`
		Files    map[string]string `json:"files"`
	}
	in, ok := decode[req](w, r)
	if !ok {
		return
	}
	l, ok := s.lessons.raw(in.LessonID)
	if !ok {
		writeErr(w, 404, "没有这节课: %s", in.LessonID)
		return
	}
	var bad string
	if in.Files != nil {
		bad = validateFiles(in.Files, l)
		if bad != "" {
			writeErr(w, 400, "%s", bad)
			return
		}
	}
	err := s.prog.Update(in.LessonID, func(p *LessonProgress) {
		if in.Status == "reading" || in.Status == "done" || in.Status == "todo" {
			p.Status = in.Status
		}
		for k, v := range in.Files {
			p.Code[k] = v
		}
	})
	if err != nil {
		writeErr(w, 500, "保存失败: %v", err)
		return
	}
	writeJSON(w, 200, map[string]any{"ok": true})
}

// ---------------------------------------------------------------------------
// POST /api/run —— 容器里跑测试
// ---------------------------------------------------------------------------

func (s *Server) handleRun(w http.ResponseWriter, r *http.Request) {
	s.lessons.MaybeReload()
	type req struct {
		LessonID string            `json:"lesson_id"`
		Files    map[string]string `json:"files"`
	}
	in, ok := decode[req](w, r)
	if !ok {
		return
	}
	l, ok := s.lessons.raw(in.LessonID)
	if !ok {
		writeErr(w, 404, "没有这节课: %s", in.LessonID)
		return
	}
	if l.Exercise == nil {
		writeErr(w, 400, "这节课没有编码练习")
		return
	}
	if s.noSandbox {
		writeErr(w, 503, "服务以只读模式启动（--no-sandbox），判题已禁用")
		return
	}
	if bad := validateFiles(in.Files, l); bad != "" {
		writeErr(w, 400, "%s", bad)
		return
	}
	if len(in.Files) == 0 {
		writeErr(w, 400, "没有提交任何文件")
		return
	}

	res := s.sandbox.RunWithOptions(r.Context(), in.Files, l.Exercise.Tests, RunOptions{
		Language: l.Exercise.Language,
		Timeout:  l.Exercise.Timeout,
	})

	// 无论成败都把代码存下来：下次打开接着写
	_ = s.prog.Update(in.LessonID, func(p *LessonProgress) {
		p.Runs++
		now := time.Now()
		p.LastRun = &now
		p.Passed = res.OK
		for k, v := range in.Files {
			p.Code[k] = v
		}
		if res.OK {
			p.Status = "done"
		} else if p.Status == "todo" {
			p.Status = "reading"
		}
	})
	writeJSON(w, 200, res)
}

// validateFiles 只允许练习声明的文件名，杜绝 ../../etc/passwd 这类路径穿越。
func validateFiles(files map[string]string, l *Lesson) string {
	if len(files) == 0 {
		return "" // 没东西要校验
	}
	// 这节课没有练习 → 没有任何文件是可编辑的。
	// 注意不能直接读 l.Exercise.Editable：l.Exercise 可能是 nil，
	// 那样会 panic（net/http 会 recover，但连接直接断掉，客户端拿不到任何响应）。
	if l.Exercise == nil {
		return "这节课没有编码练习，没有可提交的文件"
	}
	allowed := map[string]bool{}
	for _, f := range l.Exercise.Editable {
		allowed[f] = true
	}
	for name := range files {
		if !allowed[name] {
			return fmt.Sprintf("文件 %q 不在允许列表里（可编辑：%v）", name, l.Exercise.Editable)
		}
		if strings.ContainsAny(name, `/\`) || strings.Contains(name, "..") {
			return fmt.Sprintf("非法文件名: %q", name)
		}
	}
	return ""
}

// ---------------------------------------------------------------------------
// POST /api/quiz/check —— 服务端判分（答案永不下发）
// ---------------------------------------------------------------------------

func (s *Server) handleQuizCheck(w http.ResponseWriter, r *http.Request) {
	s.lessons.MaybeReload()
	type req struct {
		LessonID string            `json:"lesson_id"`
		Answers  map[string]string `json:"answers"`
	}
	in, ok := decode[req](w, r)
	if !ok {
		return
	}
	l, ok := s.lessons.raw(in.LessonID)
	if !ok {
		writeErr(w, 404, "没有这节课: %s", in.LessonID)
		return
	}

	type result struct {
		ID       string `json:"id"`
		Correct  *bool  `json:"correct"`            // nil = 主观题，无自动判定
		Expected string `json:"expected,omitempty"` // 参考答案（判完才给）
		Explain  string `json:"explain,omitempty"`
	}
	results := make([]result, 0, len(l.quiz))
	pass, total, answered := 0, 0, 0

	for _, q := range l.quiz {
		if q.Type == "choice" {
			total++
		}
		got := strings.TrimSpace(in.Answers[q.ID])
		if got == "" {
			continue // 没作答就不判、也不下发答案（否则空提交就能套出全部答案）
		}
		res := result{ID: q.ID, Explain: q.Explain}
		switch q.Type {
		case "choice":
			answered++
			correct := strings.EqualFold(got, strings.TrimSpace(q.Answer))
			res.Correct = &correct
			if correct {
				pass++
			} else {
				res.Expected = q.Answer
			}
		default: // text：主观题，只记录不判分，参考答案答完才给
			res.Expected = q.Answer
		}
		results = append(results, res)
	}

	var finalStatus string
	_ = s.prog.Update(in.LessonID, func(p *LessonProgress) {
		for _, res := range results {
			if ans := strings.TrimSpace(in.Answers[res.ID]); ans != "" {
				p.Quiz[res.ID] = QuizAnswer{Answer: ans, Correct: res.Correct, At: time.Now()}
			}
		}
		// 检查本课所有选择题（含历次作答）是否均已答对
		allChoicesCorrect := total > 0
		for _, q := range l.quiz {
			if q.Type != "choice" {
				continue
			}
			saved, ok := p.Quiz[q.ID]
			if !ok || saved.Correct == nil || !*saved.Correct {
				allChoicesCorrect = false
				break
			}
		}
		if allChoicesCorrect {
			if l.Exercise == nil {
				p.Status = "done"
			} else if p.Status == "todo" {
				p.Status = "reading"
			}
		} else if len(results) > 0 && p.Status == "todo" {
			p.Status = "reading"
		}
		finalStatus = p.Status
	})
	writeJSON(w, 200, map[string]any{
		"results":  results,
		"pass":     pass,
		"total":    total,
		"answered": answered,
		"status":   finalStatus,
	})
}

// handleReviewCheck reveals explanations only after a nonempty submission.
func (s *Server) handleReviewCheck(w http.ResponseWriter, r *http.Request) {
	type req struct {
		LessonID string `json:"lesson_id"`
		ReviewID string `json:"review_id"`
		Lines    []int  `json:"lines"`
		Category string `json:"category"`
	}
	in, ok := decode[req](w, r)
	if !ok {
		return
	}
	in.Category = strings.TrimSpace(in.Category)
	if len(in.Lines) == 0 && in.Category == "" {
		writeErr(w, 400, "请选择嫌疑行或缺陷分类")
		return
	}
	s.lessons.MaybeReload()
	l, ok := s.lessons.raw(in.LessonID)
	if !ok {
		writeErr(w, 404, "没有这节课")
		return
	}
	for _, item := range l.review {
		if item.ID != in.ReviewID {
			continue
		}
		got := map[int]bool{}
		for _, n := range in.Lines {
			if n < item.StartLine || n >= item.StartLine+len(strings.Split(strings.TrimSuffix(item.Code, "\n"), "\n")) {
				writeErr(w, 400, "嫌疑行超出题目范围")
				return
			}
			got[n] = true
		}
		want := map[int]bool{}
		for _, n := range item.BugLines {
			want[n] = true
		}
		same := len(got) == len(want)
		for n := range want {
			if !got[n] {
				same = false
			}
		}
		ans := ReviewAnswer{SelectedLines: append([]int(nil), in.Lines...), Category: in.Category, LineCorrect: same, CatCorrect: in.Category == item.Category, At: time.Now()}
		ans.Passed = ans.LineCorrect && ans.CatCorrect
		var finalStatus string
		if err := s.prog.Update(in.LessonID, func(p *LessonProgress) {
			p.Review[item.ID] = ans
			if p.Status == "todo" {
				p.Status = "reading"
			}
			// 纯讲义且无选择题时，全部代码审视题通过即视为学完
			if l.Exercise == nil && len(l.quiz) == 0 && len(l.review) > 0 {
				allPassed := true
				for _, rv := range l.review {
					if rAns, ok := p.Review[rv.ID]; !ok || !rAns.Passed {
						allPassed = false
						break
					}
				}
				if allPassed {
					p.Status = "done"
				}
			}
			finalStatus = p.Status
		}); err != nil {
			writeErr(w, 500, "保存审视结果失败: %v", err)
			return
		}
		writeJSON(w, 200, map[string]any{
			"line_correct":      ans.LineCorrect,
			"cat_correct":       ans.CatCorrect,
			"passed":            ans.Passed,
			"expected_lines":    item.BugLines,
			"expected_category": item.Category,
			"trigger":           item.Trigger,
			"impact":            item.Impact,
			"fix":               item.Fix,
			"status":            finalStatus,
		})
		return
	}
	writeErr(w, 404, "没有这道审视题")
}

// ---------------------------------------------------------------------------
// POST /api/ask | POST /api/ask/stream —— AI 助教（JSON 兼容 + SSE 真流式）
// ---------------------------------------------------------------------------

type askRequest struct {
	LessonID        string        `json:"lesson_id"`
	ContextKind     string        `json:"context_kind"` // "" | "lesson" | "lab" | "source"
	IncludeLesson   *bool         `json:"include_lesson"`
	Question        string        `json:"question"`
	History         []ChatMessage `json:"history"`
	Code            string        `json:"code"`
	Output          string        `json:"output"`
	Mode            string        `json:"mode"`
	Model           string        `json:"model"`
	ReasoningEffort string        `json:"reasoning_effort"`
	SourceRef       string        `json:"source_ref"`
	SourceSnippet   string        `json:"source_snippet"`
}

const maxLessonExcerptRunes = 32000

// buildLessonExcerpt 优先返回完整讲义（<= maxRunes）；
// 超长时保留标题大纲 + 开头摘要 + 与当前提问关键词最相关的章节片段，避免长课后半段被截盲。
func buildLessonExcerpt(md, question string, maxRunes int) string {
	if utf8.RuneCountInString(md) <= maxRunes {
		return md
	}
	lines := strings.Split(md, "\n")
	type section struct {
		heading string
		body    string
	}
	var sections []section
	curHead := "导言"
	var curLines []string
	var headings []string
	for _, ln := range lines {
		trim := strings.TrimSpace(ln)
		if strings.HasPrefix(trim, "## ") || strings.HasPrefix(trim, "### ") {
			if len(curLines) > 0 {
				sections = append(sections, section{heading: curHead, body: strings.Join(curLines, "\n")})
			}
			curHead = strings.TrimLeft(trim, "# ")
			headings = append(headings, trim)
			curLines = []string{ln}
		} else {
			curLines = append(curLines, ln)
		}
	}
	if len(curLines) > 0 {
		sections = append(sections, section{heading: curHead, body: strings.Join(curLines, "\n")})
	}

	// 从提问里抽取关键词，挑出最匹配的章节优先保留
	keywords := extractQueryKeywords(question)
	bestIdx := -1
	bestScore := 0
	for i := 1; i < len(sections); i++ {
		low := strings.ToLower(sections[i].heading + "\n" + sections[i].body)
		score := 0
		for _, kw := range keywords {
			if strings.Contains(low, kw) {
				score += 2
				if strings.Contains(strings.ToLower(sections[i].heading), kw) {
					score += 3
				}
			}
		}
		if score > bestScore {
			bestScore = score
			bestIdx = i
		}
	}

	var out strings.Builder
	if len(headings) > 0 {
		out.WriteString("（本课较长，先附章节大纲）\n")
		for _, h := range headings {
			out.WriteString(h + "\n")
		}
		out.WriteString("\n")
	}

	budget := maxRunes - utf8.RuneCountInString(out.String())
	if budget < 1200 {
		return truncate(md, maxRunes)
	}
	if bestIdx > 0 {
		introBudget := budget * 45 / 100
		matchBudget := budget - introBudget - 40
		out.WriteString(truncate(md, introBudget))
		out.WriteString("\n\n【与当前提问最相关章节】\n")
		out.WriteString(truncate(sections[bestIdx].body, matchBudget))
		return out.String()
	}
	out.WriteString(truncate(md, budget))
	return out.String()
}

func extractQueryKeywords(q string) []string {
	q = strings.ToLower(strings.TrimSpace(q))
	if q == "" {
		return nil
	}
	var tokens []string
	var cur []rune
	flush := func() {
		if len(cur) >= 2 {
			tokens = append(tokens, string(cur))
		}
		cur = cur[:0]
	}
	for _, r := range q {
		isASCIIWord := (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '_'
		isCJK := r >= 0x4e00 && r <= 0x9fff
		if isASCIIWord || isCJK {
			cur = append(cur, r)
		} else {
			flush()
		}
	}
	flush()
	if len(tokens) > 8 {
		tokens = tokens[:8]
	}
	return tokens
}

func (s *Server) buildAskPrompt(in askRequest) string {
	var b strings.Builder
	kind := strings.ToLower(strings.TrimSpace(in.ContextKind))
	// 实验室或源码精读模式下默认不夹带无关课程讲义，除非显式传 include_lesson=true
	includeLesson := kind != "lab" && kind != "source"
	if in.IncludeLesson != nil {
		includeLesson = *in.IncludeLesson
	}
	if includeLesson && s.lessons != nil && in.LessonID != "" {
		if l, found := s.lessons.raw(in.LessonID); found {
			b.WriteString("【当前课程】" + l.Title + "\n")
			b.WriteString("【讲义节选】\n" + buildLessonExcerpt(l.Markdown, in.Question, maxLessonExcerptRunes) + "\n\n")
			if len(l.quiz) > 0 {
				b.WriteString("【自测题】\n")
				for i, q := range l.quiz {
					fmt.Fprintf(&b, "%d. %s\n", i+1, q.Prompt)
				}
				b.WriteString("\n")
			}
		}
	}
	if strings.TrimSpace(in.Code) != "" {
		b.WriteString("【我写的代码】\n```\n" + truncate(in.Code, 32000) + "\n```\n\n")
	}
	if strings.TrimSpace(in.Output) != "" {
		b.WriteString("【运行/测试/910B 诊断输出】\n```\n" + truncateHeadTail(in.Output, 16000) + "\n```\n\n")
	}
	if in.SourceRef != "" {
		b.WriteString("【源码引用】" + truncate(in.SourceRef, 500) + "\n")
	}
	if in.SourceSnippet != "" {
		b.WriteString("【源码片段】\n" + truncate(in.SourceSnippet, 16000) + "\n")
	}
	q := strings.TrimSpace(in.Question)
	if q == "" {
		switch {
		case in.SourceSnippet != "":
			q = "请结合给出的源码片段，讲解核心逻辑与潜在风险点。"
		case strings.TrimSpace(in.Code) != "" && strings.TrimSpace(in.Output) != "":
			q = "请结合我的代码与运行诊断输出，分析核心问题或优化方向。"
		case strings.TrimSpace(in.Code) != "":
			q = "请审视我当前的代码，指出潜在缺陷与改进方向。"
		default:
			q = "请结合当前课程讲义，提炼核心要点与易错边界。"
		}
	}
	b.WriteString("【我的问题】\n" + truncate(q, 16000))
	return b.String()
}

func writeSSE(w http.ResponseWriter, flusher http.Flusher, event string, payload any) error {
	data, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, data); err != nil {
		return err
	}
	if flusher != nil {
		flusher.Flush()
	}
	return nil
}

func (s *Server) handleAsk(w http.ResponseWriter, r *http.Request) {
	in, ok := decode[askRequest](w, r)
	if !ok {
		return
	}
	mode, _, err := resolveAIMode(in.Mode)
	if err != nil {
		writeErr(w, 400, "%v", err)
		return
	}
	ai := s.getAI()
	if ai == nil || !ai.Enabled() {
		writeErr(w, 503, "AI 未启用：点左下角「设置」填一个 API Key")
		return
	}

	opts := AskOptions{Model: in.Model, ReasoningEffort: in.ReasoningEffort}
	effModel := ai.effectiveModel(opts.Model)
	ans, err := ai.AskWithOptions(r.Context(), mode, in.History, s.buildAskPrompt(in), opts)
	if err != nil {
		writeErr(w, 502, "%v", err)
		return
	}
	writeJSON(w, 200, map[string]any{"answer": ans, "model": effModel})
}

func (s *Server) handleAskStream(w http.ResponseWriter, r *http.Request) {
	in, ok := decode[askRequest](w, r)
	if !ok {
		return
	}
	mode, _, err := resolveAIMode(in.Mode)
	if err != nil {
		writeErr(w, 400, "%v", err)
		return
	}
	ai := s.getAI()
	if ai == nil || !ai.Enabled() {
		writeErr(w, 503, "AI 未启用：点左下角「设置」填一个 API Key")
		return
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeErr(w, 500, "当前响应通道不支持流式输出")
		return
	}

	opts := AskOptions{Model: in.Model, ReasoningEffort: in.ReasoningEffort}
	effModel := ai.effectiveModel(opts.Model)
	prompt := s.buildAskPrompt(in)

	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)

	if err := writeSSE(w, flusher, "meta", map[string]any{
		"model":            effModel,
		"mode":             mode,
		"reasoning_effort": ai.effectiveReasoningEffort(opts.ReasoningEffort),
	}); err != nil {
		return
	}

	var writeFailed bool
	res, err := ai.AskStreamWithOptions(r.Context(), mode, in.History, prompt, opts, func(kind, chunk string) error {
		if chunk == "" {
			return nil
		}
		eventName := "delta"
		if kind == "thinking" {
			eventName = "thinking"
		}
		if werr := writeSSE(w, flusher, eventName, map[string]string{"text": chunk}); werr != nil {
			writeFailed = true
			return werr
		}
		return nil
	})
	if err != nil {
		if writeFailed || r.Context().Err() != nil {
			return
		}
		_ = writeSSE(w, flusher, "error", map[string]string{"error": err.Error()})
		return
	}

	_ = writeSSE(w, flusher, "done", map[string]any{
		"ok":            true,
		"finish_reason": res.FinishReason,
		"truncated":     strings.EqualFold(res.FinishReason, "length"),
	})
}

// ---------------------------------------------------------------------------
// AI 设置：GET /api/config | POST /api/config | POST /api/config/test
//
// API Key 永远不出现在响应里——只回 has_key 和掩码。前端不需要知道真值，
// 保存时留空就表示"沿用原来的 key"。
// ---------------------------------------------------------------------------

func (s *Server) configView() map[string]any {
	ai := s.getAI()
	return map[string]any{
		"base_url":         ai.BaseURL,
		"model":            ai.Model,
		"has_key":          ai.Enabled(),
		"key_hint":         MaskKey(ai.APIKey),
		"reasoning_effort": ai.ReasoningEffort,
		"context_window":   normalizeContextWindow(ai.ContextWindow),
	}
}

func (s *Server) handleGetConfig(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, 200, s.configView())
}

// applyConfig 把请求体合并到当前配置上：空字段表示"不改"。
func (s *Server) applyConfig(in struct {
	BaseURL         string  `json:"base_url"`
	Model           string  `json:"model"`
	APIKey          string  `json:"api_key"`
	ClearKey        bool    `json:"clear_key"`
	ReasoningEffort *string `json:"reasoning_effort"`
	ContextWindow   int     `json:"context_window"`
}) (AIConfig, error) {
	cur := s.getAI()

	base := cur.BaseURL
	if strings.TrimSpace(in.BaseURL) != "" {
		nb, err := NormalizeBaseURL(in.BaseURL)
		if err != nil {
			return AIConfig{}, err
		}
		base = nb
	}

	model := cur.Model
	if m := strings.TrimSpace(in.Model); m != "" {
		model = m
	}

	effort := cur.ReasoningEffort
	if in.ReasoningEffort != nil {
		norm, err := normalizeReasoningEffort(*in.ReasoningEffort)
		if err != nil {
			return AIConfig{}, err
		}
		if norm == "none" {
			effort = ""
		} else {
			effort = norm
		}
	}

	ctxWin := normalizeContextWindow(cur.ContextWindow)
	if in.ContextWindow > 0 {
		ctxWin = normalizeContextWindow(in.ContextWindow)
	}

	key := cur.APIKey
	keyCleared := s.getAIKeyCleared()
	switch {
	case in.ClearKey:
		key = ""
		keyCleared = true
	case strings.TrimSpace(in.APIKey) != "":
		key = strings.TrimSpace(in.APIKey)
		keyCleared = false
	}

	cfg := AIConfig{
		BaseURL:         base,
		Model:           model,
		APIKey:          key,
		KeyCleared:      keyCleared,
		ReasoningEffort: effort,
		ContextWindow:   ctxWin,
	}
	if cfg.Model == "" {
		cfg.Model = "deepseek-chat"
	}
	if cfg.BaseURL == "" {
		cfg.BaseURL = "https://api.deepseek.com"
	}
	if err := cfg.Validate(); err != nil {
		return AIConfig{}, err
	}
	return cfg, nil
}

func (s *Server) handleSetConfig(w http.ResponseWriter, r *http.Request) {
	in, ok := decode[struct {
		BaseURL         string  `json:"base_url"`
		Model           string  `json:"model"`
		APIKey          string  `json:"api_key"`
		ClearKey        bool    `json:"clear_key"`
		ReasoningEffort *string `json:"reasoning_effort"`
		ContextWindow   int     `json:"context_window"`
	}](w, r)
	if !ok {
		return
	}
	cfg, err := s.applyConfig(in)
	if err != nil {
		writeErr(w, 400, "%v", err)
		return
	}
	if err := SaveAIConfig(s.aiCfgPath, cfg); err != nil {
		writeErr(w, 500, "保存配置失败: %v", err)
		return
	}
	cli := NewAIClient(cfg.BaseURL, cfg.APIKey, cfg.Model)
	cli.ReasoningEffort = cfg.ReasoningEffort
	cli.ContextWindow = cfg.ContextWindow
	s.setAIState(cli, cfg.KeyCleared)
	if cfg.APIKey == "" {
		log.Printf("⚙️  AI 配置已更新（未设 Key）：%s @ %s", cfg.Model, cfg.BaseURL)
	} else {
		log.Printf("⚙️  AI 配置已更新：%s @ %s（key %s, effort=%s, ctx=%d）", cfg.Model, cfg.BaseURL, MaskKey(cfg.APIKey), cfg.ReasoningEffort, cfg.ContextWindow)
	}
	writeJSON(w, 200, s.configView())
}

// handleTestConfig 用**表单里的值**试连，不落盘——这样填错了可以当场改，
// 不至于先保存一个坏配置再说。
func (s *Server) handleTestConfig(w http.ResponseWriter, r *http.Request) {
	in, ok := decode[struct {
		BaseURL         string  `json:"base_url"`
		Model           string  `json:"model"`
		APIKey          string  `json:"api_key"`
		ReasoningEffort *string `json:"reasoning_effort"`
	}](w, r)
	if !ok {
		return
	}
	// 测试接口不处理 clear_key：走同一套合并逻辑，key 留空 = 用已有的
	cfg, err := s.applyConfig(struct {
		BaseURL         string  `json:"base_url"`
		Model           string  `json:"model"`
		APIKey          string  `json:"api_key"`
		ClearKey        bool    `json:"clear_key"`
		ReasoningEffort *string `json:"reasoning_effort"`
		ContextWindow   int     `json:"context_window"`
	}{BaseURL: in.BaseURL, Model: in.Model, APIKey: in.APIKey, ReasoningEffort: in.ReasoningEffort})
	if err != nil {
		writeErr(w, 400, "%v", err)
		return
	}
	if cfg.APIKey == "" {
		writeJSON(w, 200, map[string]any{"ok": false, "error": "还没有填 API Key"})
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), 25*time.Second)
	defer cancel()

	cli := NewAIClient(cfg.BaseURL, cfg.APIKey, cfg.Model)
	cli.ReasoningEffort = cfg.ReasoningEffort
	reply, latency, err := cli.Ping(ctx)
	if err != nil {
		writeJSON(w, 200, map[string]any{
			"ok": false, "error": err.Error(),
			"base_url": cfg.BaseURL, "model": cfg.Model,
		})
		return
	}
	writeJSON(w, 200, map[string]any{
		"ok": true, "reply": reply, "latency_ms": latency.Milliseconds(),
		"base_url": cfg.BaseURL, "model": cfg.Model,
	})
}

// handleListModels 代理请求上游 /models（表单未填 Key 时沿用已保存 Key）。
func (s *Server) handleListModels(w http.ResponseWriter, r *http.Request) {
	in, ok := decode[struct {
		BaseURL string `json:"base_url"`
		APIKey  string `json:"api_key"`
	}](w, r)
	if !ok {
		return
	}
	cfg, err := s.applyConfig(struct {
		BaseURL         string  `json:"base_url"`
		Model           string  `json:"model"`
		APIKey          string  `json:"api_key"`
		ClearKey        bool    `json:"clear_key"`
		ReasoningEffort *string `json:"reasoning_effort"`
		ContextWindow   int     `json:"context_window"`
	}{BaseURL: in.BaseURL, APIKey: in.APIKey})
	if err != nil {
		writeErr(w, 400, "%v", err)
		return
	}
	if cfg.APIKey == "" {
		writeJSON(w, 200, map[string]any{"ok": false, "error": "请先填写 API Key 再拉取模型列表", "models": []string{}})
		return
	}
	cli := NewAIClient(cfg.BaseURL, cfg.APIKey, cfg.Model)
	models, err := cli.ListModels(r.Context())
	if err != nil {
		writeJSON(w, 200, map[string]any{"ok": false, "error": err.Error(), "models": []string{}, "base_url": cfg.BaseURL})
		return
	}
	writeJSON(w, 200, map[string]any{"ok": true, "models": models, "base_url": cfg.BaseURL})
}

// ---------------------------------------------------------------------------
// POST /api/category —— 手动归类
//
// 只改 data/categories.json，不动 meta.json：
// 讲义是内容（该进 git），归类是我自己的看法（不该污染内容）。
// ---------------------------------------------------------------------------

func (s *Server) handleSetCategory(w http.ResponseWriter, r *http.Request) {
	s.lessons.MaybeReload()
	type req struct {
		LessonID string `json:"lesson_id"`
		Category string `json:"category"`
	}
	in, ok := decode[req](w, r)
	if !ok {
		return
	}
	l, found := s.lessons.raw(in.LessonID)
	if !found {
		writeErr(w, 404, "没有这节课: %s", in.LessonID)
		return
	}
	cat := strings.TrimSpace(in.Category)
	if len([]rune(cat)) > 24 {
		writeErr(w, 400, "分类名太长（最多 24 个字）")
		return
	}
	if strings.ContainsAny(cat, "\n\r\t") {
		writeErr(w, 400, "分类名里不能有换行或制表符")
		return
	}
	if err := s.cats.Set(in.LessonID, cat); err != nil {
		writeErr(w, 500, "保存分类失败: %v", err)
		return
	}
	resolved := s.resolveCategory(l.ID, l.Category)
	log.Printf("📁 %s -> %s", l.ID, resolved)
	writeJSON(w, 200, map[string]any{"ok": true, "category": resolved})
}
