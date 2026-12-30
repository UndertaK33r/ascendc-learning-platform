package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func newTestServer(t *testing.T) *Server {
	t.Helper()
	tmp := t.TempDir()
	srcDir := filepath.Join(tmp, "submissions")
	if err := os.MkdirAll(srcDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(srcDir, "kernel.asc"), []byte("line1 alpha\nline2 HalfCShiftForK\nline3 beta\nline4 gamma\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	contentDir := filepath.Join(tmp, "content")
	lessonDir := filepath.Join(contentDir, "99-demo")
	if err := os.MkdirAll(lessonDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(lessonDir, "meta.json"), []byte(`{"id":"99-demo","title":"Demo","order":99,"summary":"sum"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(lessonDir, "lesson.md"), []byte("# Demo\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	reviewJSON := `[
		{
			"id": "r1",
			"title": "漏同步",
			"source_ref": "[[src:kernel.asc:1-4|原版]]",
			"scenario": "找出漏同步行",
			"start_line": 10,
			"code": "a();\nb();\nc();",
			"categories": ["同步竞态", "内存越界"],
			"bug_lines": [11],
			"category": "同步竞态",
			"trigger": "异步搬运未完成",
			"impact": "读到脏数据",
			"fix": "补 MTE2_S 屏障"
		}
	]`
	if err := os.WriteFile(filepath.Join(lessonDir, "review.json"), []byte(reviewJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	ls := NewLessonStore(contentDir)
	if err := ls.Reload(); err != nil {
		t.Fatal(err)
	}
	ps, err := NewProgressStore(filepath.Join(tmp, "progress.json"))
	if err != nil {
		t.Fatal(err)
	}
	cats, err := NewCategoryStore(filepath.Join(tmp, "categories.json"))
	if err != nil {
		t.Fatal(err)
	}
	return &Server{
		lessons:   ls,
		prog:      ps,
		cats:      cats,
		ai:        NewAIClient("", "", ""),
		sourceDir: srcDir,
		noSandbox: true,
	}
}

func TestSourceAPIAndTraversalBlocked(t *testing.T) {
	s := newTestServer(t)
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/sources", s.handleSources)
	mux.HandleFunc("GET /api/source/{name}", s.handleSource)

	req := httptest.NewRequest("GET", "/api/sources", nil)
	w := httptest.NewRecorder()
	mux.ServeHTTP(w, req)
	if w.Code != 200 {
		t.Fatalf("GET /api/sources status = %d", w.Code)
	}
	var listResp struct {
		Files []struct {
			Name       string `json:"name"`
			TotalLines int    `json:"total_lines"`
		} `json:"files"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &listResp); err != nil {
		t.Fatal(err)
	}
	if len(listResp.Files) != 1 || listResp.Files[0].Name != "kernel.asc" || listResp.Files[0].TotalLines != 4 {
		t.Fatalf("unexpected files: %+v", listResp.Files)
	}

	// 合法切片与搜索
	req = httptest.NewRequest("GET", "/api/source/kernel.asc?start=2&end=3&q=halfc", nil)
	w = httptest.NewRecorder()
	mux.ServeHTTP(w, req)
	if w.Code != 200 {
		t.Fatalf("GET /api/source status = %d: %s", w.Code, w.Body.String())
	}
	var srcResp struct {
		Start int `json:"start"`
		End   int `json:"end"`
		Lines []struct {
			Number int    `json:"number"`
			Text   string `json:"text"`
		} `json:"lines"`
		Hits []int `json:"hits"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &srcResp); err != nil {
		t.Fatal(err)
	}
	if len(srcResp.Lines) != 2 || srcResp.Lines[0].Number != 2 || len(srcResp.Hits) != 1 || srcResp.Hits[0] != 2 {
		t.Fatalf("unexpected slice/hits: %+v", srcResp)
	}

	// 非白名单与路径穿越一律拒绝
	for _, bad := range []string{"/api/source/secret.txt", "/api/source/..%2Fmain.go"} {
		req = httptest.NewRequest("GET", bad, nil)
		w = httptest.NewRecorder()
		mux.ServeHTTP(w, req)
		if w.Code != 404 {
			t.Fatalf("expected 404 for %s, got %d", bad, w.Code)
		}
	}
}

func TestReviewStripAndCheck(t *testing.T) {
	s := newTestServer(t)
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/lessons/{id}", s.handleLesson)
	mux.HandleFunc("POST /api/review/check", s.handleReviewCheck)

	// 1. 答案不得泄漏到 GET /api/lessons/{id}
	req := httptest.NewRequest("GET", "/api/lessons/99-demo", nil)
	w := httptest.NewRecorder()
	mux.ServeHTTP(w, req)
	if w.Code != 200 {
		t.Fatalf("GET lesson status = %d", w.Code)
	}
	var lessonResp struct {
		Lesson Lesson `json:"lesson"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &lessonResp); err != nil {
		t.Fatal(err)
	}
	if len(lessonResp.Lesson.Review) != 1 {
		t.Fatalf("expected 1 review item, got %d", len(lessonResp.Lesson.Review))
	}
	r0 := lessonResp.Lesson.Review[0]
	if len(r0.BugLines) != 0 || r0.Category != "" || r0.Trigger != "" || r0.Impact != "" || r0.Fix != "" {
		t.Fatalf("review answer leaked: %+v", r0)
	}

	// 2. 空提交拒答
	body := bytes.NewBufferString(`{"lesson_id":"99-demo","review_id":"r1","lines":[],"category":""}`)
	req = httptest.NewRequest("POST", "/api/review/check", body)
	w = httptest.NewRecorder()
	mux.ServeHTTP(w, req)
	if w.Code != 400 {
		t.Fatalf("expected 400 for empty review submit, got %d", w.Code)
	}

	// 3. 正确提交判分 + 持久化
	body = bytes.NewBufferString(`{"lesson_id":"99-demo","review_id":"r1","lines":[11],"category":"同步竞态"}`)
	req = httptest.NewRequest("POST", "/api/review/check", body)
	w = httptest.NewRecorder()
	mux.ServeHTTP(w, req)
	if w.Code != 200 {
		t.Fatalf("POST review check status = %d: %s", w.Code, w.Body.String())
	}
	var checkResp struct {
		LineCorrect      bool   `json:"line_correct"`
		CatCorrect       bool   `json:"cat_correct"`
		Passed           bool   `json:"passed"`
		ExpectedLines    []int  `json:"expected_lines"`
		ExpectedCategory string `json:"expected_category"`
		Fix              string `json:"fix"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &checkResp); err != nil {
		t.Fatal(err)
	}
	if !checkResp.Passed || !checkResp.LineCorrect || !checkResp.CatCorrect || checkResp.Fix == "" {
		t.Fatalf("unexpected checkResp: %+v", checkResp)
	}

	snap := s.prog.Snapshot()["99-demo"]
	if snap == nil || !snap.Review["r1"].Passed || len(snap.Review["r1"].SelectedLines) != 1 || snap.Review["r1"].SelectedLines[0] != 11 {
		t.Fatalf("review progress not persisted: %+v", snap)
	}
}

func TestAskRejectsUnknownMode(t *testing.T) {
	s := newTestServer(t)
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/ask", s.handleAsk)

	body := bytes.NewBufferString(`{"lesson_id":"99-demo","mode":"hack","question":"hi"}`)
	req := httptest.NewRequest("POST", "/api/ask", body)
	w := httptest.NewRecorder()
	mux.ServeHTTP(w, req)
	if w.Code != 400 {
		t.Fatalf("expected 400 for unknown AI mode, got %d", w.Code)
	}
}
