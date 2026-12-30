package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestExtractNPUTrace(t *testing.T) {
	t.Run("normal strip and valid json", func(t *testing.T) {
		in := "[PASS] build\nhello kernel\n@@NPU_TRACE@@{\"cycles\":128,\"ub_bytes\":4096}\n[PASS] precision\n"
		clean, trace := extractNPUTrace(in)

		wantClean := "[PASS] build\nhello kernel\n[PASS] precision\n"
		if clean != wantClean {
			t.Fatalf("cleanStdout = %q, want %q", clean, wantClean)
		}
		if string(trace) != `{"cycles":128,"ub_bytes":4096}` {
			t.Fatalf("trace = %q, want valid json payload", string(trace))
		}
		// 确认写入 RunResult 后可合法序列化并透传 trace 字段
		b, err := json.Marshal(RunResult{OK: true, Stdout: clean, Trace: trace})
		if err != nil {
			t.Fatalf("marshal RunResult failed: %v", err)
		}
		var m map[string]any
		if err := json.Unmarshal(b, &m); err != nil {
			t.Fatalf("unmarshal marshaled RunResult failed: %v", err)
		}
		tr, ok := m["trace"].(map[string]any)
		if !ok || tr["cycles"] != float64(128) {
			t.Fatalf("unexpected trace in json: %s", string(b))
		}
	})

	t.Run("multiple trace lines keep last and remove all", func(t *testing.T) {
		in := "step1\n@@NPU_TRACE@@{\"step\":1}\nstep2\n@@NPU_TRACE@@{\"step\":2,\"ok\":true}\n"
		clean, trace := extractNPUTrace(in)

		wantClean := "step1\nstep2\n"
		if clean != wantClean {
			t.Fatalf("cleanStdout = %q, want %q", clean, wantClean)
		}
		if string(trace) != `{"step":2,"ok":true}` {
			t.Fatalf("trace = %q, want last trace", string(trace))
		}
	})

	t.Run("invalid json ignored and line removed", func(t *testing.T) {
		in := "log before\n@@NPU_TRACE@@{not-valid-json\n@@NPU_TRACE@@   \nlog after\n"
		clean, trace := extractNPUTrace(in)

		wantClean := "log before\nlog after\n"
		if clean != wantClean {
			t.Fatalf("cleanStdout = %q, want %q", clean, wantClean)
		}
		if trace != nil {
			t.Fatalf("expected nil trace for invalid json, got %q", string(trace))
		}

		// omitempty: trace 为 nil 时 JSON 中不出现 trace 字段
		b, err := json.Marshal(RunResult{OK: true, Stdout: clean, Trace: trace})
		if err != nil {
			t.Fatalf("marshal RunResult failed: %v", err)
		}
		if strings.Contains(string(b), `"trace"`) {
			t.Fatalf("expected trace to be omitted when nil, got %s", string(b))
		}
	})

	t.Run("valid trace followed by truncated invalid json keeps last valid", func(t *testing.T) {
		in := "out\n@@NPU_TRACE@@{\"step\":1}\n@@NPU_TRACE@@{\"step\":2\n"
		clean, trace := extractNPUTrace(in)
		if clean != "out\n" {
			t.Fatalf("cleanStdout = %q, want %q", clean, "out\n")
		}
		if string(trace) != `{"step":1}` {
			t.Fatalf("trace = %q, want last valid json", string(trace))
		}
	})

	t.Run("no trace leaves stdout completely unchanged", func(t *testing.T) {
		cases := []string{
			"",
			"plain line\nsecond line\n",
			"no trailing newline",
			"crlf line\r\nsecond\r\n",
			"inline mention @@NPU_TRACE@@{\"a\":1}\n",
		}
		for _, tc := range cases {
			clean, trace := extractNPUTrace(tc)
			if clean != tc {
				t.Fatalf("input %q mutated to %q", tc, clean)
			}
			if trace != nil {
				t.Fatalf("input %q unexpectedly returned trace %q", tc, string(trace))
			}
		}
	})

	t.Run("only trace line yields empty clean stdout", func(t *testing.T) {
		clean, trace := extractNPUTrace("@@NPU_TRACE@@{\"only\":true}\n")
		if clean != "" {
			t.Fatalf("cleanStdout = %q, want empty", clean)
		}
		if string(trace) != `{"only":true}` {
			t.Fatalf("trace = %q", string(trace))
		}
	})
}

func TestParseLabOutput(t *testing.T) {
	t.Run("compile ok with warnings and runtime trace", func(t *testing.T) {
		rawOut := "/work/lab.cpp:4:9: warning: unused variable 'x'\n@@COMPILE_OK@@\nresult=42\n@@NPU_TRACE@@{\"cycles\":9}\n"
		ok, compOut, runOut, runErr := parseLabOutput(rawOut, "runtime note\n")
		if !ok {
			t.Fatalf("expected compileOK=true")
		}
		if !strings.Contains(compOut, "unused variable") {
			t.Fatalf("unexpected compileOut: %q", compOut)
		}
		clean, trace := extractNPUTrace(runOut)
		if clean != "result=42\n" || string(trace) != `{"cycles":9}` {
			t.Fatalf("clean=%q trace=%q", clean, string(trace))
		}
		if runErr != "runtime note\n" {
			t.Fatalf("runErr = %q", runErr)
		}
	})

	t.Run("compile error without marker", func(t *testing.T) {
		rawOut := "/work/lab.cpp:1:1: error: expected ';' before '}' token\n    1 | @@COMPILE_OK@@\n"
		ok, compOut, runOut, runErr := parseLabOutput(rawOut, "")
		if ok {
			t.Fatalf("indented marker inside compiler diagnostic must not count as compileOK")
		}
		if runOut != "" {
			t.Fatalf("expected empty runStdout on compile failure, got %q", runOut)
		}
		if !strings.Contains(compOut, "expected ';'") || runErr != compOut {
			t.Fatalf("compileOut=%q runErr=%q", compOut, runErr)
		}
	})
}

func TestSandboxLimitsAndLabValidation(t *testing.T) {
	sbx := NewSandbox("learn-py:3.11", t.TempDir(), 20)

	pyLim := limitsForLanguage("python", sbx.Default)
	if pyLim.Memory != "384m" || pyLim.PidsLimit != "128" || pyLim.Timeout != 20 {
		t.Fatalf("unexpected python limits: %+v", pyLim)
	}
	pyArgs := sbx.buildRunArgs("c1", "/tmp/work", pyLim, "python")
	for _, want := range []string{"--network", "none", "--memory", "384m", "--pids-limit", "128", "--cap-drop", "ALL"} {
		if !slices.Contains(pyArgs, want) {
			t.Fatalf("python args missing %q: %v", want, pyArgs)
		}
	}

	ascLim := limitsForLanguage("ascendc", sbx.Default)
	if ascLim.Memory != "2g" || ascLim.PidsLimit != "512" || ascLim.Timeout != 90 {
		t.Fatalf("unexpected ascendc limits: %+v", ascLim)
	}
	ascArgs := sbx.buildRunArgs("c2", "/tmp/work", ascLim, "ascendc")
	for _, want := range []string{"--network", "none", "--memory", "2g", "--pids-limit", "512", "--label", judgeLabel, "cann-cpu-sim:8.5.0"} {
		if !slices.Contains(ascArgs, want) {
			t.Fatalf("ascendc args missing %q: %v", want, ascArgs)
		}
	}

	labArgs := sbx.buildLabArgs("c3", "/tmp/work")
	for _, want := range []string{
		"--network", "none",
		"--memory", "768m", "--memory-swap", "768m",
		"--cpus", "1.5",
		"--pids-limit", "256",
		"--label", judgeLabel,
		"learn-py:3.11",
		"bash", "-lc",
	} {
		if !slices.Contains(labArgs, want) {
			t.Fatalf("lab args missing %q: %v", want, labArgs)
		}
	}
	if !strings.Contains(labArgs[len(labArgs)-1], "g++ -std=c++17 -O2 -pthread -Wall -Wextra -I/opt/ascend_sim/include /work/lab.cpp -o /tmp/lab") {
		t.Fatalf("unexpected lab cmd: %s", labArgs[len(labArgs)-1])
	}

	// RunAscendLab & RunPythonLab 本地入参防线：空代码与超 256 KiB 不得触发 docker
	if _, err := sbx.RunAscendLab(context.Background(), "   \n"); !errors.Is(err, ErrLabCodeEmpty) {
		t.Fatalf("expected ErrLabCodeEmpty, got %v", err)
	}
	oversize := strings.Repeat("a", maxLabCodeBytes+1)
	if _, err := sbx.RunAscendLab(context.Background(), oversize); !errors.Is(err, ErrLabCodeTooLarge) {
		t.Fatalf("expected ErrLabCodeTooLarge, got %v", err)
	}
	pyLabArgs := sbx.buildPythonLabArgs("c4", "/tmp/work")
	for _, want := range []string{"--network", "none", "--memory", "384m", "--pids-limit", "128", "--cap-drop", "ALL", "python3", "/work/lab.py"} {
		if !slices.Contains(pyLabArgs, want) {
			t.Fatalf("python lab args missing %q: %v", want, pyLabArgs)
		}
	}
	if _, err := sbx.RunPythonLab(context.Background(), " \t\n"); !errors.Is(err, ErrLabCodeEmpty) {
		t.Fatalf("expected ErrLabCodeEmpty for python lab, got %v", err)
	}
	if _, err := sbx.RunPythonLab(context.Background(), oversize); !errors.Is(err, ErrLabCodeTooLarge) {
		t.Fatalf("expected ErrLabCodeTooLarge for python lab, got %v", err)
	}
}

func TestLabTemplatesAPIAndPathSecurity(t *testing.T) {
	t.Run("fallback builtin AddCustom when dir missing", func(t *testing.T) {
		s := &Server{labDir: filepath.Join(t.TempDir(), "not-ready-yet")}
		mux := http.NewServeMux()
		mux.HandleFunc("GET /api/lab/templates", s.handleLabTemplates)

		req := httptest.NewRequest("GET", "/api/lab/templates", nil)
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)

		if w.Code != 200 {
			t.Fatalf("status = %d, body = %s", w.Code, w.Body.String())
		}
		var resp struct {
			Templates []LabTemplate `json:"templates"`
		}
		if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
			t.Fatalf("unmarshal response failed: %v", err)
		}
		if len(resp.Templates) != 1 {
			t.Fatalf("expected 1 fallback template, got %d", len(resp.Templates))
		}
		tpl := resp.Templates[0]
		if tpl.ID == "" || tpl.Title == "" || tpl.Level == "" || tpl.Category == "" || tpl.Description == "" || tpl.Challenge == "" || !strings.Contains(tpl.Code, "AddCustom") {
			t.Fatalf("incomplete fallback template: %+v", tpl)
		}
	})

	t.Run("load from temp dir and block traversal plus symlink escape", func(t *testing.T) {
		parent := t.TempDir()
		labDir := filepath.Join(parent, "templates")
		if err := os.MkdirAll(labDir, 0o755); err != nil {
			t.Fatal(err)
		}
		// 在 labDir 外放一个敏感文件，尝试通过 ../ 与软链读取
		secretPath := filepath.Join(parent, "secret.cpp")
		if err := os.WriteFile(secretPath, []byte("// TOP SECRET DO NOT LEAK\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		// 合法模板文件
		validCode := "// valid add_custom kernel\nint main() { return 0; }\n"
		if err := os.WriteFile(filepath.Join(labDir, "add_custom.cpp"), []byte(validCode), 0o644); err != nil {
			t.Fatal(err)
		}
		// 子目录中的文件（不允许跨子目录）
		subDir := filepath.Join(labDir, "sub")
		if err := os.MkdirAll(subDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(subDir, "nested.cpp"), []byte("// nested\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		// 非 .cpp 文件
		if err := os.WriteFile(filepath.Join(labDir, "note.txt"), []byte("not cpp"), 0o644); err != nil {
			t.Fatal(err)
		}
		// 指向外部 secret.cpp 的符号链接
		symlinkPath := filepath.Join(labDir, "escape_link.cpp")
		if err := os.Symlink(secretPath, symlinkPath); err != nil {
			t.Fatal(err)
		}

		manifest := `[
			{
				"id": "add_custom",
				"title": "AddCustom",
				"level": "L1",
				"category": "Vector",
				"description": "向量加",
				"challenge": "改双缓冲",
				"file": "add_custom.cpp"
			},
			{
				"id": "traversal",
				"title": "Bad Traversal",
				"file": "../secret.cpp"
			},
			{
				"id": "abs_path",
				"title": "Bad Abs",
				"file": "/etc/passwd"
			},
			{
				"id": "nested",
				"title": "Bad Nested",
				"file": "sub/nested.cpp"
			},
			{
				"id": "wrong_ext",
				"title": "Bad Ext",
				"file": "note.txt"
			},
			{
				"id": "symlink_escape",
				"title": "Bad Symlink",
				"file": "escape_link.cpp"
			}
		]`
		if err := os.WriteFile(filepath.Join(labDir, "templates.json"), []byte(manifest), 0o644); err != nil {
			t.Fatal(err)
		}

		s := &Server{labDir: labDir}
		mux := http.NewServeMux()
		mux.HandleFunc("GET /api/lab/templates", s.handleLabTemplates)

		req := httptest.NewRequest("GET", "/api/lab/templates", nil)
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)

		if w.Code != 200 {
			t.Fatalf("status = %d, body = %s", w.Code, w.Body.String())
		}
		if strings.Contains(w.Body.String(), "TOP SECRET") {
			t.Fatalf("security failure: leaked file outside labDir: %s", w.Body.String())
		}

		var resp struct {
			Templates []LabTemplate `json:"templates"`
		}
		if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
			t.Fatalf("unmarshal failed: %v", err)
		}
		if len(resp.Templates) != 1 {
			t.Fatalf("expected only 1 safe template, got %d: %+v", len(resp.Templates), resp.Templates)
		}
		got := resp.Templates[0]
		if got.ID != "add_custom" || got.Title != "AddCustom" || got.Level != "L1" || got.Category != "Vector" || got.Description != "向量加" || got.Challenge != "改双缓冲" || got.Code != validCode {
			t.Fatalf("unexpected template loaded: %+v", got)
		}
	})

	t.Run("wrapper object templates.json with implicit id.cpp", func(t *testing.T) {
		labDir := t.TempDir()
		if err := os.WriteFile(filepath.Join(labDir, "matmul.cpp"), []byte("int main(){return 0;}\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		manifest := `{"templates":[{"id":"matmul","title":"Matmul","level":"L2","category":"Cube","description":"d","challenge":"c"}]}`
		if err := os.WriteFile(filepath.Join(labDir, "templates.json"), []byte(manifest), 0o644); err != nil {
			t.Fatal(err)
		}
		got := loadLabTemplates(labDir)
		if len(got) != 1 || got[0].ID != "matmul" || !strings.Contains(got[0].Code, "int main()") {
			t.Fatalf("unexpected templates: %+v", got)
		}
	})
}

func TestLabRunAPIValidation(t *testing.T) {
	t.Run("noSandbox returns 503", func(t *testing.T) {
		s := &Server{noSandbox: true}
		mux := http.NewServeMux()
		mux.HandleFunc("POST /api/lab/run", s.handleLabRun)

		body := bytes.NewBufferString(`{"code":"int main(){return 0;}","template_id":"add_custom"}`)
		req := httptest.NewRequest("POST", "/api/lab/run", body)
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)

		if w.Code != 503 {
			t.Fatalf("expected 503 when noSandbox=true, got %d: %s", w.Code, w.Body.String())
		}
	})

	t.Run("empty or whitespace code returns 400", func(t *testing.T) {
		s := &Server{
			noSandbox: false,
			sandbox:   NewSandbox("learn-py:3.11", t.TempDir(), 20),
		}
		mux := http.NewServeMux()
		mux.HandleFunc("POST /api/lab/run", s.handleLabRun)

		for _, payload := range []string{
			`{"code":"","template_id":"add_custom"}`,
			`{"code":"   \n\t  ","template_id":"add_custom"}`,
			`{}`,
		} {
			req := httptest.NewRequest("POST", "/api/lab/run", bytes.NewBufferString(payload))
			w := httptest.NewRecorder()
			mux.ServeHTTP(w, req)
			if w.Code != 400 {
				t.Fatalf("payload %s: expected 400, got %d: %s", payload, w.Code, w.Body.String())
			}
		}
	})

	t.Run("oversize code returns 400", func(t *testing.T) {
		s := &Server{
			noSandbox: false,
			sandbox:   NewSandbox("learn-py:3.11", t.TempDir(), 20),
		}
		mux := http.NewServeMux()
		mux.HandleFunc("POST /api/lab/run", s.handleLabRun)

		raw, _ := json.Marshal(map[string]string{
			"code":        strings.Repeat("x", maxLabCodeBytes+10),
			"template_id": "add_custom",
		})
		req := httptest.NewRequest("POST", "/api/lab/run", bytes.NewReader(raw))
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)

		if w.Code != 400 {
			t.Fatalf("expected 400 for oversized code, got %d: %s", w.Code, w.Body.String())
		}
	})
}

func TestAscendCLessonStarterAndEditableWhitelist(t *testing.T) {
	contentDir := t.TempDir()
	exDir := filepath.Join(contentDir, "60-ascend-add", "exercise")
	if err := os.MkdirAll(exDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(contentDir, "60-ascend-add", "meta.json"), []byte(`{"id":"60-ascend-add","title":"Ascend Add","order":60}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(exDir, "exercise.json"), []byte(`{"language":"ascendc","editable":["kernel.cpp"]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(exDir, "kernel.cpp"), []byte("// starter kernel.cpp\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(exDir, "tests.py"), []byte("print('[PASS] ok')\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	ls := NewLessonStore(contentDir)
	if err := ls.Reload(); err != nil {
		t.Fatalf("Reload failed: %v", err)
	}
	l, ok := ls.Get("60-ascend-add")
	if !ok || l.Exercise == nil {
		t.Fatalf("expected lesson with exercise")
	}
	if l.Exercise.Language != "ascendc" {
		t.Fatalf("language = %q, want ascendc", l.Exercise.Language)
	}
	if l.Exercise.Timeout != 35 {
		t.Fatalf("default ascendc timeout = %d, want 35", l.Exercise.Timeout)
	}
	if len(l.Exercise.Editable) != 1 || l.Exercise.Editable[0] != "kernel.cpp" {
		t.Fatalf("editable = %v, want [kernel.cpp]", l.Exercise.Editable)
	}
	// 验证 Get 返回深拷贝，修改 Editable 不污染底层 LessonStore
	l.Exercise.Editable[0] = "mutated.py"

	raw, ok := ls.raw("60-ascend-add")
	if !ok {
		t.Fatal("raw lesson missing")
	}
	if raw.Exercise.Editable[0] != "kernel.cpp" {
		t.Fatalf("store polluted by Get mutation: %v", raw.Exercise.Editable)
	}
	starter := raw.starter()
	if starter["kernel.cpp"] != "// starter kernel.cpp\n" {
		t.Fatalf("unexpected starter: %+v", starter)
	}
	if bad := validateFiles(map[string]string{"kernel.cpp": "int main(){}"}, raw); bad != "" {
		t.Fatalf("kernel.cpp should be allowed: %s", bad)
	}
	if bad := validateFiles(map[string]string{"solution.py": "print(1)"}, raw); bad == "" {
		t.Fatalf("solution.py should be rejected by editable whitelist")
	}
}

func TestHandleRunPassesTraceThrough(t *testing.T) {
	sbx := requireSandbox(t)

	tmp := t.TempDir()
	contentDir := filepath.Join(tmp, "content")
	exDir := filepath.Join(contentDir, "61-trace-demo", "exercise")
	if err := os.MkdirAll(exDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(contentDir, "61-trace-demo", "meta.json"), []byte(`{"id":"61-trace-demo","title":"Trace Demo","order":61}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(exDir, "exercise.json"), []byte(`{"language":"ascendc","editable":["kernel.cpp"]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(exDir, "kernel.cpp"), []byte("// demo\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	testsPy := "print('[PASS] sim ok')\nprint('@@NPU_TRACE@@{\"cycles\":77,\"pipe\":\"MTE2\"}')\n"
	if err := os.WriteFile(filepath.Join(exDir, "tests.py"), []byte(testsPy), 0o644); err != nil {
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
	s := &Server{lessons: ls, prog: ps, sandbox: sbx}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/run", s.handleRun)

	body := bytes.NewBufferString(`{"lesson_id":"61-trace-demo","files":{"kernel.cpp":"// updated"}}`)
	req := httptest.NewRequest("POST", "/api/run", body)
	w := httptest.NewRecorder()
	mux.ServeHTTP(w, req)

	if w.Code != 200 {
		t.Fatalf("status = %d: %s", w.Code, w.Body.String())
	}
	var got RunResult
	if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil {
		t.Fatalf("unmarshal RunResult failed: %v", err)
	}
	if !got.OK {
		t.Fatalf("expected OK=true, got %+v", got)
	}
	if strings.Contains(got.Stdout, "@@NPU_TRACE@@") {
		t.Fatalf("stdout still contains raw trace marker: %q", got.Stdout)
	}
	if string(got.Trace) != `{"cycles":77,"pipe":"MTE2"}` {
		t.Fatalf("trace = %q, want expected json", string(got.Trace))
	}
}

func TestLabDualModeTemplatesAndValidation(t *testing.T) {
	t.Run("official cann templates precede legacy templates with default modes", func(t *testing.T) {
		cannDir := t.TempDir()
		legacyDir := t.TempDir()
		if err := os.WriteFile(filepath.Join(cannDir, "c1.cpp"), []byte("// cann\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(cannDir, "templates.json"), []byte(`{"templates":[{"id":"c1","title":"Official 1","filename":"c1.cpp"}]}`), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(legacyDir, "l1.cpp"), []byte("// legacy\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(legacyDir, "templates.json"), []byte(`{"templates":[{"id":"l1","title":"Legacy 1","filename":"l1.cpp"}]}`), 0o644); err != nil {
			t.Fatal(err)
		}
		s := &Server{cannLabDir: cannDir, labDir: legacyDir}
		mux := http.NewServeMux()
		mux.HandleFunc("GET /api/lab/templates", s.handleLabTemplates)

		req := httptest.NewRequest("GET", "/api/lab/templates", nil)
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)
		if w.Code != 200 {
			t.Fatalf("status = %d: %s", w.Code, w.Body.String())
		}
		var resp struct {
			Templates []LabTemplate `json:"templates"`
		}
		if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
			t.Fatalf("decode failed: %v", err)
		}
		if len(resp.Templates) != 2 {
			t.Fatalf("expected 2 templates, got %d", len(resp.Templates))
		}
		if resp.Templates[0].ID != "c1" || resp.Templates[0].Mode != "cann_sim" {
			t.Fatalf("unexpected first template: %+v", resp.Templates[0])
		}
		if resp.Templates[1].ID != "l1" || resp.Templates[1].Mode != "sim_legacy" {
			t.Fatalf("unexpected second template: %+v", resp.Templates[1])
		}
	})

	t.Run("invalid and legacy modes return 400", func(t *testing.T) {
		s := &Server{
			noSandbox: false,
			sandbox:   NewSandbox("learn-py:3.11", t.TempDir(), 20),
		}
		mux := http.NewServeMux()
		mux.HandleFunc("POST /api/lab/run", s.handleLabRun)

		for _, mode := range []string{"bogus_engine", "sim_legacy"} {
			body := bytes.NewBufferString(`{"code":"int main(){return 0;}","mode":"` + mode + `"}`)
			req := httptest.NewRequest("POST", "/api/lab/run", body)
			w := httptest.NewRecorder()
			mux.ServeHTTP(w, req)
			if w.Code != 400 {
				t.Fatalf("expected 400 for mode %q, got %d: %s", mode, w.Code, w.Body.String())
			}
		}
	})
}
