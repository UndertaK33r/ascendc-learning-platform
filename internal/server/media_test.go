package server

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func setupMediaTestEnv(t *testing.T) (*Server, *http.ServeMux, string, string) {
	t.Helper()
	tmp := t.TempDir()
	mediaDir := filepath.Join(tmp, "media")
	diagDir := filepath.Join(mediaDir, "diagrams")
	outsideDir := filepath.Join(tmp, "outside")
	if err := os.MkdirAll(diagDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(outsideDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// 媒体目录外的目标文件，用于验证路径穿越与软链逃逸防御
	if err := os.WriteFile(filepath.Join(tmp, "main.go"), []byte("package main\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(outsideDir, "secret.svg"), []byte("<svg>secret</svg>"), 0o644); err != nil {
		t.Fatal(err)
	}

	// 合法媒体文件
	svgData := []byte(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 40"><rect width="100" height="40"/></svg>`)
	pngData := []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0x00, 0x01}
	jpgData := []byte{0xff, 0xd8, 0xff, 0xe0}
	webpData := []byte("RIFF\x00\x00\x00\x00WEBP")

	files := map[string][]byte{
		filepath.Join(diagDir, "arch.svg"):   svgData,
		filepath.Join(diagDir, "UPPER.SVG"):  svgData,
		filepath.Join(diagDir, "demo.png"):   pngData,
		filepath.Join(diagDir, "photo.jpg"):  jpgData,
		filepath.Join(diagDir, "pic.jpeg"):   jpgData,
		filepath.Join(diagDir, "fig.webp"):   webpData,
		filepath.Join(mediaDir, "notes.txt"): []byte("plain text not allowed"),
		filepath.Join(diagDir, "evil.html"):  []byte("<html>no</html>"),
	}
	for p, b := range files {
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}

	// 目录伪装成 .svg 后缀
	if err := os.MkdirAll(filepath.Join(diagDir, "dir-as.svg"), 0o755); err != nil {
		t.Fatal(err)
	}

	// 文件级与目录级符号链接逃逸
	if err := os.Symlink(filepath.Join(outsideDir, "secret.svg"), filepath.Join(diagDir, "escape.svg")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outsideDir, filepath.Join(mediaDir, "escape-dir")); err != nil {
		t.Fatal(err)
	}

	s := &Server{mediaDir: mediaDir}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /media/{path...}", s.handleMedia)
	return s, mux, mediaDir, outsideDir
}

func TestMediaServeValidFiles(t *testing.T) {
	s, mux, _, _ := setupMediaTestEnv(t)

	if got := (&Server{}).mediaDirectory(); got != "media" {
		t.Fatalf("default mediaDirectory = %q, want %q", got, "media")
	}
	if got := s.mediaDirectory(); got == "" {
		t.Fatal("custom mediaDirectory should not be empty")
	}

	cases := []struct {
		url      string
		wantType string
		wantBody []byte
	}{
		{
			url:      "/media/diagrams/arch.svg",
			wantType: "image/svg+xml; charset=utf-8",
			wantBody: []byte(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 40"><rect width="100" height="40"/></svg>`),
		},
		{
			url:      "/media/diagrams/UPPER.SVG",
			wantType: "image/svg+xml; charset=utf-8",
			wantBody: []byte(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 40"><rect width="100" height="40"/></svg>`),
		},
		{
			url:      "/media/diagrams/demo.png",
			wantType: "image/png",
			wantBody: []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0x00, 0x01},
		},
		{
			url:      "/media/diagrams/photo.jpg",
			wantType: "image/jpeg",
			wantBody: []byte{0xff, 0xd8, 0xff, 0xe0},
		},
		{
			url:      "/media/diagrams/pic.jpeg",
			wantType: "image/jpeg",
			wantBody: []byte{0xff, 0xd8, 0xff, 0xe0},
		},
		{
			url:      "/media/diagrams/fig.webp",
			wantType: "image/webp",
			wantBody: []byte("RIFF\x00\x00\x00\x00WEBP"),
		},
	}

	for _, tc := range cases {
		req := httptest.NewRequest(http.MethodGet, tc.url, nil)
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)

		if w.Code != http.StatusOK {
			t.Fatalf("GET %s status = %d, want 200", tc.url, w.Code)
		}
		if got := w.Header().Get("Content-Type"); got != tc.wantType {
			t.Fatalf("GET %s Content-Type = %q, want %q", tc.url, got, tc.wantType)
		}
		if got := w.Header().Get("X-Content-Type-Options"); got != "nosniff" {
			t.Fatalf("GET %s X-Content-Type-Options = %q, want nosniff", tc.url, got)
		}
		if got := w.Header().Get("Cache-Control"); got != "public, max-age=300" {
			t.Fatalf("GET %s Cache-Control = %q, want public, max-age=300", tc.url, got)
		}
		if !bytes.Equal(w.Body.Bytes(), tc.wantBody) {
			t.Fatalf("GET %s body mismatch: got %q, want %q", tc.url, w.Body.Bytes(), tc.wantBody)
		}
	}

	// HEAD 请求应返回 200、正确头、空主体
	headReq := httptest.NewRequest(http.MethodHead, "/media/diagrams/arch.svg", nil)
	headRec := httptest.NewRecorder()
	mux.ServeHTTP(headRec, headReq)
	if headRec.Code != http.StatusOK {
		t.Fatalf("HEAD status = %d, want 200", headRec.Code)
	}
	if headRec.Body.Len() != 0 {
		t.Fatalf("HEAD body len = %d, want 0", headRec.Body.Len())
	}
	if got := headRec.Header().Get("Content-Type"); got != "image/svg+xml; charset=utf-8" {
		t.Fatalf("HEAD Content-Type = %q", got)
	}
}

func TestMediaSecurityBlocking(t *testing.T) {
	s, mux, mediaDir, _ := setupMediaTestEnv(t)

	// 超出 8 MiB 限制的大文件
	oversize := make([]byte, maxMediaBytes+1)
	if err := os.WriteFile(filepath.Join(mediaDir, "diagrams", "huge.png"), oversize, 0o644); err != nil {
		t.Fatal(err)
	}

	// 1. 通过 ServeMux 校验非法后缀、路径穿越（含百分号编码）、软链逃逸、目录与超大文件
	muxBlocked := []string{
		"/media/notes.txt",
		"/media/diagrams/evil.html",
		"/media/..%2Fmain.go",
		"/media/..%2Foutside%2Fsecret.svg",
		"/media/diagrams/..%2F..%2Foutside%2Fsecret.svg",
		"/media/%2e%2e/main.go",
		"/media/diagrams/escape.svg",
		"/media/escape-dir/secret.svg",
		"/media/diagrams/dir-as.svg",
		"/media/diagrams/huge.png",
		"/media/diagrams/missing.svg",
	}
	for _, target := range muxBlocked {
		req := httptest.NewRequest(http.MethodGet, target, nil)
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)
		if w.Code != http.StatusNotFound {
			t.Fatalf("GET %s status = %d, want 404", target, w.Code)
		}
	}

	// 2. 直接调用 handleMedia 校验未经过 ServeMux 清理的裸路径穿越与非法路径
	directBlocked := []string{
		"",
		"../main.go",
		"../outside/secret.svg",
		"diagrams/../../main.go",
		"diagrams/../../outside/secret.svg",
		"..\\main.go",
		"/etc/passwd",
		"diagrams//arch.svg",
		"./diagrams/arch.svg",
		"notes.txt",
		"diagrams/escape.svg",
		"escape-dir/secret.svg",
	}
	for _, rel := range directBlocked {
		req := httptest.NewRequest(http.MethodGet, "/media/test", nil)
		req.SetPathValue("path", rel)
		w := httptest.NewRecorder()
		s.handleMedia(w, req)
		if w.Code != http.StatusNotFound {
			t.Fatalf("handleMedia(%q) status = %d, want 404", rel, w.Code)
		}
	}
}
