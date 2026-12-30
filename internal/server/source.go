package server

import (
	"errors"
	"io"
	"net/http"
	"os"
	"strconv"
	"strings"
)

type SourceLandmark struct {
	Title string `json:"title"`
	Start int    `json:"start"`
	End   int    `json:"end"`
}

var kernelLandmarks = []SourceLandmark{
	{"run_kernel 4级分发", 5134, 5192}, {"HalfC 移位缩放", 45, 64}, {"ExpertRows 分组二分", 80, 105}, {"TaskCursor 核间切分", 118, 199}, {"PrepackWeightNzAiv", 201, 252}, {"ResidentProducer", 254, 389}, {"StreamProducer", 391, 466}, {"ConsumeTiles", 468, 617}, {"Micro/Vector/Reduction 特化", 658, 2242}, {"SplitK", 2243, 2460}, {"C2 定制流水", 2462, 3463}, {"MakePlan 启发式规划", 3482, 3724}, {"Slab1 流水与特化", 3941, 4800}, {"TryDispatchC2", 4802, 5131},
}
var sourceNames = []string{"kernel.asc", "main.asc", "reference.py", "sample.py", "CMakeLists.txt", "run.sh"}

// os.Root constrains symlink resolution and traversal to the read-only source tree.
func readSource(dir, name string) ([]string, error) {
	allowed := false
	for _, n := range sourceNames {
		if name == n {
			allowed = true
			break
		}
	}
	if !allowed {
		return nil, errors.New("非法源码文件名")
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	f, err := root.Open(name)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !st.Mode().IsRegular() {
		return nil, errors.New("源码必须是普通文件")
	}
	b, err := io.ReadAll(io.LimitReader(f, 8<<20+1))
	if err != nil {
		return nil, err
	}
	if len(b) > 8<<20 {
		return nil, errors.New("源码文件过大")
	}
	text := strings.ReplaceAll(string(b), "\r\n", "\n")
	if text == "" {
		return []string{}, nil
	}
	return strings.Split(strings.TrimSuffix(text, "\n"), "\n"), nil
}
func (s *Server) sourceDirectory() string {
	if s.sourceDir != "" {
		return s.sourceDir
	}
	return "submissions/gmm-final"
}
func (s *Server) handleSources(w http.ResponseWriter, r *http.Request) {
	type file struct {
		Name       string           `json:"name"`
		TotalLines int              `json:"total_lines"`
		Landmarks  []SourceLandmark `json:"landmarks,omitempty"`
	}
	files := []file{}
	for _, name := range sourceNames {
		lines, err := readSource(s.sourceDirectory(), name)
		if err != nil {
			continue
		}
		f := file{Name: name, TotalLines: len(lines)}
		if name == "kernel.asc" {
			f.Landmarks = kernelLandmarks
		}
		files = append(files, f)
	}
	writeJSON(w, 200, map[string]any{"files": files, "landmarks": kernelLandmarks})
}
func (s *Server) handleSource(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")
	lines, err := readSource(s.sourceDirectory(), name)
	if err != nil {
		writeErr(w, 404, "源码不可用")
		return
	}
	start, end := 1, 0
	for key, dest := range map[string]*int{"start": &start, "end": &end} {
		if v, exists := r.URL.Query()[key]; exists {
			n, e := strconv.Atoi(v[0])
			if e != nil || n < 1 {
				writeErr(w, 400, "行号必须是正整数")
				return
			}
			*dest = n
		}
	}
	if end != 0 && end < start {
		writeErr(w, 400, "结束行不能小于起始行")
		return
	}
	// Avoid integer overflow even for a hostile start parameter.
	if start > len(lines)+1 {
		writeErr(w, 400, "起始行超出文件范围")
		return
	}
	if end == 0 {
		end = start + 299
	} else if end-start >= 1200 {
		end = start + 1199
	}
	if end > len(lines) {
		end = len(lines)
	}
	type line struct {
		Number int    `json:"number"`
		Text   string `json:"text"`
	}
	out := []line{}
	for i := start; i <= end; i++ {
		out = append(out, line{i, lines[i-1]})
	}
	hits := []int{}
	if q := strings.ToLower(r.URL.Query().Get("q")); q != "" {
		for i, text := range lines {
			if strings.Contains(strings.ToLower(text), q) {
				hits = append(hits, i+1)
			}
		}
	}
	writeJSON(w, 200, map[string]any{"name": name, "start": start, "end": end, "total_lines": len(lines), "lines": out, "hits": hits})
}
