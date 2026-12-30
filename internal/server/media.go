package server

// 只读安全媒体服务：
//   GET /media/{path...} —— 读取本地 media/ 目录下的教学图解（SVG / PNG / JPG / WebP）
//
// 安全边界：
//   1. 通过 os.OpenRoot 严格限制在 mediaDir 内，阻止 ../ 路径穿越与软链逃逸；
//   2. 仅允许白名单图片后缀，且仅限普通文件；
//   3. 单文件上限 8 MiB，响应附带精确 Content-Type 与 X-Content-Type-Options: nosniff。

import (
	"errors"
	"io"
	"net/http"
	"os"
	"path"
	"strconv"
	"strings"
)

const maxMediaBytes = 8 << 20 // 8 MiB

var mediaContentTypes = map[string]string{
	".svg":  "image/svg+xml; charset=utf-8",
	".png":  "image/png",
	".jpg":  "image/jpeg",
	".jpeg": "image/jpeg",
	".webp": "image/webp",
}

func (s *Server) mediaDirectory() string {
	if s.mediaDir != "" {
		return s.mediaDir
	}
	return "media"
}

func validateMediaPath(relPath string) (string, error) {
	if relPath == "" || strings.HasPrefix(relPath, "/") || strings.Contains(relPath, "\\") || strings.ContainsRune(relPath, 0) {
		return "", errors.New("非法媒体路径")
	}
	for _, seg := range strings.Split(relPath, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return "", errors.New("非法媒体路径段")
		}
	}
	ext := strings.ToLower(path.Ext(relPath))
	ct, ok := mediaContentTypes[ext]
	if !ok {
		return "", errors.New("不支持的媒体类型")
	}
	return ct, nil
}

// readMedia 在 os.Root 边界内只读加载媒体文件。
func readMedia(dir, relPath string) ([]byte, string, error) {
	contentType, err := validateMediaPath(relPath)
	if err != nil {
		return nil, "", err
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, "", err
	}
	defer root.Close()

	f, err := root.Open(relPath)
	if err != nil {
		return nil, "", err
	}
	defer f.Close()

	st, err := f.Stat()
	if err != nil {
		return nil, "", err
	}
	if !st.Mode().IsRegular() {
		return nil, "", errors.New("媒体资源必须是普通文件")
	}
	if st.Size() > maxMediaBytes {
		return nil, "", errors.New("媒体文件超出大小限制")
	}

	data, err := io.ReadAll(io.LimitReader(f, maxMediaBytes+1))
	if err != nil {
		return nil, "", err
	}
	if len(data) > maxMediaBytes {
		return nil, "", errors.New("媒体文件超出大小限制")
	}
	return data, contentType, nil
}

func (s *Server) handleMedia(w http.ResponseWriter, r *http.Request) {
	relPath := r.PathValue("path")
	data, contentType, err := readMedia(s.mediaDirectory(), relPath)
	if err != nil {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", contentType)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Cache-Control", "public, max-age=300")
	w.Header().Set("Content-Length", strconv.Itoa(len(data)))
	w.WriteHeader(http.StatusOK)
	if r.Method != http.MethodHead {
		_, _ = w.Write(data)
	}
}
