package server

// 910B 算子仿真实验室后端接口：
//   GET  /api/lab/templates —— 读取 sandbox/ascend_sim/templates 下的模板清单与 .cpp 源码
//   POST /api/lab/run       —— 在一次性隔离容器中编译并运行 C++17 / Ascend C 仿真代码
//
// 安全边界：
//   1. 所有模板文件通过 os.Root 打开，彻底阻止 ../ 路径穿越与符号链接逃逸；
//   2. 仅允许单层 .cpp 普通文件，并限制单文件不超过 256 KiB；
//   3. --no-sandbox 只读模式下 /api/lab/run 一律返回 503，绝不拉起容器。

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
)

// LabTemplate 910B 算子仿真实验室的单个算子模板。
type LabTemplate struct {
	ID          string   `json:"id"`
	Title       string   `json:"title"`
	Level       string   `json:"level"`
	Category    string   `json:"category"`
	Mode        string   `json:"mode,omitempty"` // "cann_sim" | "cann_cpu" | "sim_legacy"
	Tags        []string `json:"tags,omitempty"`
	Description string   `json:"description"`
	Challenge   string   `json:"challenge,omitempty"`
	Highlights  []string `json:"highlights,omitempty"`
	Code        string   `json:"code"`
}

type labTemplateMeta struct {
	ID          string   `json:"id"`
	Title       string   `json:"title"`
	Level       string   `json:"level"`
	Category    string   `json:"category"`
	Mode        string   `json:"mode"`
	Tags        []string `json:"tags,omitempty"`
	Description string   `json:"description"`
	Challenge   string   `json:"challenge"`
	Highlights  []string `json:"highlights"`
	File        string   `json:"file"`
	Filename    string   `json:"filename"`
	Code        string   `json:"code"`
}

func (s *Server) labDirectory() string {
	if s.labDir != "" {
		return s.labDir
	}
	return filepath.Join("sandbox", "ascend_sim", "templates")
}

func (s *Server) cannLabDirectory() string {
	if s.cannLabDir != "" {
		return s.cannLabDir
	}
	// 当测试仅注入 s.labDir 做隔离单测时，不混入真实 sandbox/cann_templates 目录。
	if s.labDir != "" {
		return ""
	}
	return filepath.Join("sandbox", "cann_templates")
}

// isSafeLabFile 仅允许单层 .cpp 文件名，拒绝路径分隔符、相对跳转与隐藏文件。
func isSafeLabFile(name string) bool {
	if name == "" || strings.HasPrefix(name, ".") {
		return false
	}
	if strings.ContainsAny(name, `/\`) || strings.Contains(name, "..") {
		return false
	}
	if filepath.Base(name) != name {
		return false
	}
	return strings.HasSuffix(name, ".cpp")
}

// readLabFile 在 os.Root 约束下读取模板 .cpp 文件，防路径穿越、防软链逃逸、限体积。
func readLabFile(root *os.Root, name string) (string, error) {
	if !isSafeLabFile(name) {
		return "", fmt.Errorf("非法模板文件名: %q", name)
	}
	f, err := root.Open(name)
	if err != nil {
		return "", err
	}
	defer f.Close()

	st, err := f.Stat()
	if err != nil {
		return "", err
	}
	if !st.Mode().IsRegular() {
		return "", errors.New("模板文件必须是普通文件")
	}
	b, err := io.ReadAll(io.LimitReader(f, maxLabCodeBytes+1))
	if err != nil {
		return "", err
	}
	if len(b) > maxLabCodeBytes {
		return "", errors.New("模板文件过大")
	}
	return string(b), nil
}

// loadLabTemplates 读取 dir 下的 templates.json 与对应 .cpp 文件。
// 目录尚未就绪、JSON 损坏或无可用模板时，优雅回退至内置 AddCustom 模板。
func loadLabTemplates(dir string) []LabTemplate {
	root, err := os.OpenRoot(dir)
	if err != nil {
		return defaultLabTemplates()
	}
	defer root.Close()

	f, err := root.Open("templates.json")
	if err != nil {
		return defaultLabTemplates()
	}
	defer f.Close()

	st, err := f.Stat()
	if err != nil || !st.Mode().IsRegular() {
		return defaultLabTemplates()
	}
	raw, err := io.ReadAll(io.LimitReader(f, 2<<20+1))
	if err != nil || len(raw) > 2<<20 {
		return defaultLabTemplates()
	}

	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return defaultLabTemplates()
	}

	var metas []labTemplateMeta
	if trimmed[0] == '[' {
		if err := json.Unmarshal(trimmed, &metas); err != nil {
			return defaultLabTemplates()
		}
	} else {
		var wrap struct {
			Templates []labTemplateMeta `json:"templates"`
		}
		if err := json.Unmarshal(trimmed, &wrap); err != nil {
			return defaultLabTemplates()
		}
		metas = wrap.Templates
	}

	out := make([]LabTemplate, 0, len(metas))
	for _, m := range metas {
		code := m.Code
		fname := strings.TrimSpace(m.File)
		if fname == "" {
			fname = strings.TrimSpace(m.Filename)
		}
		if fname == "" && code == "" && m.ID != "" {
			fname = m.ID + ".cpp"
		}
		if fname != "" {
			body, err := readLabFile(root, fname)
			if err != nil {
				continue
			}
			code = body
		}
		if strings.TrimSpace(m.ID) == "" || strings.TrimSpace(code) == "" {
			continue
		}
		out = append(out, LabTemplate{
			ID:          m.ID,
			Title:       m.Title,
			Level:       m.Level,
			Category:    m.Category,
			Mode:        strings.TrimSpace(m.Mode),
			Tags:        append([]string(nil), m.Tags...),
			Description: m.Description,
			Challenge:   m.Challenge,
			Highlights:  append([]string(nil), m.Highlights...),
			Code:        code,
		})
	}
	if len(out) == 0 {
		return defaultLabTemplates()
	}
	return out
}

// defaultLabTemplates 在模板目录尚未就绪时返回内置的精简 AddCustom 模板，保证接口永不崩溃。
func defaultLabTemplates() []LabTemplate {
	return []LabTemplate{
		{
			ID:          "add_custom",
			Title:       "AddCustom 向量加（三段流水入门）",
			Level:       "入门",
			Category:    "Vector 算子",
			Description: "演示 Ascend 910B 典型三段流水（CopyIn GM->UB、Compute VecAdd、CopyOut UB->GM）与基础 Tiling 分块。",
			Challenge:   "将 TILE 调整为双缓冲（Double Buffer）切分，并在校验无误的前提下观察轨迹中的搬运/计算节拍。",
			Code: `// Ascend 910B AddCustom 精简仿真模板（内置回退版）
// 三段流水：CopyIn (GM->UB) -> Compute (VecAdd) -> CopyOut (UB->GM)
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    constexpr int N = 256;
    constexpr int TILE = 64;
    std::vector<float> gmX(N), gmY(N), gmZ(N, 0.0f);
    for (int i = 0; i < N; ++i) {
        gmX[i] = static_cast<float>(i) * 0.5f;
        gmY[i] = static_cast<float>(N - i) * 0.25f;
    }

    int tiles = 0;
    for (int offset = 0; offset < N; offset += TILE) {
        std::vector<float> ubX(TILE), ubY(TILE), ubZ(TILE);
        // CopyIn: GM -> UB
        for (int j = 0; j < TILE; ++j) {
            ubX[j] = gmX[offset + j];
            ubY[j] = gmY[offset + j];
        }
        // Compute: Vector Add
        for (int j = 0; j < TILE; ++j) {
            ubZ[j] = ubX[j] + ubY[j];
        }
        // CopyOut: UB -> GM
        for (int j = 0; j < TILE; ++j) {
            gmZ[offset + j] = ubZ[j];
        }
        ++tiles;
    }

    float maxErr = 0.0f;
    for (int i = 0; i < N; ++i) {
        float err = std::fabs(gmZ[i] - (gmX[i] + gmY[i]));
        if (err > maxErr) {
            maxErr = err;
        }
    }

    std::printf("AddCustom finished: N=%d, TILE=%d, tiles=%d, max_err=%.6f\n", N, TILE, tiles, maxErr);
    std::printf("@@NPU_TRACE@@{\"kernel\":\"AddCustom\",\"tiles\":%d,\"max_err\":%.6f}\n", tiles, maxErr);
    return maxErr < 1e-5f ? 0 : 1;
}
`,
		},
	}
}

// ---------------------------------------------------------------------------
// GET /api/lab/templates  |  POST /api/lab/run
// ---------------------------------------------------------------------------

func (s *Server) handleLabTemplates(w http.ResponseWriter, r *http.Request) {
	// 生产环境仅返回官方 CANN 8.5.0 双模式模板（不再混入旧版软仿真假 API 模板）；
	// 仅在单元测试显式注入 s.labDir 时读取指定测试目录。
	if s.labDir != "" {
		var all []LabTemplate
		if s.cannLabDir != "" {
			if _, jerr := os.Stat(filepath.Join(s.cannLabDir, "templates.json")); jerr == nil {
				cannTpls := loadLabTemplates(s.cannLabDir)
				for i := range cannTpls {
					if cannTpls[i].Mode == "" {
						cannTpls[i].Mode = "cann_sim"
					}
				}
				all = append(all, cannTpls...)
			}
		}
		legacy := loadLabTemplates(s.labDirectory())
		for i := range legacy {
			if legacy[i].Mode == "" {
				legacy[i].Mode = "sim_legacy"
			}
		}
		all = append(all, legacy...)
		writeJSON(w, 200, map[string]any{"templates": all})
		return
	}

	cannDir := s.cannLabDirectory()
	cannTpls := loadLabTemplates(cannDir)
	for i := range cannTpls {
		if cannTpls[i].Mode == "" {
			cannTpls[i].Mode = "cann_sim"
		}
	}
	writeJSON(w, 200, map[string]any{"templates": cannTpls})
}

func (s *Server) handleLabRun(w http.ResponseWriter, r *http.Request) {
	type req struct {
		Code       string `json:"code"`
		TemplateID string `json:"template_id"`
		Language   string `json:"language"` // "" | "ascendc" | "python"
		Mode       string `json:"mode"`     // "" | "sim_legacy" | "cann_cpu" | "cann_sim"
	}
	in, ok := decode[req](w, r)
	if !ok {
		return
	}
	if s.noSandbox {
		writeErr(w, 503, "服务以只读模式启动（--no-sandbox），算子仿真已禁用")
		return
	}
	if strings.TrimSpace(in.Code) == "" {
		writeErr(w, 400, "代码不能为空")
		return
	}
	if len(in.Code) > maxLabCodeBytes {
		writeErr(w, 400, "%v", ErrLabCodeTooLarge)
		return
	}
	if s.sandbox == nil {
		writeErr(w, 503, "判题沙箱未初始化")
		return
	}

	lang := strings.ToLower(strings.TrimSpace(in.Language))
	mode := strings.ToLower(strings.TrimSpace(in.Mode))
	var (
		res *LabRunResult
		err error
	)
	switch lang {
	case "", "ascendc", "cpp", "c++":
		switch mode {
		case "", "cann_sim":
			res, err = s.sandbox.RunCannLab(r.Context(), in.Code, "cann_sim")
		case "cann_cpu":
			res, err = s.sandbox.RunCannLab(r.Context(), in.Code, "cann_cpu")
		default:
			writeErr(w, 400, "不支持的仿真模式: %q（已统一使用官方 CANN 8.5.0：仅支持 cann_sim / cann_cpu）", in.Mode)
			return
		}
	case "python", "py":
		res, err = s.sandbox.RunPythonLab(r.Context(), in.Code)
	default:
		writeErr(w, 400, "不支持的语言: %q（仅支持 ascendc / python）", in.Language)
		return
	}
	if err != nil {
		if errors.Is(err, ErrLabCodeEmpty) || errors.Is(err, ErrLabCodeTooLarge) {
			writeErr(w, 400, "%v", err)
			return
		}
		writeErr(w, 500, "仿真运行失败: %v", err)
		return
	}
	writeJSON(w, 200, res)
}
