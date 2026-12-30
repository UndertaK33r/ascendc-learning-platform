package server

// AI 配置的持久化。
//
// 优先级（从高到低）：data/config.json > 启动参数 > 环境变量 > 内置默认。
// 反过来会让"在页面上改完、重启又变回去"这种事反复发生，
// 所以文件一旦存在就是权威，页面上的设置写进去、以它为准。
//
// 安全约定：
//   - 文件权限 0600（只有自己能读）
//   - API Key **永远不会**出现在任何 HTTP 响应里，接口只回 has_key + 掩码
//   - 这个服务默认只监听 127.0.0.1；暴露到公网等于把 key 送人

import (
	"encoding/json"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"
)

type AIConfig struct {
	BaseURL         string `json:"base_url,omitempty"`
	Model           string `json:"model,omitempty"`
	APIKey          string `json:"api_key,omitempty"`
	KeyCleared      bool   `json:"key_cleared,omitempty"`
	ReasoningEffort string `json:"reasoning_effort,omitempty"` // "" | "low" | "medium" | "high"
	ContextWindow   int    `json:"context_window,omitempty"`   // 默认 131072
}

const (
	defaultContextWindow = 131072
	minContextWindow     = 8192
	maxContextWindow     = 2000000
)

func normalizeReasoningEffort(raw string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "default", "auto":
		return "", nil
	case "none", "off":
		return "none", nil
	case "low":
		return "low", nil
	case "medium", "med":
		return "medium", nil
	case "high":
		return "high", nil
	default:
		return "", fmt.Errorf("不支持的思考强度: %q（可选：默认 / low / medium / high）", raw)
	}
}

func normalizeContextWindow(n int) int {
	if n <= 0 {
		return defaultContextWindow
	}
	if n < minContextWindow {
		return minContextWindow
	}
	if n > maxContextWindow {
		return maxContextWindow
	}
	return n
}

// resolveStartupAIConfig 合并启动参数/环境变量与 data/config.json：
//   - 文件中显式设置的字段优先于启动参数/环境变量；
//   - 若用户在页面点击过「清除 Key」（key_cleared=true），重启后不得被环境变量复活；
//   - 所有来源的 BaseURL 统一经 NormalizeBaseURL 规整。
func resolveStartupAIConfig(flagBase, flagModel, flagKey string, fileCfg AIConfig) (AIConfig, string) {
	cfg := AIConfig{
		BaseURL: strings.TrimSpace(flagBase),
		Model:   strings.TrimSpace(flagModel),
		APIKey:  strings.TrimSpace(flagKey),
	}
	src := "启动参数"
	if fileCfg.BaseURL != "" || fileCfg.Model != "" || fileCfg.APIKey != "" || fileCfg.KeyCleared || fileCfg.ReasoningEffort != "" || fileCfg.ContextWindow > 0 {
		src = "data/config.json"
		if fileCfg.BaseURL != "" {
			cfg.BaseURL = strings.TrimSpace(fileCfg.BaseURL)
		}
		if fileCfg.Model != "" {
			cfg.Model = strings.TrimSpace(fileCfg.Model)
		}
		if fileCfg.ReasoningEffort != "" {
			if norm, err := normalizeReasoningEffort(fileCfg.ReasoningEffort); err == nil && norm != "none" {
				cfg.ReasoningEffort = norm
			}
		}
		if fileCfg.ContextWindow > 0 {
			cfg.ContextWindow = normalizeContextWindow(fileCfg.ContextWindow)
		}
		if fileCfg.KeyCleared {
			cfg.APIKey = ""
			cfg.KeyCleared = true
		} else if fileCfg.APIKey != "" {
			cfg.APIKey = strings.TrimSpace(fileCfg.APIKey)
		}
	}
	cfg.ContextWindow = normalizeContextWindow(cfg.ContextWindow)
	if cfg.BaseURL != "" {
		if nb, err := NormalizeBaseURL(cfg.BaseURL); err == nil && nb != "" {
			cfg.BaseURL = nb
		}
	}
	if cfg.BaseURL == "" {
		cfg.BaseURL = "https://api.deepseek.com"
	}
	if cfg.Model == "" {
		cfg.Model = "deepseek-chat"
	}
	return cfg, src
}

// LoadAIConfig 读配置文件；不存在时返回零值，不报错（首次启动就是这种情况）。
func LoadAIConfig(path string) (AIConfig, error) {
	var c AIConfig
	b, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return c, nil
	}
	if err != nil {
		return c, err
	}
	if err := json.Unmarshal(b, &c); err != nil {
		return c, fmt.Errorf("config.json 解析失败: %w", err)
	}
	return c, nil
}

func SaveAIConfig(path string, c AIConfig) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(c, "", "  ")
	if err != nil {
		return err
	}
	// 先写临时文件再 rename：避免进程被杀时留下半个文件。
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// NormalizeBaseURL 容错处理用户粘贴的地址：
//   - 去掉首尾空格和结尾的 /
//   - 没写 scheme 就补 https://
//   - 直接把 .../chat/completions 整个粘进来也能用
func NormalizeBaseURL(raw string) (string, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "", nil
	}
	if !strings.Contains(s, "://") {
		// 本地地址补 http，其余补 https
		if strings.HasPrefix(s, "localhost") || strings.HasPrefix(s, "127.0.0.1") || strings.HasPrefix(s, "0.0.0.0") {
			s = "http://" + s
		} else {
			s = "https://" + s
		}
	}
	u, err := url.Parse(s)
	if err != nil {
		return "", fmt.Errorf("地址解析失败: %w", err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return "", fmt.Errorf("只支持 http/https，收到 %q", u.Scheme)
	}
	if u.Host == "" {
		return "", fmt.Errorf("地址里没有主机名: %q", raw)
	}
	// 用户很可能直接粘了完整端点
	u.Path = strings.TrimSuffix(u.Path, "/chat/completions")
	u.Path = strings.TrimSuffix(u.Path, "/")
	return strings.TrimRight(u.String(), "/"), nil
}

// Validate 只校验"能不能用"，不校验"对不对"——对不对要靠测试连接。
func (c AIConfig) Validate() error {
	if c.Model != "" && strings.ContainsAny(c.Model, " \t\n") {
		return fmt.Errorf("模型名里不能有空格")
	}
	if c.BaseURL != "" {
		if _, err := NormalizeBaseURL(c.BaseURL); err != nil {
			return err
		}
	}
	if _, err := normalizeReasoningEffort(c.ReasoningEffort); err != nil {
		return err
	}
	return nil
}

// MaskKey 给前端看的提示：只留前缀和末四位。
// sk-abcdef...1234 这种掩码足够让人确认"是哪个 key"，又不至于泄露。
func MaskKey(k string) string {
	if k == "" {
		return ""
	}
	if len(k) <= 8 {
		return strings.Repeat("*", len(k))
	}
	head := k
	if i := strings.Index(k, "-"); i > 0 && i < 8 {
		head = k[:i+1]
	} else {
		head = k[:4]
	}
	return head + "····" + k[len(k)-4:]
}
