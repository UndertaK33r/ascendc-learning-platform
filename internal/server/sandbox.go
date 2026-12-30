package server

// 沙箱执行：把学生代码丢进一次性容器里跑测试。
//
// 为什么是容器而不是 goja / 本地 python 子进程：
//   学生代码会 import numpy、会写死循环、会 rm -rf。进程级隔离挡不住这些，
//   而容器能一次性给出四道边界：网络、内存、CPU、进程数。
//
// 四个必须设的边界（少一个就等着出事）：
//   --network none        不许联网（否则有人 pip install 或者扫内网）
//   --memory 384m         不许吃爆内存（否则 Docker Desktop 整机卡死）
//   --pids-limit 128      不许 fork 炸弹
//   context timeout       不许死循环（容器会被 kill）
//
// 一个容易漏的点：临时目录必须放在 **项目自己的 data/tmp 下**，不能放 /tmp。
//   因为 Docker Desktop 只对共享路径做 bind mount，落到 /tmp 的路径可能被拒。
//
// 测试协议（复用 attention-lab 的约定，只把分隔符改成 " | "）：
//   tests.py 每跑完一条打印 "[PASS] 名称" 或 "[FAIL] 名称 | 原因"，
//   最后用退出码表达整体通过（0）或失败（非 0）。

import (
	"bufio"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

// judgeLabel 打在判题容器上的标签。
// 用途：进程被强杀（SIGKILL / 断电）时 defer 跑不到，容器会留在后台烧 CPU；
// 靠这个标签在下次启动时把它们认出来清掉。
const (
	judgeLabel      = "learnplatform=judge"
	npuTracePrefix  = "@@NPU_TRACE@@"
	compileOKMarker = "@@COMPILE_OK@@"
	maxLabCodeBytes = 256 * 1024
	ascendLabCmd    = `g++ -std=c++17 -O2 -pthread -Wall -Wextra -I/opt/ascend_sim/include /work/lab.cpp -o /tmp/lab 2>&1 && echo "@@COMPILE_OK@@" && /tmp/lab`
)

var (
	// ErrLabCodeEmpty 实验室提交代码为空。
	ErrLabCodeEmpty = errors.New("代码不能为空")
	// ErrLabCodeTooLarge 实验室提交代码超过 256 KiB 限制。
	ErrLabCodeTooLarge = fmt.Errorf("代码过长（最大允许 %d KiB）", maxLabCodeBytes/1024)
)

// TestResult 一条测试的结果。
type TestResult struct {
	Name   string `json:"name"`
	Pass   bool   `json:"pass"`
	Detail string `json:"detail,omitempty"`
}

// RunResult 一次运行的完整结果。
type RunResult struct {
	OK         bool            `json:"ok"`
	ExitCode   int             `json:"exit_code"`
	Stdout     string          `json:"stdout"`
	Stderr     string          `json:"stderr"`
	DurationMS int64           `json:"duration_ms"`
	TimedOut   bool            `json:"timed_out"`
	Tests      []TestResult    `json:"tests"`
	Trace      json.RawMessage `json:"trace,omitempty"`
	Error      string          `json:"error,omitempty"`
}

// RunOptions 控制单次课程判题的语言与资源限额。
type RunOptions struct {
	Language string // "python"（默认）或 "ascendc"
	Timeout  int    // 超时秒数，<=0 时按语言采用默认值
}

// LabRunResult 910B 算子仿真实验室单次编译并运行的结果。
type LabRunResult struct {
	OK            bool            `json:"ok"`
	CompileOK     bool            `json:"compile_ok"`
	CompileOutput string          `json:"compile_output,omitempty"`
	ExitCode      int             `json:"exit_code"`
	Stdout        string          `json:"stdout"`
	Stderr        string          `json:"stderr"`
	DurationMs    int64           `json:"duration_ms"`
	TimedOut      bool            `json:"timed_out"`
	Engine        string          `json:"engine,omitempty"`
	Trace         json.RawMessage `json:"trace,omitempty"`
	Error         string          `json:"error,omitempty"`
}

type containerLimits struct {
	CPUs      string
	Memory    string
	PidsLimit string
	Timeout   int
}

func limitsForLanguage(lang string, defaultTimeout int) containerLimits {
	if defaultTimeout <= 0 {
		defaultTimeout = 20
	}
	if strings.EqualFold(strings.TrimSpace(lang), "ascendc") {
		timeout := 90
		if defaultTimeout > timeout {
			timeout = defaultTimeout
		}
		return containerLimits{
			CPUs:      "2",
			Memory:    "2g",
			PidsLimit: "512",
			Timeout:   timeout,
		}
	}
	return containerLimits{
		CPUs:      "1",
		Memory:    "384m",
		PidsLimit: "128",
		Timeout:   defaultTimeout,
	}
}

// Sandbox 一次性容器执行器。
type Sandbox struct {
	Image         string
	CannImage     string // 官方 CANN 8.5.0 Toolkit 镜像（如 cann-cpu-sim:8.5.0）
	CannRunnerDir string // 宿主机 sandbox/cann_runner 目录（只读挂载到容器 /opt/cann_runner）
	WorkRoot      string // 宿主机上的临时目录根，必须在 Docker 共享路径内
	Default       int    // 默认超时秒数
}

func NewSandbox(image, workRoot string, def int) *Sandbox {
	if def <= 0 {
		def = 20
	}
	// docker 的 -v 只接受**绝对路径**，传相对路径会被当成 volume 名并直接报错。
	// 踩过一次：先是 125 退出码，报"includes invalid characters for a local volume name"。
	if abs, err := filepath.Abs(workRoot); err == nil {
		workRoot = abs
	}
	runnerDir := filepath.Join("sandbox", "cann_runner")
	if abs, err := filepath.Abs(runnerDir); err == nil {
		runnerDir = abs
	}
	return &Sandbox{
		Image:         image,
		CannImage:     "cann-cpu-sim:8.5.0",
		CannRunnerDir: runnerDir,
		WorkRoot:      workRoot,
		Default:       def,
	}
}

// CannAvailable 检查官方 CANN CPU/camodel 镜像是否可用。
func (s *Sandbox) CannAvailable(ctx context.Context) error {
	img := s.CannImage
	if img == "" {
		img = "cann-cpu-sim:8.5.0"
	}
	c, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	if _, err := exec.LookPath("docker"); err != nil {
		return errors.New("找不到 docker 命令：启动 Docker / Colima 后重试")
	}
	out, err := exec.CommandContext(c, "docker", "image", "inspect", img, "--format", "{{.Id}}").CombinedOutput()
	if err != nil {
		return fmt.Errorf("官方 CANN 镜像 %s 不存在（先跑 sandbox/build_cann_cpu.sh）: %s", img, strings.TrimSpace(string(out)))
	}
	return nil
}

// Available 检查 docker 是否可用，启动时就检查，别等学生点了运行才发现。
func (s *Sandbox) Available(ctx context.Context) error {
	c, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	if _, err := exec.LookPath("docker"); err != nil {
		return errors.New("找不到 docker 命令：装 Docker Desktop 后重试")
	}
	out, err := exec.CommandContext(c, "docker", "image", "inspect", s.Image, "--format", "{{.Id}}").CombinedOutput()
	if err != nil {
		return fmt.Errorf("镜像 %s 不存在（先跑 sandbox/build.sh）: %s", s.Image, strings.TrimSpace(string(out)))
	}
	return nil
}

// Run 把 studentFiles 写进临时目录，叠加服务端的 tests，然后在容器里跑。
// 保持原有签名向后兼容（默认按 python 课程限额执行）。
func (s *Sandbox) Run(ctx context.Context, studentFiles map[string]string, tests string, timeout int) RunResult {
	return s.RunWithOptions(ctx, studentFiles, tests, RunOptions{Timeout: timeout})
}

// RunWithOptions 把 studentFiles 写进临时目录，叠加服务端的 tests，按语言资源限额在容器里跑。
func (s *Sandbox) RunWithOptions(ctx context.Context, studentFiles map[string]string, tests string, opts RunOptions) RunResult {
	lim := limitsForLanguage(opts.Language, s.Default)
	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = lim.Timeout
	}
	start := time.Now()

	if err := os.MkdirAll(s.WorkRoot, 0o755); err != nil {
		return RunResult{Error: "创建临时目录失败: " + err.Error()}
	}
	dir, err := os.MkdirTemp(s.WorkRoot, "run-")
	if err != nil {
		return RunResult{Error: "创建临时目录失败: " + err.Error()}
	}
	defer os.RemoveAll(dir)

	// 只写学生提交的文件；文件名由调用方按 editable 白名单校验过，此处再做纵深防御
	for name, body := range studentFiles {
		if name == "" || name == "tests.py" || strings.ContainsAny(name, `/\`) || strings.Contains(name, "..") {
			return RunResult{Error: fmt.Sprintf("非法文件名: %q", name)}
		}
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			return RunResult{Error: "写入文件失败: " + err.Error()}
		}
	}
	// tests.py 永远用服务端那份覆盖，学生改了也没用
	if err := os.WriteFile(filepath.Join(dir, "tests.py"), []byte(tests), 0o644); err != nil {
		return RunResult{Error: "写入测试失败: " + err.Error()}
	}
	// 学生代码需要可读写自己的产物时用这个（有些练习会写临时文件）
	if err := os.MkdirAll(filepath.Join(dir, ".tmp"), 0o777); err != nil {
		return RunResult{Error: "创建 .tmp 失败: " + err.Error()}
	}

	cctx, cancel := context.WithTimeout(ctx, time.Duration(timeout)*time.Second)
	defer cancel()

	// 容器名必须唯一：并发跑两个练习时名字撞了，docker 会直接报错。
	name := uniqueContainerName()

	args := s.buildRunArgs(name, dir, lim, opts.Language)
	cmd := exec.CommandContext(cctx, "docker", args...)

	var out, errb limitedBuffer
	cmd.Stdout, cmd.Stderr = &out, &errb
	runErr := cmd.Run()

	cleanOut, trace := extractNPUTrace(out.String())
	res := RunResult{
		Stdout:     cleanOut,
		Stderr:     errb.String(),
		DurationMS: time.Since(start).Milliseconds(),
		Tests:      parseTests(cleanOut),
		Trace:      trace,
	}

	// **关键**：超时/取消时，exec.CommandContext 只杀了 docker CLI 这个客户端，
	// 容器在 daemon 那边照跑不误——学生写的死循环会一直烧 CPU 到天荒地老。
	// `--rm` 也救不了：它只在容器**自己退出**时才清理，容器没退出就永远留着。
	// 所以这里显式 docker rm -f 把它连锅端。
	//
	// 顺序：这里必须赶在函数末尾的 os.RemoveAll(dir) 之前把容器干掉，
	// 否则容器还挂着那个目录就把它删了。
	if cctx.Err() != nil {
		s.forceRemoveContainer(name)
		if cctx.Err() == context.DeadlineExceeded {
			res.TimedOut = true
			res.Error = fmt.Sprintf("超过 %d 秒被强制终止（怀疑是死循环，或复杂度写高了）", timeout)
		} else {
			// 父 context 被取消 = 前端断连 / 服务关停，不是学生的锅
			res.Error = "请求已取消，容器已回收"
		}
		return res
	}
	if runErr != nil {
		var ee *exec.ExitError
		if errors.As(runErr, &ee) {
			res.ExitCode = ee.ExitCode()
		} else {
			// 容器可能已经起来但 CLI 挂了（比如被手动 kill），同样要收干净
			s.forceRemoveContainer(name)
			res.Error = "启动容器失败: " + runErr.Error()
			return res
		}
	}
	res.OK = res.ExitCode == 0
	return res
}

func (s *Sandbox) buildRunArgs(name, dir string, lim containerLimits, lang string) []string {
	isAscendC := strings.EqualFold(strings.TrimSpace(lang), "ascendc")
	img := s.Image
	if img == "" {
		img = "learn-py:3.11"
	}
	if isAscendC {
		img = s.CannImage
		if img == "" {
			img = "cann-cpu-sim:8.5.0"
		}
	}
	args := []string{
		"run", "--rm",
		"--name", name,
		"--label", judgeLabel,
		"--network", "none",
		"--cpus", lim.CPUs,
		"--memory", lim.Memory, "--memory-swap", lim.Memory,
		"--pids-limit", lim.PidsLimit,
		"--cap-drop", "ALL",
		"--security-opt", "no-new-privileges",
		"-e", "PYTHONUNBUFFERED=1",
		"-e", "OMP_NUM_THREADS=1", // 防止 numpy 开满线程把 4 核全占了
		"-e", "OPENBLAS_NUM_THREADS=1",
		"-e", "TMPDIR=/work/.tmp",
		"-v", dir + ":/work",
	}
	if isAscendC {
		runnerDir := s.CannRunnerDir
		if runnerDir == "" {
			runnerDir = filepath.Join("sandbox", "cann_runner")
		}
		if absRunner, err := filepath.Abs(runnerDir); err == nil {
			args = append(args, "-v", absRunner+":/opt/cann_runner:ro")
		}
	}
	args = append(args,
		"-w", "/work",
		img,
		"python3", "-u", "/work/tests.py",
	)
	return args
}

func (s *Sandbox) buildLabArgs(name, dir string) []string {
	img := s.Image
	if img == "" {
		img = "learn-py:3.11"
	}
	return []string{
		"run", "--rm",
		"--name", name,
		"--label", judgeLabel,
		"--network", "none",
		"--memory", "768m", "--memory-swap", "768m",
		"--cpus", "1.5",
		"--pids-limit", "256",
		"--cap-drop", "ALL",
		"--security-opt", "no-new-privileges",
		"-v", dir + ":/work",
		"-w", "/work",
		img,
		"bash", "-lc", ascendLabCmd,
	}
}

// RunAscendLab 在隔离容器内编译并运行 910B 算子仿真实验室的 C++17 代码。
func (s *Sandbox) RunAscendLab(ctx context.Context, code string) (*LabRunResult, error) {
	if strings.TrimSpace(code) == "" {
		return nil, ErrLabCodeEmpty
	}
	if len(code) > maxLabCodeBytes {
		return nil, ErrLabCodeTooLarge
	}

	lim := limitsForLanguage("ascendc", s.Default)
	timeout := lim.Timeout
	start := time.Now()

	if err := os.MkdirAll(s.WorkRoot, 0o755); err != nil {
		return nil, fmt.Errorf("创建临时目录失败: %w", err)
	}
	dir, err := os.MkdirTemp(s.WorkRoot, "lab-")
	if err != nil {
		return nil, fmt.Errorf("创建临时目录失败: %w", err)
	}
	defer os.RemoveAll(dir)

	if err := os.WriteFile(filepath.Join(dir, "lab.cpp"), []byte(code), 0o644); err != nil {
		return nil, fmt.Errorf("写入 lab.cpp 失败: %w", err)
	}

	cctx, cancel := context.WithTimeout(ctx, time.Duration(timeout)*time.Second)
	defer cancel()

	name := uniqueContainerName()
	args := s.buildLabArgs(name, dir)
	cmd := exec.CommandContext(cctx, "docker", args...)

	var out, errb limitedBuffer
	cmd.Stdout, cmd.Stderr = &out, &errb
	runErr := cmd.Run()

	compileOK, compileOut, runStdout, runStderr := parseLabOutput(out.String(), errb.String())
	var cleanOut string
	var trace json.RawMessage
	if compileOK {
		cleanOut, trace = extractNPUTrace(runStdout)
	}
	res := &LabRunResult{
		CompileOK:     compileOK,
		CompileOutput: compileOut,
		Stdout:        cleanOut,
		Stderr:        runStderr,
		DurationMs:    time.Since(start).Milliseconds(),
		Trace:         trace,
	}

	if cctx.Err() != nil {
		s.forceRemoveContainer(name)
		if cctx.Err() == context.DeadlineExceeded {
			res.TimedOut = true
			res.Error = fmt.Sprintf("超过 %d 秒被强制终止（怀疑是死循环，或编译运行耗时过长）", timeout)
		} else {
			res.Error = "请求已取消，容器已回收"
		}
		return res, nil
	}
	if runErr != nil {
		var ee *exec.ExitError
		if errors.As(runErr, &ee) {
			res.ExitCode = ee.ExitCode()
		} else {
			s.forceRemoveContainer(name)
			res.Error = "启动容器失败: " + runErr.Error()
			return res, nil
		}
	}
	res.OK = res.CompileOK && res.ExitCode == 0
	res.Engine = "sim_legacy"
	return res, nil
}

func (s *Sandbox) buildCannLabArgs(name, dir, mode string) ([]string, error) {
	img := s.CannImage
	if img == "" {
		img = "cann-cpu-sim:8.5.0"
	}
	runnerDir := s.CannRunnerDir
	if runnerDir == "" {
		runnerDir = filepath.Join("sandbox", "cann_runner")
	}
	absRunner, err := filepath.Abs(runnerDir)
	if err != nil {
		return nil, fmt.Errorf("解析 cann_runner 路径失败: %w", err)
	}
	return []string{
		"run", "--rm",
		"--name", name,
		"--label", judgeLabel,
		"--network", "none",
		"--memory", "2g", "--memory-swap", "2g",
		"--cpus", "2",
		"--pids-limit", "512",
		"--cap-drop", "ALL",
		"--security-opt", "no-new-privileges",
		"-v", dir + ":/work",
		"-v", absRunner + ":/opt/cann_runner:ro",
		"-w", "/work",
		img,
		"python3", "-u", "/opt/cann_runner/cann_lab_runner.py",
		"--mode", mode,
		"--src", "/work/lab.cpp",
	}, nil
}

// RunCannLab 在官方 CANN 8.5.0 隔离容器内运行 Ascend C 代码：
//   - mode == "cann_cpu": tikicpulib::Ascend910B1 CPU 孪生调试
//   - mode == "cann_sim": bisheng/ccec 编译 + Ascend910B1 camodel + msprof op simulator
func (s *Sandbox) RunCannLab(ctx context.Context, code, mode string) (*LabRunResult, error) {
	if strings.TrimSpace(code) == "" {
		return nil, ErrLabCodeEmpty
	}
	if len(code) > maxLabCodeBytes {
		return nil, ErrLabCodeTooLarge
	}
	mode = strings.ToLower(strings.TrimSpace(mode))
	if mode != "cann_cpu" && mode != "cann_sim" {
		return nil, fmt.Errorf("不支持的 CANN 运行模式: %q", mode)
	}

	timeout := 45
	if mode == "cann_sim" {
		timeout = 90
	}
	start := time.Now()

	if err := os.MkdirAll(s.WorkRoot, 0o755); err != nil {
		return nil, fmt.Errorf("创建临时目录失败: %w", err)
	}
	dir, err := os.MkdirTemp(s.WorkRoot, "cannlab-")
	if err != nil {
		return nil, fmt.Errorf("创建临时目录失败: %w", err)
	}
	defer os.RemoveAll(dir)

	if err := os.WriteFile(filepath.Join(dir, "lab.cpp"), []byte(code), 0o644); err != nil {
		return nil, fmt.Errorf("写入 lab.cpp 失败: %w", err)
	}

	name := uniqueContainerName()
	args, err := s.buildCannLabArgs(name, dir, mode)
	if err != nil {
		return nil, err
	}

	cctx, cancel := context.WithTimeout(ctx, time.Duration(timeout)*time.Second)
	defer cancel()

	cmd := exec.CommandContext(cctx, "docker", args...)
	var out, errb limitedBuffer
	cmd.Stdout, cmd.Stderr = &out, &errb
	runErr := cmd.Run()

	compileOK, compileOut, runStdout, runStderr := parseLabOutput(out.String(), errb.String())
	var cleanOut string
	var trace json.RawMessage
	if compileOK {
		cleanOut, trace = extractNPUTrace(runStdout)
	}
	res := &LabRunResult{
		CompileOK:     compileOK,
		CompileOutput: compileOut,
		Stdout:        cleanOut,
		Stderr:        runStderr,
		DurationMs:    time.Since(start).Milliseconds(),
		Engine:        mode,
		Trace:         trace,
	}

	if cctx.Err() != nil {
		s.forceRemoveContainer(name)
		if cctx.Err() == context.DeadlineExceeded {
			res.TimedOut = true
			res.Error = fmt.Sprintf("超过 %d 秒被强制终止（官方 %s 编译或仿真超时）", timeout, mode)
		} else {
			res.Error = "请求已取消，容器已回收"
		}
		return res, nil
	}
	if runErr != nil {
		var ee *exec.ExitError
		if errors.As(runErr, &ee) {
			res.ExitCode = ee.ExitCode()
		} else {
			s.forceRemoveContainer(name)
			res.Error = "启动 CANN 容器失败: " + runErr.Error()
			return res, nil
		}
	}
	res.OK = res.CompileOK && res.ExitCode == 0
	return res, nil
}

func (s *Sandbox) buildPythonLabArgs(name, dir string) []string {
	img := s.Image
	if img == "" {
		img = "learn-py:3.11"
	}
	return []string{
		"run", "--rm",
		"--name", name,
		"--label", judgeLabel,
		"--network", "none",
		"--memory", "384m", "--memory-swap", "384m",
		"--cpus", "1.5",
		"--pids-limit", "128",
		"--cap-drop", "ALL",
		"--security-opt", "no-new-privileges",
		"-e", "PYTHONUNBUFFERED=1",
		"-e", "OMP_NUM_THREADS=1",
		"-e", "OPENBLAS_NUM_THREADS=1",
		"-e", "TMPDIR=/work/.tmp",
		"-v", dir + ":/work",
		"-w", "/work",
		img,
		"python3", "-u", "/work/lab.py",
	}
}

// RunPythonLab 在隔离容器内运行纯净编码页的 Python 3 / NumPy 自由代码。
func (s *Sandbox) RunPythonLab(ctx context.Context, code string) (*LabRunResult, error) {
	if strings.TrimSpace(code) == "" {
		return nil, ErrLabCodeEmpty
	}
	if len(code) > maxLabCodeBytes {
		return nil, ErrLabCodeTooLarge
	}

	lim := limitsForLanguage("python", s.Default)
	timeout := lim.Timeout
	start := time.Now()

	if err := os.MkdirAll(s.WorkRoot, 0o755); err != nil {
		return nil, fmt.Errorf("创建临时目录失败: %w", err)
	}
	dir, err := os.MkdirTemp(s.WorkRoot, "pylab-")
	if err != nil {
		return nil, fmt.Errorf("创建临时目录失败: %w", err)
	}
	defer os.RemoveAll(dir)

	if err := os.MkdirAll(filepath.Join(dir, ".tmp"), 0o777); err != nil {
		return nil, fmt.Errorf("创建 .tmp 失败: %w", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "lab.py"), []byte(code), 0o644); err != nil {
		return nil, fmt.Errorf("写入 lab.py 失败: %w", err)
	}

	cctx, cancel := context.WithTimeout(ctx, time.Duration(timeout)*time.Second)
	defer cancel()

	name := uniqueContainerName()
	args := s.buildPythonLabArgs(name, dir)
	cmd := exec.CommandContext(cctx, "docker", args...)

	var out, errb limitedBuffer
	cmd.Stdout, cmd.Stderr = &out, &errb
	runErr := cmd.Run()

	cleanOut, trace := extractNPUTrace(out.String())
	res := &LabRunResult{
		CompileOK:  true,
		Stdout:     cleanOut,
		Stderr:     errb.String(),
		DurationMs: time.Since(start).Milliseconds(),
		Trace:      trace,
	}

	if cctx.Err() != nil {
		s.forceRemoveContainer(name)
		if cctx.Err() == context.DeadlineExceeded {
			res.TimedOut = true
			res.Error = fmt.Sprintf("超过 %d 秒被强制终止（怀疑是死循环，或计算量过大）", timeout)
		} else {
			res.Error = "请求已取消，容器已回收"
		}
		return res, nil
	}
	if runErr != nil {
		var ee *exec.ExitError
		if errors.As(runErr, &ee) {
			res.ExitCode = ee.ExitCode()
		} else {
			s.forceRemoveContainer(name)
			res.Error = "启动容器失败: " + runErr.Error()
			return res, nil
		}
	}
	res.OK = res.ExitCode == 0
	return res, nil
}

// parseLabOutput 根据 @@COMPILE_OK@@ 标记把编译期与运行期输出分开。
func parseLabOutput(rawStdout, rawStderr string) (compileOK bool, compileOut, runStdout, runStderr string) {
	lines := strings.Split(rawStdout, "\n")
	markerIdx := -1
	for i, line := range lines {
		if strings.TrimRight(line, "\r") == compileOKMarker {
			markerIdx = i
			break
		}
	}
	if markerIdx < 0 {
		compileOut = strings.TrimSpace(rawStdout)
		errTrim := strings.TrimSpace(rawStderr)
		if compileOut != "" && errTrim != "" {
			compileOut = compileOut + "\n" + errTrim
		} else if compileOut == "" {
			compileOut = errTrim
		}
		return false, compileOut, "", compileOut
	}
	compileOut = strings.TrimSpace(strings.Join(lines[:markerIdx], "\n"))
	runStdout = strings.Join(lines[markerIdx+1:], "\n")
	return true, compileOut, runStdout, rawStderr
}

// extractNPUTrace 扫描 stdout 各行，剥离所有 @@NPU_TRACE@@... 行，
// 并将最后一个合法 JSON 负载作为硬件轨迹返回，保证控制台日志干净。
func extractNPUTrace(stdout string) (cleanStdout string, trace json.RawMessage) {
	if !strings.Contains(stdout, npuTracePrefix) {
		return stdout, nil
	}
	lines := strings.Split(stdout, "\n")
	kept := make([]string, 0, len(lines))
	foundTraceLine := false
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, npuTracePrefix) {
			foundTraceLine = true
			payload := strings.TrimSpace(trimmed[len(npuTracePrefix):])
			if len(payload) > 0 && json.Valid([]byte(payload)) {
				trace = append(json.RawMessage(nil), payload...)
			}
			continue
		}
		kept = append(kept, line)
	}
	if !foundTraceLine {
		return stdout, nil
	}
	return strings.Join(kept, "\n"), trace
}

// uniqueContainerName 生成一个本次运行专用的容器名。
// 用随机后缀而不是时间戳：同一毫秒内发起两次判题也会撞名。
func uniqueContainerName() string {
	var b [4]byte
	if _, err := rand.Read(b[:]); err != nil {
		// 随机源坏了也不能让判题挂掉，退化成 pid+时间凑合
		return fmt.Sprintf("lp-judge-%d-%d", os.Getpid(), time.Now().UnixNano())
	}
	return fmt.Sprintf("lp-judge-%d-%s", os.Getpid(), hex.EncodeToString(b[:]))
}

// forceRemoveContainer 强杀并删除容器。
//
// 用独立的 context：传进来的那个已经超时了，不能再用。
// 找不到容器是正常情况（容器自己跑完了，--rm 已经清掉），忽略即可。
func (s *Sandbox) forceRemoveContainer(name string) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_ = exec.CommandContext(ctx, "docker", "rm", "-f", name).Run()
}

// CleanupStaleContainers 清理上次运行残留的判题容器。
//
// 场景：服务进程被 SIGKILL / 机器断电，defer 没机会跑，
// 容器就留在后台一直烧 CPU（实测见过一个跑了 2 天的）。
// 启动时扫一遍带 judgeLabel 标签的容器，把它们都收掉。
//
// 这个服务默认只监听一个固定端口，同时只会有一个实例在跑，
// 所以「带标签的都是自己的残留」这个假设成立。
func (s *Sandbox) CleanupStaleContainers(ctx context.Context) int {
	c, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()

	out, err := exec.CommandContext(c, "docker", "ps", "-q", "--filter", "label="+judgeLabel).Output()
	if err != nil {
		return 0
	}
	ids := strings.Fields(string(out))
	for _, id := range ids {
		_ = exec.CommandContext(c, "docker", "rm", "-f", id).Run()
	}
	return len(ids)
}

// parseTests 从 stdout 里抽 [PASS]/[FAIL] 行，给学生一个结构化的结果，
// 而不是让他自己在一堆输出里找红字。
func parseTests(stdout string) []TestResult {
	var tests []TestResult
	sc := bufio.NewScanner(strings.NewReader(stdout))
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		switch {
		case strings.HasPrefix(line, "[PASS]"):
			tests = append(tests, TestResult{Name: strings.TrimSpace(line[len("[PASS]"):]), Pass: true})
		case strings.HasPrefix(line, "[FAIL]"):
			rest := strings.TrimSpace(line[len("[FAIL]"):])
			// 用 " | " 分隔名称和原因：测试名里本来就有空格和冒号，按空格切会切错。
			name, detail := rest, ""
			if i := strings.Index(rest, " | "); i > 0 {
				name, detail = rest[:i], strings.TrimSpace(rest[i+3:])
			}
			tests = append(tests, TestResult{Name: name, Pass: false, Detail: detail})
		}
	}
	return tests
}

// limitedBuffer 防止学生代码往 stdout 里刷几十兆把服务端撑爆。
type limitedBuffer struct {
	buf strings.Builder
}

const maxOutput = 256 * 1024

func (b *limitedBuffer) Write(p []byte) (int, error) {
	if b.buf.Len() < maxOutput {
		remain := maxOutput - b.buf.Len()
		if len(p) > remain {
			b.buf.Write(p[:remain])
			b.buf.WriteString("\n...[输出过长，已截断]\n")
		} else {
			b.buf.Write(p)
		}
	}
	return len(p), nil
}

func (b *limitedBuffer) String() string { return b.buf.String() }
