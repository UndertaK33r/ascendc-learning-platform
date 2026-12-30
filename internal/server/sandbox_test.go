package server

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// 判题镜像不一定在，跳过而不是失败——CI 上没 docker 也能跑。
func requireSandbox(t *testing.T) *Sandbox {
	t.Helper()
	if _, err := exec.LookPath("docker"); err != nil {
		t.Skip("没有 docker，跳过")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	sbx := NewSandbox("learn-py:3.11", testWorkRoot(t), 20)
	if err := sbx.Available(ctx); err != nil {
		t.Skipf("判题镜像不可用，跳过：%v", err)
	}
	return sbx
}

// testWorkRoot 给测试用的临时目录。
//
// 必须放在**项目目录下面**，不能直接用 t.TempDir()：
// Docker Desktop 只共享 ~/ 和 /Volumes 这些路径，
// t.TempDir() 落在 /var/folders 下，bind mount 会被拒（表现为容器里看不到文件）。
func testWorkRoot(t *testing.T) string {
	t.Helper()
	root, err := filepath.Abs(filepath.Join("data", "tmp", "test"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(root, 0o755); err != nil {
		t.Fatal(err)
	}
	return root
}

// 列出当前所有带判题标签的容器
func judgeContainers(t *testing.T) []string {
	t.Helper()
	out, err := exec.Command("docker", "ps", "-q", "--filter", "label="+judgeLabel).Output()
	if err != nil {
		t.Fatal(err)
	}
	return strings.Fields(string(out))
}

// TestTimeoutKillsContainer 是这次修复的核心回归测试。
//
// 学生代码写了个死循环 → 判题超时 →
// 修复前：docker CLI 被 kill，容器在后台继续烧 CPU（实测见过一个跑 2 天的）
// 修复后：容器必须被 rm -f 掉
func TestTimeoutKillsContainer(t *testing.T) {
	sbx := requireSandbox(t)

	before := judgeContainers(t)
	t.Logf("测试前已有容器：%v", before)

	// 一个死循环的 tests.py
	loop := "import time\nprint('[PASS] started', flush=True)\nwhile True:\n    time.sleep(1)\n"

	res := sbx.Run(context.Background(), map[string]string{}, loop, 3)

	if !res.TimedOut {
		t.Fatalf("应该超时，实际 exit=%d error=%q", res.ExitCode, res.Error)
	}
	t.Logf("超时信息：%s", res.Error)

	// 给 daemon 一点时间把容器收掉
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		after := judgeContainers(t)
		if len(after) <= len(before) {
			t.Log("✅ 超时后容器已被回收")
			return
		}
		time.Sleep(300 * time.Millisecond)
	}

	after := judgeContainers(t)
	t.Errorf("❌ 超时后容器还活着：before=%v after=%v", before, after)
	// 收拾一下，别把测试环境搞脏
	for _, id := range after {
		_ = exec.Command("docker", "rm", "-f", id).Run()
	}
}

// TestNormalRunLeavesNoContainer 正常跑完的容器必须被 --rm 收掉。
func TestNormalRunLeavesNoContainer(t *testing.T) {
	sbx := requireSandbox(t)

	before := len(judgeContainers(t))
	ok := "print('[PASS] fine', flush=True)\n"
	res := sbx.Run(context.Background(), map[string]string{}, ok, 20)
	if !res.OK {
		t.Fatalf("正常测试应该通过：exit=%d stderr=%s", res.ExitCode, res.Stderr)
	}

	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if len(judgeContainers(t)) <= before {
			return
		}
		time.Sleep(200 * time.Millisecond)
	}
	t.Errorf("正常跑完却留下了容器：%v", judgeContainers(t))
}

// TestCleanupStaleContainers 模拟「上次进程被强杀，容器残留」。
func TestCleanupStaleContainers(t *testing.T) {
	sbx := requireSandbox(t)

	// 造一个带标签的容器（不自动删），模拟残留
	name := "lp-stale-test-" + uniqueContainerName()
	cmd := exec.Command("docker", "run", "-d", "--name", name, "--label", judgeLabel,
		"--network", "none", "learn-py:3.11", "sleep", "300")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Skipf("造不出测试容器，跳过：%v %s", err, out)
	}
	defer func() { _ = exec.Command("docker", "rm", "-f", name).Run() }()

	if len(judgeContainers(t)) == 0 {
		t.Fatal("测试容器没被列出来，标签过滤有问题")
	}

	n := sbx.CleanupStaleContainers(context.Background())
	t.Logf("清理了 %d 个残留容器", n)
	if n < 1 {
		t.Error("应该至少清理 1 个")
	}

	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if len(judgeContainers(t)) == 0 {
			t.Log("✅ 残留容器被清理干净")
			return
		}
		time.Sleep(200 * time.Millisecond)
	}
	t.Errorf("残留容器没清干净：%v", judgeContainers(t))
}

// TestUniqueContainerName 名字必须唯一，否则并发判题会撞名。
func TestUniqueContainerName(t *testing.T) {
	seen := map[string]bool{}
	for i := 0; i < 1000; i++ {
		n := uniqueContainerName()
		if seen[n] {
			t.Fatalf("容器名重复了：%s", n)
		}
		seen[n] = true
		if !strings.HasPrefix(n, "lp-judge-") {
			t.Errorf("容器名格式不对：%s", n)
		}
	}
}

// TestParseTests 顺带覆盖一下结果解析（判题链路的前半段）。
func TestParseTests(t *testing.T) {
	out := "[PASS] 导入 solution.py\n[FAIL] 输出形状 | 形状应为 (2,5,8)，实际 (2, 4, 8)\n[FAIL] 没分隔符的情况\n"
	got := parseTests(out)
	if len(got) != 3 {
		t.Fatalf("解析出 %d 条，应为 3 条", len(got))
	}
	if !got[0].Pass || got[0].Name != "导入 solution.py" {
		t.Errorf("第 1 条解析错：%+v", got[0])
	}
	if got[1].Pass {
		t.Error("第 2 条应该是失败")
	}
	if got[1].Name != "输出形状" {
		t.Errorf("测试名里含空格，不该被切错：%q", got[1].Name)
	}
	if !strings.Contains(got[1].Detail, "形状应为") {
		t.Errorf("失败原因没解析出来：%q", got[1].Detail)
	}
	if got[2].Name != "没分隔符的情况" || got[2].Detail != "" {
		t.Errorf("没有分隔符时应该整体当名字：%+v", got[2])
	}
}

func TestMain(m *testing.M) {
	os.Exit(m.Run())
}
