package server

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

// TestSnapshotDeepCopy 验证 Snapshot 返回的是**深拷贝**。
//
// 这不是洁癖：浅拷贝会让快照和活数据共用同一张 map，
// 而 JSON 序列化发生在锁外——并发写就会撞上 Go runtime 的
// "concurrent map iteration and map write"（fatal error，进程直接死）。
func TestSnapshotDeepCopy(t *testing.T) {
	dir := t.TempDir()
	ps, err := NewProgressStore(filepath.Join(dir, "progress.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := ps.Update("01-attention", func(p *LessonProgress) {
		p.Code["solution.py"] = "print(1)"
		p.Quiz["q1"] = QuizAnswer{Answer: "A", Correct: boolPtr(true)}
	}); err != nil {
		t.Fatal(err)
	}

	snap := ps.Snapshot()
	got := snap["01-attention"]

	// 改快照里的 map，不应该影响底层的活数据
	got.Code["solution.py"] = "print(999)"
	got.Quiz["q1"] = QuizAnswer{Answer: "B"}

	// 再取一次快照，看底层有没有被污染
	fresh := ps.Snapshot()["01-attention"]
	if fresh.Code["solution.py"] != "print(1)" {
		t.Errorf("快照污染了活数据：Code[solution.py] = %q", fresh.Code["solution.py"])
	}
	if fresh.Quiz["q1"].Answer != "A" {
		t.Errorf("快照污染了活数据：Quiz[q1].Answer = %q", fresh.Quiz["q1"].Answer)
	}
}

// TestSnapshotCorrectPointer 验证 *bool 也被复制了（不然改指针指向的值会串）。
func TestSnapshotCorrectPointer(t *testing.T) {
	dir := t.TempDir()
	ps, _ := NewProgressStore(filepath.Join(dir, "progress.json"))
	_ = ps.Update("x", func(p *LessonProgress) {
		p.Quiz["q1"] = QuizAnswer{Answer: "A", Correct: boolPtr(true)}
	})

	snap := ps.Snapshot()
	// 直接改指针指向的 bool（不改指针本身）
	*snap["x"].Quiz["q1"].Correct = false

	fresh := ps.Snapshot()
	if !*fresh["x"].Quiz["q1"].Correct {
		t.Error("*bool 没有被深拷贝：改了快照里的值，底层也跟着变了")
	}
}

// TestSnapshotConcurrentMarshal 复现原来的崩溃。
//
// 一个 goroutine 反复序列化快照（模拟 handleLessons 在锁外做 JSON 编码），
// 另一个 goroutine 反复写进度（模拟学生一边写代码一边自动保存）。
// 修复前这里会 fatal error: concurrent map iteration and map write。
func TestSnapshotConcurrentMarshal(t *testing.T) {
	dir := t.TempDir()
	ps, _ := NewProgressStore(filepath.Join(dir, "progress.json"))
	_ = ps.Update("01-attention", func(p *LessonProgress) {
		p.Code["solution.py"] = "x"
	})

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 500; i++ {
			b, err := json.Marshal(ps.Snapshot())
			if err != nil {
				t.Error(err)
				return
			}
			_ = b
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 500; i++ {
			_ = ps.Update("01-attention", func(p *LessonProgress) {
				p.Code["solution.py"] = "y"
			})
		}
	}()
	wg.Wait()
}

func boolPtr(b bool) *bool { return &b }

// TestValidateFilesNoExercise 回归测试：给没有练习的课提交文件会 panic。
//
// 修复前 l.Exercise 是 nil，validateFiles 里读 l.Exercise.Editable 直接空指针。
func TestValidateFilesNoExercise(t *testing.T) {
	l := &Lesson{ID: "90-capstone"} // 没有 exercise

	// 有文件 → 应该返回错误信息，而不是 panic
	bad := validateFiles(map[string]string{"a.py": "x"}, l)
	if bad == "" {
		t.Error("没有练习的课提交文件应该被拒绝，却返回了空错误")
	}

	// 空文件列表 → 放行（前端保存进度时会带空 map）
	if bad := validateFiles(map[string]string{}, l); bad != "" {
		t.Errorf("空文件列表应该放行，却返回了 %q", bad)
	}
}

// TestValidateFilesAllowed 正常路径不能被改坏。
func TestValidateFilesAllowed(t *testing.T) {
	l := &Lesson{ID: "01-attention", Exercise: &Exercise{Editable: []string{"solution.py"}}}

	if bad := validateFiles(map[string]string{"solution.py": "x"}, l); bad != "" {
		t.Errorf("合法文件被拒了：%q", bad)
	}
	if bad := validateFiles(map[string]string{"other.py": "x"}, l); bad == "" {
		t.Error("白名单外的文件应该被拒绝")
	}
	if bad := validateFiles(map[string]string{"../etc/passwd": "x"}, l); bad == "" {
		t.Error("路径穿越应该被拒绝")
	}
}

// TestAtomicWrite 检查进度文件是完整写出来的（先写 .tmp 再 rename）。
func TestAtomicWrite(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "progress.json")
	ps, _ := NewProgressStore(path)
	_ = ps.Update("01-attention", func(p *LessonProgress) { p.Status = "done" })

	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var pf progressFile
	if err := json.Unmarshal(b, &pf); err != nil {
		t.Fatalf("进度文件不是合法 JSON：%v", err)
	}
	if pf.Lessons["01-attention"].Status != "done" {
		t.Error("进度没写对")
	}
	// 不该留下 .tmp
	if _, err := os.Stat(path + ".tmp"); !os.IsNotExist(err) {
		t.Error("留下了 .tmp 临时文件")
	}
}
