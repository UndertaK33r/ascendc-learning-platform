package server

import (
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

func TestExtractExerciseCasesAllLessons(t *testing.T) {
	store := NewLessonStore(filepath.Join("..", "..", "content"))
	if err := store.Reload(); err != nil {
		t.Fatalf("Reload failed: %v", err)
	}
	unsafeWord := regexp.MustCompile(`(?i)\b(assert|assert_array_equal|assert_allclose|assert_raises|expect|expected|want|equal)\b`)
	list := store.List()
	exCount := 0
	for _, stub := range list {
		if stub.Exercise == nil {
			continue
		}
		exCount++
		if stub.Exercise.Tests != "" {
			t.Fatalf("%s stub leaked Tests", stub.ID)
		}
		if len(stub.Exercise.Cases) == 0 {
			t.Fatalf("%s extracted 0 cases from tests.py", stub.ID)
		}
		full, ok := store.Get(stub.ID)
		if !ok {
			t.Fatalf("%s missing in Get()", stub.ID)
		}
		if full.Exercise == nil || full.Exercise.Tests != "" {
			t.Fatalf("%s Get() leaked Tests", stub.ID)
		}
		if len(full.Exercise.Cases) != len(stub.Exercise.Cases) {
			t.Fatalf("%s case count mismatch stub=%d get=%d", stub.ID, len(stub.Exercise.Cases), len(full.Exercise.Cases))
		}
		for _, c := range full.Exercise.Cases {
			if strings.TrimSpace(c.Name) == "" {
				t.Fatalf("%s has empty case name", stub.ID)
			}
			if unsafeWord.MatchString(c.Input) || strings.Contains(c.Input, "==") {
				t.Fatalf("%s case %q leaked unsafe input: %q", stub.ID, c.Name, c.Input)
			}
			if strings.Contains(c.Input, "HARNESS_CPP") || strings.Contains(c.Input, "def ") {
				t.Fatalf("%s case %q leaked raw script: %q", stub.ID, c.Name, c.Input)
			}
		}
	}
	if exCount != 12 {
		t.Fatalf("expected 12 exercises, got %d", exCount)
	}
}
