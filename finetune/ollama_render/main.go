// Renders a chat request with Ollama's own template code, as the server does for
// template-based models (no renderer).
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/template"
)

type request struct {
	Messages []api.Message `json:"messages"`
	Tools    []api.Tool    `json:"tools"`
}

func main() {
	tmplText, err := os.ReadFile(os.Args[1])
	if err != nil {
		panic(err)
	}
	t, err := template.Parse(string(tmplText))
	if err != nil {
		panic(err)
	}
	data, err := os.ReadFile(os.Args[2])
	if err != nil {
		panic(err)
	}
	var req request
	if err := json.Unmarshal(data, &req); err != nil {
		panic(err)
	}
	var b bytes.Buffer
	if err := t.Execute(&b, template.Values{Messages: req.Messages, Tools: req.Tools}); err != nil {
		panic(err)
	}
	fmt.Print(b.String())
}
