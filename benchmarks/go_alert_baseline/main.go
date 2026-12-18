// Runs the rule-based detector from github.com/therealPaulPlay/go-alert-detector
// as a baseline. Reads clips from stdin and prints 1 (alert) or 0 per clip.
//
// Input, repeated: uint32 little-endian sample count, then that many int16
// little-endian mono samples at 48 kHz.
package main

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"os"

	alertdetector "github.com/therealPaulPlay/go-alert-detector"
)

func main() {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	out := bufio.NewWriter(os.Stdout)
	defer out.Flush()
	d := alertdetector.New(48000)
	for {
		var n uint32
		if err := binary.Read(in, binary.LittleEndian, &n); err != nil {
			if err == io.EOF {
				return
			}
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		buf := make([]int16, n)
		if err := binary.Read(in, binary.LittleEndian, buf); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		if d.Analyze(buf) != nil {
			fmt.Fprintln(out, 1)
		} else {
			fmt.Fprintln(out, 0)
		}
		out.Flush()
	}
}
