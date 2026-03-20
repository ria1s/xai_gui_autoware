#!/usr/bin/env python3
import argparse
import sys
import os

from ollama import chat, ChatResponse

PROMPT_TXT = "lidar_attack_rca_prompt.txt"
MODEL = "llama3.1:8b"
PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt")


def load_prompt(prompt_name):
    # load prompt
    prompt_path = os.path.join(PROMPT_DIR, prompt_name)
    if not os.path.exists(prompt_path):
        print(f"Error: Prompt file not found at {prompt_path}")
        sys.exit(1)
    with open(prompt_path, "r") as f:
        return f.read()


def read_rca_log(log_path):
    # read rca.log
    if not os.path.exists(log_path):
        print(f"Error: RCA log not found at {log_path}")
        sys.exit(1)
    with open(log_path, "r") as f:
        return f.read()


def query_ollama(rca_log, model=MODEL, system_prompt=None):
    # send prompt to ollama
    if system_prompt is None:
        system_prompt = load_prompt(PROMPT_TXT)
    try:
        response: ChatResponse = chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"RCA log:\n{rca_log}"}
            ]
        )
        return response.message.content
    except Exception as e:
        print(f"Error querying Ollama: {e}")
        print("Make sure Ollama is running: ollama serve")
        print("And the model is pulled: ollama pull llama3.1:8b")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="LLM-based RCA analysis using Ollama")
    parser.add_argument("--log", type=str, default=os.path.expanduser("~/logs/rca.log"),
                        help="Path to RCA log file (default: ~/logs/rca.log)")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save LLM analysis output")
    parser.add_argument("--model", type=str, default=MODEL,
                        help=f"Ollama model to use (default: {MODEL})")
    args = parser.parse_args()

    # auto-derive output path from input log if not specified
    # e.g., rosbag_rca.log -> rosbag_rca_llm.log
    if args.output is None:
        log_basename = os.path.basename(args.log)
        if log_basename.endswith(".log"):
            output_basename = log_basename[:-4] + "_llm.log"
        else:
            output_basename = log_basename + "_llm.log"
        args.output = os.path.join(os.path.dirname(args.log), output_basename)

    # Read RCA log
    print(f"Reading RCA log from: {args.log}")
    rca_log = read_rca_log(args.log)

    # Generate response
    print(f"\nQuerying Ollama ({args.model})...\n")
    print("=" * 50)
    response = query_ollama(rca_log, model=args.model)
    print(response)
    print("=" * 50)

    # Save output
    if args.output:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "w") as f:
            f.write(response)
        print(f"\nAnalysis saved to: {args.output}")


if __name__ == "__main__":
    main()
