"""Ask the running server a question and print the answer as it arrives (Python's standard library only):
    python scripts/ask_server.py "What is a GPU?"
    python scripts/ask_server.py "What is a GPU?" --api-key my-secret-key
Ctrl+C stops the answer; the server then aborts the request."""
import argparse
import json
import sys
import urllib.error
import urllib.request
from engine.config import load_settings

DEFAULT_QUESTION = "What is the capital of France?"


def main():
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Ask the mini-engine server a question.")
    parser.add_argument("question", nargs="*")
    parser.add_argument("--url", default=f"http://{settings.host}:{settings.port}", help="the server's address")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None, help="default: the model's recommended value")
    args = parser.parse_args()
    body = {"model": settings.model_dir.name, "stream": True, "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "messages": [{"role": "user", "content": " ".join(args.question) or DEFAULT_QUESTION}]}
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"
    http_request = urllib.request.Request(f"{args.url}/v1/chat/completions", json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(http_request) as response:
            is_complete = False
            for line in response:                                  # one "data: ..." line per piece of text
                message = line.decode("utf-8").removeprefix("data: ").strip()
                is_complete = is_complete or message == "[DONE]"
                if not message or is_complete:
                    continue
                message = json.loads(message)
                if "error" in message:
                    sys.exit(f"\nerror: {message['error']['message']}")
                print(message["choices"][0]["delta"].get("content", ""), end="", flush=True)
        print()
        if not is_complete:
            sys.exit("error: the answer was cut off (see the server's terminal)")
    except urllib.error.HTTPError as error:
        sys.exit(f"error {error.code}: {json.loads(error.read())['error']['message']}")
    except urllib.error.URLError as error:
        sys.exit(f"cannot reach {args.url} ({error.reason}): is scripts/serve.py running?")
    except KeyboardInterrupt:
        print("\n(stopped)")


if __name__ == "__main__":
    main()
