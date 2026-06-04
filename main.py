import os
import sys
from dotenv import load_dotenv
import argparse

# Ensure 'src' is in the python path so internal imports like `from config import Settings` resolve correctly
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from config import Settings
from runner import run_digest

def main():
    # Load .env via dotenv
    load_dotenv()
    
    # Instantiate Settings
    try:
        settings = Settings()
    except Exception as e:
        print("[Error] Could not load configuration. Ensure .env is set up correctly.")
        print(f"Details: {e}")
        sys.exit(1)

    parser = argparse.ArgumentParser(description="Smart Tech Digest Generator")
    parser.add_argument("topic", nargs="?", help="Research topic")
    parser.add_argument("--content", type=str, help="Path to a .txt file with user-provided content")
    parser.add_argument("--eval", action="store_true", help="Enable LLM-as-a-Judge evaluation of the digest")
    parser.add_argument("--judge-model", type=str, default=None,
                        help="Model to use as the judge (default: same as pipeline model)")
    args = parser.parse_args()

    topic = args.topic
    if not topic:
        print("Please enter the research topic for your Smart Tech Digest:")
        try:
            topic = input("Topic > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            sys.exit(0)

    if not topic:
        print("[Error] Topic cannot be empty.")
        sys.exit(1)

    user_content = None
    if args.content:
        if not os.path.exists(args.content):
            print(f"[Error] Content file not found: {args.content}")
            sys.exit(1)
        with open(args.content, "r", encoding="utf-8") as f:
            text = f.read().strip()
        if text:
            user_content = [{
                "title": f"User Notes: {topic}",
                "url": "user-provided",
                "snippet": text,
                "source": os.path.basename(args.content),
            }]

    print(f"\nStarting generator for topic: '{topic}'...")
    try:
        run_digest(
            topic,
            settings,
            user_content=user_content,
            eval_enabled=args.eval,
            judge_model=args.judge_model,
        )
    except Exception as e:
        print(f"\n[Error] Run failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
