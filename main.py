import argparse
from agent.graph import run_agent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, help="ask the agent one question")
    parser.add_argument("--eval", action="store_true", help="run the full eval suite")
    parser.add_argument("--calibrate", action="store_true", help="compute judge/human agreement")
    args = parser.parse_args()

    if args.eval:
        from eval.runner import run_eval
        run_eval()
    elif args.calibrate:
        from eval.calibration import compute_agreement
        print(compute_agreement())
    elif args.query:
        result = run_agent(args.query)
        print("\n".join(result["trace"]))
        print("\nANSWER:", result["answer"])
    else:
        parser.print_help()

if __name__ == "__main__":
    main()