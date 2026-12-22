import argparse
import json
from pore_system.workflow import grouped_demo

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=90)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    print(json.dumps(grouped_demo(args.epochs), indent=2))
