"""Convert LLaVA-style JSON blobs to the JSONL format picovlm expects.

The official LLaVA instruction-tuning JSON is a single huge array of
{"id", "image", "conversations"}. We want one sample per line and we drop
any sample without an image (we are a VLM, not an LM).
"""
import argparse
import json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="llava-style .json file")
    p.add_argument("--output", required=True, help="destination .jsonl")
    p.add_argument("--require-image", action="store_true", default=True)
    args = p.parse_args()

    with open(args.input) as f:
        data = json.load(f)

    n_in, n_out = len(data), 0
    with open(args.output, "w") as out:
        for row in data:
            if args.require_image and "image" not in row:
                continue
            out.write(json.dumps({"image": row["image"], "conversations": row["conversations"]}) + "\n")
            n_out += 1
    print(f"{n_in} -> {n_out} samples written to {args.output}")


if __name__ == "__main__":
    main()
