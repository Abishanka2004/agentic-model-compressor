import argparse
from main import run

def main():
    parser = argparse.ArgumentParser(
        description="Agentic MLOps Model Compressor",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--model",
        type=str,
        default="distilbert-base-uncased-finetuned-sst-2-english",
        help="HuggingFace model name or local path"
    )
    parser.add_argument(
        "--constraint",
        type=str,
        default="Must run on under 4GB RAM with less than 2% accuracy drop",
        help="""Natural language hardware constraint. Examples:
  \"Must run on Raspberry Pi with less than 1%% accuracy drop\"
  \"Must run under 2GB RAM and under 300ms latency\"
  \"Compress for Jetson Nano with minimal accuracy loss\"
        """
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=100,
        help="Number of samples for accuracy evaluation (default: 100)"
    )

    args = parser.parse_args()
    run(model_path=args.model, user_constraint=args.constraint)

if __name__ == "__main__":
    main()
