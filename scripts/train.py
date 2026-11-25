"""Train a SEALOC encoder with a method config and optional key=value overrides."""

import argparse

from murkjepa.train.train import load_config, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    print(train(load_config(args.config, args.overrides)))


if __name__ == "__main__":
    main()
