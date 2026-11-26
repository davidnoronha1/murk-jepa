"""Train a metric depth student from cached underwater visits."""

import argparse

from murkjepa.train.depth_train import load_depth_config, train_depth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    print(train_depth(load_depth_config(args.config, args.overrides)))


if __name__ == "__main__":
    main()
