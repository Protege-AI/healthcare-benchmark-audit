"""E9. Grade all released reference answers with the official evaluator."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _runner import KEYED, Plan


def build(plan, args):
    plan.keyed("groundtruth_full_point")


if __name__ == "__main__":
    plan = Plan(__file__, __doc__, {"e9": KEYED})
    plan.keyed_options()
    plan.run(build)
