"""Reproducible synthetic corpus for the new native learner comparison."""
import argparse
import asyncio
import json
from pathlib import Path

from eva.learning import Task, synthesize
from eva.learning.meta_source import acceptable
from eva.learning.meta_trial import compare
from eva.research.public_lane import publish


def fixture():
    first = lambda n: 2*n*n + 7
    examples = [[n, first(n)] for n in (-8, -4, 0, 2, 5, 7)]
    inherited = synthesize(Task("first", "Synthetic quadratic sensor", "num", "num", examples, []), {}, "compose")
    a = inherited[0][0]["program"]

    def trial(name, training, held, rule):
        return {"native":"compose", "task":{"key":name, "description":name, "input_type":"num", "output_type":"num",
            "training":[[n,rule(n)] for n in training], "holdout":[[n,rule(n)] for n in held]}}

    return {"format":"eva-daily-meta-corpus/1", "inherited":{"a":a},
        "preservation":{"a":[[41,first(41)],[46,first(46)]]},
        "evaluation":[trial("new-calibration",[-18,-14,-3,12,15,17],[-21,14,20,36],lambda n:5*n*n-11)],
        "next_method":[trial("further-method",[-51,-37,-31,52,56,64],[-53,54,58,61],lambda n:6*n*n+2)]}


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--out", type=Path, required=True)
    args = command.parse_args()
    args.out.mkdir()
    data = fixture()
    report = asyncio.run(compare({"without_inherited":"native","with_inherited":"reuse_first"},data,args.out))
    publish(args.out/"synthetic-review.json", report)
    print(json.dumps({"boundary":"synthetic corpus","adoption_eligible":acceptable(report),"comparison":report},
                     ensure_ascii=False,indent=2),flush=True)
