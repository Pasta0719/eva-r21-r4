"""Offline comparison on identical 16 kHz recognizer WAV files."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import unicodedata

import numpy as np
from scipy.io import wavfile

from eva.perception import Perception


def terms(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text)
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def distance(a, b):
    prev = list(range(len(b)+1))
    for i, c in enumerate(a, 1):
        now = [i]
        for j, d in enumerate(b, 1):
            now.append(min(prev[j]+1, now[-1]+1, prev[j-1]+(c!=d)))
        prev = now
    return prev[-1]


def input_set(manifest):
    inputs = []
    for row in json.loads(manifest.read_text(encoding="utf-8-sig")):
        path = manifest.parent / row["wav"]
        rate,samples = wavfile.read(path)
        if rate != 16000 or samples.ndim != 1 or not 0 < samples.size <= rate*30:
            raise ValueError(f"16 kHz mono WAV required: {path.name}")
        if samples.dtype != np.float32 or not np.isfinite(samples).all():
            raise ValueError(f"Recognizer float32 WAV required: {path.name}")
        meta_path = path.with_name("capture.json")
        bounds = None
        if meta_path.exists():
            bounds = tuple(n/rate for n in json.loads(meta_path.read_text(encoding="utf-8"))["voice_bounds_samples"])
        inputs.append((row["id"],row["expected"],hashlib.sha256(path.read_bytes()).hexdigest(),samples,bounds))
    if not inputs:
        raise ValueError("No comparison inputs")
    return inputs


def measure(model, inputs, repeats):
    worker = Perception(None,None,None,None)
    results = []
    for repetition in range(repeats+1):
        for key, expected, sha, audio, bounds in inputs:
            began = perf_counter()
            transcript = worker._transcribe(str(model),audio,"ja",conversation=True,
                                           segmented=True,speech_bounds=bounds)
            milliseconds = round((perf_counter()-began)*1000,1)
            text = " ".join(line.partition("] ")[-1].strip() for line in transcript.splitlines())
            results.append({"id":key,"wav_sha256":sha,"expected":expected,"observed":text,
                            "edits":distance(terms(expected),terms(text)),"reference_chars":len(terms(expected)),
                            "ms":milliseconds,"repetition":repetition})
    cold = results[0]["ms"]
    warm = [r for r in results if r["repetition"]>0]
    edits = sum(r["edits"] for r in warm)
    chars = sum(r["reference_chars"] for r in warm)
    with (model/"model.bin").open("rb") as handle:
        model_hash = hashlib.file_digest(handle,"sha256").hexdigest()
    return {"label":model.name,"model_sha256":model_hash,
            "first_call_ms":cold,"median_warm_ms":median(r["ms"] for r in warm),
            "cer":edits/chars if chars else None,"warm_exact":sum(r["edits"]==0 for r in warm),
            "warm_trials":len(warm),"runs":results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--current",type=Path,required=True)
    parser.add_argument("--candidate",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--repeat",type=int,choices=range(1,6),default=3)
    args = parser.parse_args()
    inputs = input_set(args.manifest)
    report = {"decode":{"device":"cpu","compute_type":"int8","language":"ja","threads":3},
              "current":measure(args.current.resolve(),inputs,args.repeat),
              "candidate":measure(args.candidate.resolve(),inputs,args.repeat)}
    with args.out.open("x",encoding="utf-8") as handle:
        json.dump(report,handle,ensure_ascii=False,indent=2)


if __name__ == "__main__":
    main()
