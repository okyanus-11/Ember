#!/usr/bin/env python3
"""Compare Ember's logits/hidden states against the NumPy reference.

Runs the ember_logit_dump tool and qwen2_numpy_reference.py on the same
checkpoint and token ids, then checks every dumped tensor elementwise:
|ember - reference| <= atol + rtol * |reference|, plus exact argmax
agreement on the logits. Prints a per-tensor table; exits nonzero when
any tolerance is exceeded.

The model path comes from --model or $EMBER_REFERENCE_MODEL. With no
model available the script exits 77 so CTest reports a skip (the real
checkpoint is never stored in this repository). Token ids default to a
fixed 8-token sequence and can be overridden with --ids or
$EMBER_REFERENCE_IDS. NumPy is a development-only oracle dependency.
"""

import argparse
import os
import subprocess
import sys
import tempfile

SKIP = 77


def load_binary(path, rows, columns):
    import numpy as np
    values = np.fromfile(path, dtype=np.float32)
    if values.size != rows * columns:
        raise ValueError(f"{path}: expected {rows * columns} values, "
                         f"found {values.size}")
    return values.reshape(rows, columns).astype(np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get(
        "EMBER_REFERENCE_MODEL", ""))
    parser.add_argument("--dump-bin", required=True)
    parser.add_argument("--ids", default=os.environ.get(
        "EMBER_REFERENCE_IDS", "9707,1879,151643,31015,3444,9707,100,200"))
    parser.add_argument("--workdir", default="")
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-5)
    args = parser.parse_args()

    if not args.model:
        print("SKIP: no model (set EMBER_REFERENCE_MODEL or --model)")
        return SKIP
    if not os.path.isfile(args.model):
        print(f"FAIL: model not found: {args.model}", file=sys.stderr)
        return 1

    try:
        import numpy as np
    except ImportError:
        print("FAIL: NumPy is required for reference validation. "
              "Install it with 'python -m pip install numpy'.",
              file=sys.stderr)
        return 1

    token_ids = [int(value) for value in args.ids.split(",") if value]
    sequence = len(token_ids)
    with tempfile.TemporaryDirectory(prefix="ember-refval-",
                                     dir=args.workdir or None) as folder:
        ember_dir = os.path.join(folder, "ember")
        os.mkdir(ember_dir)
        dump = subprocess.run(
            [args.dump_bin, args.model, ember_dir, args.ids],
            capture_output=True, text=True, timeout=1800)
        if dump.returncode != 0:
            print(f"FAIL: ember_logit_dump exited {dump.returncode}\n"
                  f"{dump.stderr}", file=sys.stderr)
            return 1
        reference_path = os.path.join(folder, "reference.npz")
        here = os.path.dirname(os.path.abspath(__file__))
        reference = subprocess.run(
            [sys.executable, os.path.join(here, "qwen2_numpy_reference.py"),
             args.model, args.ids, reference_path],
            capture_output=True, text=True, timeout=1800)
        if reference.returncode != 0:
            print(f"FAIL: numpy reference exited {reference.returncode}\n"
                  f"{reference.stderr}", file=sys.stderr)
            return 1
        print(reference.stdout.strip())
        ref = np.load(reference_path)

        layers = sorted(int(key[len("hidden_layer"):]) for key in ref.files
                        if key.startswith("hidden_layer"))
        hidden_size = ref["hidden_layer00"].shape[1]
        vocab_size = ref["logits"].shape[1]
        tensors = [("hidden_embed", "hidden_embed.bin",
                    ref["hidden_embed"].shape)]
        tensors += [(f"hidden_layer{layer:02d}",
                     f"hidden_layer{layer:02d}.bin",
                     ref[f"hidden_layer{layer:02d}"].shape)
                    for layer in layers]
        tensors += [("logits_prefill", "logits_prefill.bin",
                     ref["logits"].shape),
                    ("logits_incremental", "logits_incremental.bin",
                     ref["logits"].shape)]

        failures = 0
        worst_ratio = 0.0
        ember_logits = None
        for name, filename, shape in tensors:
            expected = ref["logits"] if name.startswith("logits") \
                else ref[name]
            actual = load_binary(os.path.join(ember_dir, filename),
                                 shape[0], shape[1])
            difference = np.abs(actual - expected)
            allowed = args.atol + args.rtol * np.abs(expected)
            ratio = float(np.max(difference / allowed))
            worst_ratio = max(worst_ratio, ratio)
            status = "ok" if ratio <= 1.0 else "FAIL"
            if ratio > 1.0:
                failures += 1
            print(f"{name:20s} maxabs={difference.max():.6g} "
                  f"tol-ratio={ratio:.4f} {status}")
            if name == "logits_prefill":
                ember_logits = actual
        agree = int(np.sum(np.argmax(ember_logits, axis=1)
                           == np.argmax(ref["logits"], axis=1)))
        if agree != sequence:
            failures += 1
            print(f"argmax agreement: {agree}/{sequence} FAIL")
        else:
            print(f"argmax agreement: {agree}/{sequence} ok")
        print(f"hidden_size={hidden_size} vocab={vocab_size} "
              f"worst tol-ratio={worst_ratio:.4f} "
              f"(atol={args.atol:g} rtol={args.rtol:g})")
        if failures:
            print(f"FAIL: {failures} tensor(s) exceed tolerance")
            return 1
        print("PASS")
        return 0


if __name__ == "__main__":
    sys.exit(main())
