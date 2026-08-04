import argparse
import json
import os
import tarfile
from collections import defaultdict

import numpy as np

try:
    import webdataset as wds
except Exception as exc:
    raise RuntimeError("webdataset is required to run this script") from exc

from dataset_components.decoders import decode_data


EXPLICIT_GOAL_KEYS = (
    "episode_terminal_right_gripper_pose",
    "terminal_right_gripper_pose",
    "goal_gripper_pose",
    "__episode_terminal_right_gripper_pose__",
    "__goal_gripper_pose__",
)


def _group_tar_members(tar_path: str):
    groups = defaultdict(list)
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            name = m.name
            base = os.path.basename(name)
            if "." not in base:
                continue
            sample_key = base.split(".", 1)[0]
            groups[sample_key].append(base)
    return groups


def _print_group_summary(groups, limit: int):
    keys = sorted(groups.keys())
    print(f"[raw tar] num_samples={len(keys)}")
    for k in keys[:limit]:
        files = sorted(groups[k])
        suffixes = [f.split(".", 1)[1] for f in files if "." in f]
        print(f"  sample_key={k}")
        print(f"    num_files={len(files)}")
        print(f"    suffixes={suffixes}")


def _iter_wds_samples(tar_path: str):
    ds = wds.WebDataset([tar_path], handler=wds.reraise_exception)
    for sample in ds:
        yield sample


def _summarize_value(v):
    if isinstance(v, np.ndarray):
        return {"type": "ndarray", "shape": list(v.shape), "dtype": str(v.dtype)}
    if isinstance(v, (bytes, bytearray)):
        return {"type": "bytes", "len": len(v)}
    if isinstance(v, (int, float, str, bool)) or v is None:
        return {"type": type(v).__name__, "value": v}
    if isinstance(v, dict):
        return {"type": "dict", "keys": list(v.keys())[:30], "num_keys": len(v.keys())}
    if isinstance(v, list):
        return {"type": "list", "len": len(v)}
    return {"type": type(v).__name__}


def _print_sample_keys(sample: dict, title: str, limit_keys: int = 200):
    keys = sorted(sample.keys())
    print(f"[{title}] num_keys={len(keys)}")
    for k in keys[:limit_keys]:
        print(f"  {k}")
    if len(keys) > limit_keys:
        print(f"  ... ({len(keys) - limit_keys} more)")


def _check_goal_keys(decoded: dict):
    present = [k for k in EXPLICIT_GOAL_KEYS if k in decoded]
    return present


def _print_decoded_summary(decoded: dict):
    keys = sorted(decoded.keys())
    print(f"[decoded] num_keys={len(keys)}")
    for k in keys:
        info = _summarize_value(decoded[k])
        if info.get("type") == "ndarray":
            print(f"  {k:40s} shape={tuple(info['shape'])} dtype={info['dtype']}")
        else:
            print(f"  {k:40s} {info}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True, help="Path to a single .tar shard")
    ap.add_argument("--domain", default="droid", help="droid | behavior")
    ap.add_argument("--num", type=int, default=2, help="How many samples to inspect")
    ap.add_argument("--raw-only", action="store_true", help="Only inspect tar members (no webdataset decode)")
    ap.add_argument("--dump-json", default=None, help="Optional output json path for decoded key summaries")
    args = ap.parse_args()

    tar_path = args.tar
    assert os.path.exists(tar_path), f"tar not found: {tar_path}"

    groups = _group_tar_members(tar_path)
    _print_group_summary(groups, limit=args.num)

    if args.raw_only:
        return

    decoded_summaries = []
    for i, raw_sample in enumerate(_iter_wds_samples(tar_path)):
        if i >= args.num:
            break
        print("")
        print("=" * 80)
        print(f"[wds raw sample #{i}] __key__={raw_sample.get('__key__')}")
        _print_sample_keys(raw_sample, "wds raw")

        decoded = decode_data(raw_sample, domain=args.domain)
        print("")
        _print_decoded_summary(decoded)

        present_goal_keys = _check_goal_keys(decoded)
        print("")
        print(f"[goal keys] expected one of {EXPLICIT_GOAL_KEYS}")
        print(f"[goal keys] present={present_goal_keys}")
        if args.domain == "droid" and "gripper_pose" in decoded and "episode_terminal_right_gripper_pose" in decoded:
            gp_last = np.asarray(decoded["gripper_pose"])[-1]
            ep_goal = np.asarray(decoded["episode_terminal_right_gripper_pose"])
            diff_norm = float(np.linalg.norm(gp_last - ep_goal))
            print(f"[goal check] ||gripper_pose[-1] - episode_terminal_right_gripper_pose|| = {diff_norm:.6e}")

        decoded_summaries.append(
            {
                "index": i,
                "__key__": raw_sample.get("__key__"),
                "present_goal_keys": present_goal_keys,
                "keys": {k: _summarize_value(v) for k, v in decoded.items()},
            }
        )

    if args.dump_json:
        with open(args.dump_json, "w") as f:
            json.dump(decoded_summaries, f, indent=2)
        print(f"\nWrote {args.dump_json}")


if __name__ == "__main__":
    main()