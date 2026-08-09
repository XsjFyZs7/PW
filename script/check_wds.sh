cd /home/datasets/FrankaNav/Tests/droid/wds_frankanav_allparts

python3 << 'PYEOF'
import io
import pickle
import tarfile
import numpy as np
import os
import re

TAR_FILE = os.popen("ls train/train-rank00-*.tar | head -1").read().strip()
print(f"Reading: {TAR_FILE}")

with tarfile.open(TAR_FILE, "r") as tar:
    members = tar.getmembers()
    names = [m.name for m in members]
    
    # WDS 命名约定：__key__ = <uuid>-<clip_key>
    # 每个字段是：<uuid>-<clip_key>.<field_name>.npy/.pyd/.jpg
    # 正确分组：按 "." 切分，第一段是 uuid-clip_key（可能内含 "-" 和 ":"）
    samples = {}  # sample_key -> { suffix: member }
    for m in members:
        name = m.name
        # 找第一个 "." 的位置
        dot_idx = name.find('.')
        if dot_idx <= 0:
            continue
        sample_key = name[:dot_idx]
        suffix = name[dot_idx+1:]  # 如 "joint_positions.npy"
        samples.setdefault(sample_key, {})[suffix] = m
    
    print(f"\nTotal members: {len(names)}")
    print(f"Distinct samples: {len(samples)}")
    
    first_key = sorted(samples.keys())[0]
    print(f"\n=== First sample key: {first_key} ===")
    for suffix in sorted(samples[first_key].keys()):
        m = samples[first_key][suffix]
        print(f"  .{suffix} (size={m.size})")
    
    def _load_npy(tar, member):
        data = tar.extractfile(member).read()
        return np.load(io.BytesIO(data))
    
    def _load_pyd(tar, member):
        data = tar.extractfile(member).read()
        return pickle.loads(data)
    
    # ============== 查 joint_positions ==============
    jp_suffix = None
    for s in ("joint_positions.npy", "joint_positions.pyd"):
        if s in samples[first_key]:
            jp_suffix = s
    
    if jp_suffix:
        jp = _load_npy(tar, samples[first_key][jp_suffix]) if jp_suffix.endswith('.npy') \
             else _load_pyd(tar, samples[first_key][jp_suffix])
        jp = np.asarray(jp)
        print(f"\n=== WDS joint_positions ===")
        print(f"  shape: {jp.shape}")
        print(f"  dtype: {jp.dtype}")
        print(f"  T (frames): {jp.shape[0]}, J (joints per frame): {jp.shape[1]}")
        for i in range(min(3, jp.shape[0])):
            print(f"  step {i}: {np.round(jp[i], 4)}  range=[{jp[i].min():.4f}, {jp[i].max():.4f}]")
        if jp.shape[0] >= 2:
            dq = jp[1] - jp[0]
            print(f"\n  dq (step1 - step0) per-slot magnitudes:")
            for j in range(jp.shape[1]):
                print(f"    slot[{j}]: {dq[j]:.7f} rad  (abs={abs(dq[j]):.2e})")
            # 诊断：每个 slot 的全量标准差
            std_per_slot = np.std(jp, axis=0)
            print(f"\n  std per slot (across {jp.shape[0]} steps):")
            for j in range(jp.shape[1]):
                print(f"    slot[{j}]: std={std_per_slot[j]:.6f}")
    
    # ============== 查 gripper_positions ==============
    gp_suffix = None
    for s in ("gripper_positions.npy", "gripper_positions.pyd",
              "gripper_open.npy", "gripper_open.pyd"):
        if s in samples[first_key]:
            gp_suffix = s
            break
    
    if gp_suffix:
        gp = _load_npy(tar, samples[first_key][gp_suffix]) if gp_suffix.endswith('.npy') \
             else _load_pyd(tar, samples[first_key][gp_suffix])
        gp = np.asarray(gp)
        print(f"\n=== WDS {gp_suffix.rstrip('.npy').rstrip('.pyd')} ===")
        print(f"  shape: {gp.shape}, dtype: {gp.dtype}")
        gp_flat = gp.reshape(-1)
        print(f"  first 10 values: {np.round(gp_flat[:10], 4)}")
        print(f"  min={gp_flat.min():.4f}, max={gp_flat.max():.4f}")
        print(f"  unique count: {len(np.unique(gp_flat))}")
        if len(np.unique(gp_flat)) < 5:
            print(f"  ⚠️  所有值几乎相同 → 大概率是 PWM_Data 硬编码的 0.725 默认值")
    else:
        print(f"\n⚠️  WDS 中不存在独立的 gripper_* 字段")
    
    # ============== 对比 joint_names (behavior 域才有) ==============
    jn_suffix = "joint_names.pyd"
    if jn_suffix in samples[first_key]:
        jn = _load_pyd(tar, samples[first_key][jn_suffix])
        print(f"\n=== WDS joint_names ===")
        for i, n in enumerate(np.asarray(jn).reshape(-1)):
            if isinstance(n, (bytes, bytearray, np.bytes_)):
                n = n.decode('utf-8')
            print(f"  [{i}] {n}")
PYEOF