# 进入容器中对应目录
cd /home/datasets/FrankaNav/frankanav_part1/ep_00000

# 用 python 打印 data.pkl 的结构
python3 << 'EOF'
import pickle
import numpy as np

with open("data.pkl", "rb") as f:
    data = pickle.load(f)

print(f"data.pkl type: {type(data)}")
print(f"len(data) (num steps): {len(data)}")

s0 = data[0]
print(f"\n=== Step 0 keys (first 30) ===")
if isinstance(s0, dict):
    for k in sorted(s0.keys())[:30]:
        print(f"  {k}")
else:
    print(f"  step type = {type(s0)}, attrs = {[a for a in dir(s0) if not a.startswith('_')][:30]}")

# 检查 Franka 关节状态
if isinstance(s0, dict) and "/franka/joint_states" in s0:
    js = s0["/franka/joint_states"]
    print(f"\n=== /franka/joint_states in step 0 ===")
    for k in js.keys() if isinstance(js, dict) else dir(js):
        if not k.startswith('_'):
            v = js[k] if isinstance(js, dict) else getattr(js, k)
            if hasattr(v, 'shape'):
                print(f"  {k}: shape={v.shape}, dtype={v.dtype}, values[:3]={np.asarray(v)[:3]}")
            elif hasattr(v, '__len__') and not isinstance(v, str):
                print(f"  {k}: len={len(v)}, type={type(v)}")
            else:
                print(f"  {k}: {v}")
    
    # 连续几步的 position 对比
    print(f"\n=== Joint positions across first 3 steps ===")
    for i in range(min(3, len(data))):
        pos = np.asarray(data[i]["/franka/joint_states"]["position"])
        print(f"  step {i}: shape={pos.shape}, values={np.round(pos, 4)}")
        print(f"         range=[{pos.min():.4f}, {pos.max():.4f}] rad")
    
    # 检查是否有 gripper 在 joint_states 里
    if "name" in js:
        names = np.asarray(js["name"]) if hasattr(js['name'], '__len__') else js['name']
        print(f"\n=== Joint names in /franka/joint_states ===")
        for i, n in enumerate(names):
            print(f"  [{i}] {n}")

# 检查是否有独立的 gripper_position 字段
print(f"\n=== Gripper-related keys in step 0 ===")
if isinstance(s0, dict):
    grip_keys = [k for k in sorted(s0.keys()) if 'grip' in k.lower() or 'finger' in k.lower()]
    for k in grip_keys:
        v = s0[k]
        if hasattr(v, 'shape'):
            print(f"  {k}: shape={v.shape}, values[:3]={np.asarray(v)[:3]}")
        elif isinstance(v, (int, float, np.floating, np.integer)):
            print(f"  {k}: value={v}")
        else:
            print(f"  {k}: type={type(v)}")
EOF