cd /home/wangyuhan/PointWorld
export RUN_DIR="wandb/run-20260809_065351-ucghopkr"

python3 - "$RUN_DIR" <<'PY'
import os, sys, json, subprocess, warnings
warnings.filterwarnings("ignore")

run_dir = sys.argv[1]
# ── 1. 读 metadata.json 看有没有 run id
meta = None
for name in ("files/wandb-metadata.json",):
    p = os.path.join(run_dir, name)
    if os.path.exists(p):
        meta = json.load(open(p))
        break

# ── 2. 调用 `wandb sync --view ...` 或用 wandb.apis.InternalApi 直接读本地 run 缓存
#    PointWorld 容器 99% 有 wandb SDK。先尝试 InternalApi 直接读本地 sqlite / history 缓存
try:
    import wandb
    from wandb.sdk.internal.internal_api import InternalApi
except Exception as e:
    print(f"[FATAL] wandb SDK import 失败：{e}。请直接跳到文末网页端查看指南。")
    sys.exit(1)

# 拿 run 路径（entity/project/run_id）：从 wandb-metadata.json 的 args 里 --exp_name 拿的就是 run name，run_id 在 files/config.yaml 或 run-<id>.wandb 的文件名前缀
run_id = os.path.basename(run_dir).split("-")[-1]
print("run_id (from dir suffix):", run_id)

# 最快：直接用 wandb.Api().runs(path, filters=...) 在离线模式下也能从本地缓存读
try:
    api = wandb.Api()
except Exception as e:
    print("wandb.Api() 初始化失败（可能是离线模式，这是正常的）：", e)
    print("")
    print("───── 【FALLBACK：直接读本地 run 的 summary.json / history 缓存】─────")
    # fallback：在 wandb 离线目录下有 summary / samples 缓存文件，按后缀搜
    candidates = []
    for root, _, files in os.walk(run_dir):
        for f in files:
            if f.endswith((".json", ".jsonl")) and not f.endswith("wandb-metadata.json"):
                fp = os.path.join(root, f)
                try:
                    sz = os.path.getsize(fp)
                except OSError:
                    continue
                if sz < 10:
                    continue
                candidates.append((fp, sz))
    candidates.sort(key=lambda x: -x[1])
    print("找到的候选 json/jsonl 缓存文件：")
    for fp, sz in candidates[:20]:
        print(f"   {sz:>10d} bytes  {fp}")
        # 1KB 以内文件直接 dump
        if sz < 10240:
            try:
                head = open(fp).read(800)
                print("        head 800 bytes:", head.replace("\n","\n        "))
            except Exception as e:
                print("        读取失败：", e)
    sys.exit(0)

# （如果走到了这里，说明 wandb SDK API 初始化成功了，尝试直接从远程拉 / 本地 cache 读）
project_path = None
# 尝试从 config.yaml 里找 entity/project
cfg_p = os.path.join(run_dir, "files", "config.yaml")
if os.path.exists(cfg_p):
    try:
        text = open(cfg_p).read(20000)
        import re
        m = re.search(r"entity:\s*['\"]?([A-Za-z0-9_\-/\.\:]+)", text)
        e = m.group(1) if m else None
        m = re.search(r"project:\s*['\"]?([A-Za-z0-9_\-/\.\:]+)", text)
        prj = m.group(1) if m else None
        if e and prj:
            project_path = f"{e}/{prj}"
    except Exception as ex:
        print("config.yaml 解析跳过：", ex)

print("project_path (from config.yaml):", project_path)
runs = []
if project_path:
    try:
        runs = api.runs(project_path, filters={"name": {"$regex": "velocity_reg_stepscale"}})
        for r in runs[:3]:
            print(f"Found run: {r.name}  id={r.id}  state={r.state}")
            # 打印 summary 里的正则键
            print("  summary (正则相关 key only):")
            for k, v in sorted(r.summary.items()):
                if "step_scale" in k:
                    print(f"    {k} = {v}")
            # 拿最后 10 个 history 行
            print("  最后 5 条 history (正则 + loss 相关):")
            h = r.history(keys=["_step",
                                "_debug/step_scale_v_sq_mean/mean",
                                "_debug/step_scale_penalty/mean",
                                "_debug/step_scale_reg_weight/mean",
                                "progress_loss_raw/mean",
                                "action_loss_raw/mean",
                                "goal_loss_raw/mean"], pandas=False)
            rows = h[-5:] if isinstance(h, list) else list(h[-5:].to_dict(orient="records").values())[0] if hasattr(h,"to_dict") else []
            for row in rows[-5:]:
                print("   ", row)
    except Exception as e:
        print("runs 查询失败（如果是离线正常）：", type(e).__name__, e)
PY