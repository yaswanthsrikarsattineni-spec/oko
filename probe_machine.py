# probe_machine.py — Stage 0 read-only discovery. Writes nothing.
from __future__ import annotations
import importlib.util, json, os, platform, shutil, subprocess, sys

def run(cmd):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20)
        return ((p.stdout or "") + (p.stderr or "")).strip() or "<no output>"
    except Exception as e:
        return f"<unavailable: {type(e).__name__}: {e}>"

def has(m):
    return importlib.util.find_spec(m) is not None

out = {}
out["os_system"] = platform.system()
out["os_platform"] = platform.platform()
out["os_release"] = platform.release()
out["shell"] = os.environ.get("SHELL") or os.environ.get("COMSPEC") or "<unknown>"
out["python_version"] = sys.version.split()[0]
out["python_impl"] = platform.python_implementation()
out["python_executable"] = sys.executable
out["cwd"] = os.getcwd()
out["cpu_count"] = os.cpu_count()
out["disk_free_gib_cwd"] = round(shutil.disk_usage(".").free / 2**30, 1)

pkgs = ["numpy", "scipy", "pandas", "matplotlib", "pytest", "torch",
        "pettingzoo", "gymnasium", "pyarrow", "duckdb", "yaml", "pydantic"]
out["packages_present"] = {p: has(p) for p in pkgs}
try:
    from importlib.metadata import version
    out["package_versions"] = {p: version(p) for p in pkgs if has(p)}
except Exception as e:
    out["package_versions"] = f"<{e}>"

if has("torch"):
    import torch
    out["torch_version"] = torch.__version__
    out["torch_cuda_build"] = torch.version.cuda
    out["torch_hip_build"] = getattr(torch.version, "hip", None)
    out["torch_cuda_is_available"] = bool(torch.cuda.is_available())
    devs = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            pr = torch.cuda.get_device_properties(i)
            devs.append({"index": i, "name": pr.name,
                         "total_memory_gib": round(pr.total_memory / 2**30, 2),
                         "capability": f"{pr.major}.{pr.minor}"})
    out["torch_cuda_devices"] = devs
    mps = getattr(torch.backends, "mps", None)
    out["torch_mps_available"] = bool(mps and mps.is_available())
    out["torch_default_device"] = ("cuda" if torch.cuda.is_available()
                                  else "mps" if out["torch_mps_available"] else "cpu")
else:
    out["torch_version"] = "<torch not installed>"

out["nvidia_smi_L"] = run("nvidia-smi -L")
out["nvidia_smi_query"] = run(
    "nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv")
out["rocm_version"] = run("cat /opt/rocm/.info/version")
out["amd_smi"] = run("rocm-smi --showproductname")

print("===== WARD-RL STAGE 0 PROBE: BEGIN =====")
print(json.dumps(out, indent=2, default=str))
print("===== WARD-RL STAGE 0 PROBE: END =====")