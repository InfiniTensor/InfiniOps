"""Read-only A100 host discovery; this does not qualify an SDK."""

import csv
import datetime
import json
import os
import platform
import shutil
import socket
import subprocess


def _run(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        return {
            "command": command,
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "returncode": None, "error": str(error)}


def collect(runner=_run):
    query = runner(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used,utilization.gpu,driver_version,mig.mode.current",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus = []
    problems = []
    if query["returncode"] == 0:
        try:
            for row in csv.reader(query["stdout"].splitlines()):
                if len(row) != 9:
                    raise ValueError("GPU query must contain nine columns")
                row = [item.strip() for item in row]
                gpus.append(
                    {
                        "index": int(row[0]),
                        "name": row[1],
                        "uuid": row[2],
                        "pci_bus_id": row[3],
                        "memory_total_mib": int(row[4]),
                        "memory_used_mib": int(row[5]),
                        "utilization_percent": int(row[6]),
                        "driver": row[7],
                        "mig": row[8],
                    }
                )
        except (ValueError, TypeError) as error:
            problems.append(str(error))
    else:
        problems.append("nvidia-smi query failed")
    if len(gpus) != 8 or len({g["uuid"] for g in gpus}) != 8:
        problems.append("The qualification host must expose eight distinct GPUs")
    for gpu in gpus:
        if "A100" not in gpu["name"] or not 38000 <= gpu["memory_total_mib"] <= 43000:
            problems.append(f"GPU {gpu['index']} is not an A100 40GB")
        if gpu["mig"] != "Disabled":
            problems.append(f"GPU {gpu['index']} MIG is not disabled")
    tools = {}
    for name, arguments in {
        "cmake": ["--version"],
        "ninja": ["--version"],
        "nvcc": ["--version"],
        "g++": ["--version"],
        "git": ["--version"],
        "xmake": ["--version"],
        "readelf": ["--version"],
        "patch": ["--version"],
    }.items():
        location = shutil.which(name)
        tools[name] = {
            "path": location,
            "probe": runner([location or name, *arguments]),
        }
        if tools[name]["probe"]["returncode"] != 0:
            problems.append(f"Missing or unusable build tool: {name}")
    return {
        "schema_version": 1,
        "kind": "host-preflight",
        "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpus": gpus,
        "gpu_query": query,
        "tools": tools,
        "topology": runner(["nvidia-smi", "topo", "-m"]),
        "compute_processes": runner(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ]
        ),
        "busy_gpu_indices": [
            g["index"]
            for g in gpus
            if g["memory_used_mib"] > 256 or g["utilization_percent"] > 0
        ],
        "status": "READY_FOR_BASELINE" if not problems else "NOT_READY",
        "problems": problems,
        "sdk_qualified": False,
    }


if __name__ == "__main__":
    print(json.dumps(collect(), indent=2, ensure_ascii=False))
