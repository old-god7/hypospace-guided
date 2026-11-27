"""Manage only this project's local server. Does not download weights."""
import argparse
import json
import subprocess
import time
from urllib.request import urlopen
from hypoguide.util import ROOT, read, write, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["start", "stop", "status"])
    parser.add_argument("--port", type=int, default=18387)
    parser.add_argument("--assets", default=str(ROOT.parent / "HypoSpace_Constraints/runtime"))
    args = parser.parse_args()
    from pathlib import Path
    receipt = ROOT / "runs/server.json"
    if args.action == "start":
        assets = Path(args.assets).resolve()
        model = assets / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
        exe = assets / "llama-b12674/llama-server.exe"
        if sha(model) != "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e":
            raise ValueError("Unverified model")
        import socket
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", args.port)) == 0:
                raise ValueError("Port in use; not replacing existing service")
        command = [str(exe), "--model", str(model), "--alias", "qwen2.5-1.5b-instruct-q4_k_m",
                   "--ctx-size", "8192", "--parallel", "1", "--gpu-layers", "99",
                   "--threads", "4", "--host", "127.0.0.1", "--port", str(args.port)]
        receipt.parent.mkdir(exist_ok=True)
        with (ROOT / "runs/server.stdout.log").open("ab") as out, (ROOT / "runs/server.stderr.log").open("ab") as err:
            proc = subprocess.Popen(command, stdout=out, stderr=err, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        write(receipt, {"pid": proc.pid, "command": command, "executable": str(exe), "port": args.port,
                        "model_sha256": sha(model), "exe_sha256": sha(exe), "stopped": False})
        print(json.dumps({"pid": proc.pid, "port": args.port}))
    elif args.action == "stop":
        import psutil
        r = read(receipt)
        if r.get("stopped"):
            print("Already stopped")
            return
        try:
            proc = psutil.Process(r["pid"])
            if Path(proc.exe()).resolve() != Path(r["executable"]).resolve() or proc.cmdline()[1:] != r["command"][1:]:
                raise ValueError("PID identity differs; refusing to terminate")
            proc.terminate()
            proc.wait(timeout=15)
        except psutil.NoSuchProcess:
            pass
        r["stopped"] = True
        write(receipt, r)
        print("Stopped owned server")
    else:
        try:
            with urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as response:
                print(response.read().decode())
        except Exception as exc:
            print(type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
