#!/usr/bin/env python3
"""Automated CrossDesk latency smoke test through the CLI agent.

Credentials are read from a host status JSON (device_id/password) or a local
password file. The password is passed to the CLI through fd 3 and the temporary
file is removed immediately after the hello request.
"""

import argparse
import datetime
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import threading
import time


TIMING_RE = re.compile(r"([a-z0-9_]+)=([0-9.]+)")


def credentials(args):
    if args.status_json:
        with open(args.status_json) as f:
            status = json.load(f)
        device = args.device or str(status["device_id"])
        password = status["password"]
        return device, password
    if not args.device:
        raise ValueError("--device is required without --status-json")
    if not args.password_file:
        raise ValueError("--password-file is required without --status-json")
    with open(args.password_file) as f:
        return args.device, f.read().strip()


class Runner:
    def __init__(self, args, password):
        self.args = args
        self.seq = 0
        self.pending = {}
        self.events = []
        self.lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.stop_pointer = threading.Event()
        self.pointer_thread = None
        self.pointer_actions = 0
        self.pointer_errors = 0
        self.logdir = pathlib.Path(args.log_dir)
        self.logdir.mkdir(parents=True, exist_ok=True)
        self.stderr = open(self.logdir / "cli-stderr.log", "ab", buffering=0)

        password_path = self.logdir / ".password"
        fd = os.open(password_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, (password + "\n").encode())
        os.close(fd)
        self.password_path = password_path

        env = os.environ.copy()
        env["CD_PASSWORD_FILE"] = str(password_path)
        self.process = subprocess.Popen(
            [
                "/bin/sh", "-c", 'exec "$@" 3<"$CD_PASSWORD_FILE"', "sh",
                args.cli, "agent", "--stdio", "--password-fd", "3",
                "--server", args.server, "--port", str(args.port),
                "--quality", args.quality, "--log-dir", str(self.logdir),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            env=env,
        )
        threading.Thread(target=self._read_stdout, daemon=True).start()

    def _read_stdout(self):
        for raw in self.process.stdout:
            line = raw.decode(errors="replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                print("Non-JSON CLI output:", line[:500], flush=True)
                continue
            result = msg.get("result")
            if isinstance(result, dict) and "data" in result:
                result["data"] = "<omitted>"
            with self.lock:
                self.events.append(msg)
                rid = msg.get("id")
                if rid in self.pending:
                    self.pending[rid] = msg

    def request(self, method, **params):
        with self.write_lock:
            self.seq += 1
            rid = self.seq
            request = {"id": rid, "method": method}
            request.update(params)
            with self.lock:
                self.pending[rid] = None
            self.process.stdin.write(
                (json.dumps(request, separators=(",", ":")) + "\n").encode()
            )
            self.process.stdin.flush()

        deadline = time.time() + self.args.request_timeout
        while time.time() < deadline:
            with self.lock:
                response = self.pending.get(rid)
            if response is not None:
                return response
            time.sleep(0.02)
        raise TimeoutError(method)

    def status(self):
        return self.request("status")

    def start_pointer_load(self):
        def run():
            observation_id = None
            width = height = 1024
            operation = 0
            while not self.stop_pointer.is_set():
                try:
                    if observation_id is None:
                        shot = self.request("screenshot", timeout_ms=5000)
                        metadata = shot.get("result", {}).get("metadata", {})
                        observation_id = metadata.get("observation_id")
                        image_size = metadata.get("image_size", {})
                        width = int(image_size.get("width", width))
                        height = int(image_size.get("height", height))
                        if not observation_id:
                            raise RuntimeError("screenshot returned no observation_id")

                    actions = []
                    for i in range(8):
                        t = time.time() * 1.7 + i * 0.13
                        x = int(width * (0.5 + 0.35 * math.sin(t)))
                        y = int(height * (0.5 + 0.30 * math.cos(t * 0.83)))
                        actions.append({"type": "move", "x": x, "y": y})
                    operation += 1
                    response = self.request(
                        "action",
                        operation_id=f"pointer-load-{operation}",
                        observation_id=observation_id,
                        action={
                            "type": "sequence",
                            "actions": actions,
                            "interval_ms": 16,
                        },
                    )
                    if "error" in response:
                        self.pointer_errors += 1
                        observation_id = None
                        time.sleep(0.2)
                    else:
                        self.pointer_actions += 1
                except Exception:
                    self.pointer_errors += 1
                    observation_id = None
                    time.sleep(0.5)

        self.pointer_thread = threading.Thread(target=run, daemon=True)
        self.pointer_thread.start()

    def stop(self):
        self.stop_pointer.set()
        if self.pointer_thread:
            self.pointer_thread.join(timeout=1)
        for method in ("disconnect", "exit"):
            try:
                self.request(method)
            except Exception:
                pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.stderr.close()
        try:
            self.password_path.unlink()
        except FileNotFoundError:
            pass
        with open(self.logdir / "protocol.jsonl", "w") as f:
            for event in self.events:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")


def flatten_status(response):
    if "result" in response:
        return response["result"]
    if "params" in response:
        return response["params"]
    return response


def percentile(values, fraction):
    values = sorted(values)
    index = min(len(values) - 1, int(round((len(values) - 1) * fraction)))
    return values[index]


def status_report(samples):
    report = {}
    fields = (
        "capture_to_status_ms",
        "capture_to_receive_ms",
        "receive_to_decode_ms",
        "decode_to_status_ms",
    )
    for field in fields:
        values = [
            sample["video_timing"][field]
            for sample in samples
            if isinstance(sample.get("video_timing"), dict)
            and isinstance(sample["video_timing"].get(field), (int, float))
        ]
        if values:
            report[field] = {
                "n": len(values),
                "avg": sum(values) / len(values),
                "p50": percentile(values, 0.50),
                "p95": percentile(values, 0.95),
                "max": max(values),
            }
    report["ready_samples"] = sum(s.get("state") == "ready" for s in samples)
    report["samples"] = len(samples)
    return report


def frame_report(log_path):
    windows = []
    for line in log_path.read_text(errors="replace").splitlines():
        if "HEADLESS_TIMING" not in line:
            continue
        fields = {m.group(1): float(m.group(2)) for m in TIMING_RE.finditer(line)}
        if fields.get("frames", 0) > 0:
            windows.append(fields)
    if not windows:
        return {"windows": 0}

    result = {"windows": len(windows), "frames": sum(w["frames"] for w in windows)}
    for field in (
        "capture_to_receive_avg_ms",
        "receive_to_decode_avg_ms",
        "capture_to_decode_avg_ms",
        "decode_to_take_avg_ms",
    ):
        pairs = [(w["frames"], w[field]) for w in windows if field in w]
        count = sum(n for n, _ in pairs)
        if count:
            result[field] = sum(n * value for n, value in pairs) / count
    maxima = [w["capture_to_take_max_ms"] for w in windows if "capture_to_take_max_ms" in w]
    if maxima:
        result["capture_to_take_max_ms"] = max(maxima)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default=os.environ.get("CROSSDESK_CLI", "crossdesk-cli"))
    parser.add_argument("--status-json", help="JSON containing device_id and password")
    parser.add_argument("--device")
    parser.add_argument("--password-file")
    parser.add_argument("--server", default="crossdesk.momincong.com")
    parser.add_argument("--port", type=int, default=443)
    parser.add_argument("--quality", default="high")
    parser.add_argument("--codec", choices=["h264", "h265"], default="h264")
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--request-timeout", type=float, default=15)
    parser.add_argument("--mode", choices=["observe", "control"], default="observe")
    parser.add_argument("--pointer-load", action="store_true")
    parser.add_argument(
        "--log-dir",
        default="/tmp/cd-headless-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S"),
    )
    args = parser.parse_args()
    device, password = credentials(args)
    print("device", device, "logdir", args.log_dir, flush=True)

    runner = Runner(args, password)
    samples = []
    try:
        hello = runner.request("hello", protocol="crossdesk-automation/1")
        if "error" in hello:
            raise RuntimeError(hello["error"])
        try:
            runner.password_path.unlink()
        except FileNotFoundError:
            pass
        connect = runner.request(
            "connect",
            device=device,
            mode=args.mode,
            display=0,
            decode_path="minirtc",
            decoder="auto",
            codec=args.codec,
            quality={"low": 0, "medium": 1, "high": 2}[args.quality],
        )
        if "error" in connect:
            raise RuntimeError(connect["error"])

        if args.pointer_load:
            deadline = time.time() + 15
            while time.time() < deadline:
                if flatten_status(runner.status()).get("state") == "ready":
                    break
                time.sleep(0.5)
            runner.start_pointer_load()

        start = time.time()
        while time.time() - start < args.duration:
            time.sleep(1)
            try:
                status = flatten_status(runner.status())
            except Exception as error:
                print("status error:", error, flush=True)
                continue
            samples.append(status)
            timing = status.get("video_timing")
            network = status.get("network") or {}
            print(json.dumps({
                "state": status.get("state"),
                "frame_age_ms": status.get("frame_age_ms"),
                "source_size": status.get("source_size"),
                "timing": timing,
                "rtt_ms": network.get("rtt_ms"),
                "video_bps": network.get("video_bps"),
            }, ensure_ascii=False), flush=True)
            if status.get("state") in ("failed", "closed", "idle"):
                break
    finally:
        runner.stop()

    report = status_report(samples)
    report["frame_timing"] = frame_report(pathlib.Path(args.log_dir) / "cli-stderr.log")
    report["pointer_actions"] = runner.pointer_actions
    report["pointer_errors"] = runner.pointer_errors
    with open(pathlib.Path(args.log_dir) / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("REPORT", json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if report["ready_samples"] > 0 else 2


if __name__ == "__main__":
    sys.exit(main())
