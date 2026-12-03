"""Run one workload end to end on GPU (Perlmutter) or TPU (Cloud TPU VM): start vLLM, wait for it, warm up, sweep concurrency, shut down.

Run on a Perlmutter compute node (after `salloc`, with the cs5470-ep env active), from any directory.

Examples:
    python scripts/run_workload.py --config C1                                   # GPU, defaults below
    python scripts/run_workload.py --platform tpu --config C1                    # same run on TPU
    python scripts/run_workload.py --config C2 --concurrency 256 128 64 32 16
    python scripts/run_workload.py --config C3 --workload decode --reps 3
    python scripts/run_workload.py --config C1 --dry-run                         # print commands only
    python scripts/run_workload.py --config C4                                   # 8 GPUs: inside `salloc -N 2`

On GPU, run on a Perlmutter compute node (after `salloc`, cs5470-ep env active). On TPU, run on
the TPU VM with the vllm-tpu env active. Either way, from any directory.

C4 and C5 use 8 GPUs = 2 Perlmutter nodes. Run them inside a 2-node `salloc` from the first node;
the script starts the second node's part with `srun`. GPU only for now.
    C4  one server across both nodes: TP=4 inside each node x DP=2, EP over all 8 GPUs
    C5  two independent C3 servers (one per node) behind scripts/lb_proxy.py on the usual port

Each run writes one folder, results/<platform>/<run-name>/:
    run_meta.json        exact commands, args, versions, hostname, devices
    c<C>_r<R>.json       vllm bench serve results (what the plots read)
    logs/server.log      vllm serve output (C4/C5 also write server_node1.log, and C5 proxy.log)
    logs/warmup.log      warm-up client output
    logs/c<C>_r<R>.log   client output for each point (the summary table you see in the terminal)
    logs/driver.log      everything this script printed
Plot them with `python analysis/plot_throughput.py`.
"""
import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Parallel layout per config (see the proposal's experiment table). Each maps the
# device count to vLLM serve flags for a single-node server.
CONFIGS = {
    "C1": lambda n: ["--tensor-parallel-size", str(n)],                                   # TP only, no EP
    "C2": lambda n: ["--data-parallel-size", str(n), "--enable-expert-parallel"],         # EP, DP attention
    "C3": lambda n: ["--tensor-parallel-size", str(n), "--enable-expert-parallel"],       # EP + TP attention
}
# 8-GPU configs span 2 nodes x 4 GPUs (see server_plan). C6 = best of C4/C5 with another
# all-to-all backend or --enable-dbo; run it as C4/C5 with --extra-server-args and --name C6-...
MULTI_NODE = {"C4", "C5"}
GPUS_PER_NODE = 4
DP_RPC_PORT = 13345     # C4: head node's data-parallel RPC port
REPLICA_PORT = 8100     # C5: each replica's own port; the proxy listens on --port

# Workloads and phases from workloads/sharegpt/README.md, as `vllm bench serve` flags.
SHAREGPT = [
    "--dataset-name", "sharegpt",
    "--dataset-path", "{dataset_path}"
]

TRACELAB = [
    "--dataset-name", "custom",
    "--dataset-path", "{dataset_path}",
    "--custom-output-len", "-1",
    "--skip-chat-template"
]

WORKLOADS = {
    "sharegpt": SHAREGPT,  
    "tracelab": TRACELAB,                                                # prefill + decode co-located
    "prefill": SHAREGPT + ["--sharegpt-output-len", "1"],                  # prefill-only
    "decode": ["--dataset-name", "random", "--random-input-len", "128",    # decode-only
               "--random-output-len", "1024"],
}

# Server settings shared by every run (workloads/sharegpt/README.md section 6).
SERVER_FLAGS = ["--max-num-seqs", "256",
                "--no-enable-prefix-caching",
                "--generation-config", "vllm"]

ROOT = Path(__file__).resolve().parents[1]  # repo root; results always land in ROOT/results

# Perlmutter keeps data on $PSCRATCH; the TPU VM has no scratch, so default to ~/data there.
DEFAULT_DATASET = os.path.join(os.environ.get("PSCRATCH", os.path.expanduser("~")), "data",
                               "ShareGPT_V3_unfiltered_cleaned_split.json")


DEFAULT_TRACELAB = os.path.join(
    os.environ.get("PSCRATCH", os.path.expanduser("~")),
    "data",
    "tracelab_500.jsonl"
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, choices=sorted(set(CONFIGS) | MULTI_NODE))
    p.add_argument("--platform", default="gpu", choices=["gpu", "tpu"])
    p.add_argument("--devices", type=int, help="GPUs / TPU chips to use (default 4; C4/C5: 8)")
    p.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    p.add_argument("--workload", default="sharegpt", choices=sorted(WORKLOADS))
    p.add_argument("--dataset-path", default=None)
    p.add_argument("--max-model-len", type=int, default=None)
    p.add_argument("--concurrency", type=int, nargs="+", default=[256, 128, 64, 32, 16, 8, 4, 2, 1],
                   help="sweep points, run in this order (default: high to low, fast ones first)")
    p.add_argument("--num-prompts", type=int, default=500)
    p.add_argument("--reps", type=int, default=1, help="repeats per concurrency (final runs: 3)")
    p.add_argument("--name", help="results folder name (default: <config>-<workload>-<model>-<devices><platform>)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--startup-timeout", type=int,
                   help="seconds to wait for the server (default 1200 on GPU, 3600 on TPU: XLA compiles every batch shape)")
    p.add_argument("--skip-existing", action="store_true", help="skip points whose result file exists")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--extra-server-args", default="", help='extra vllm serve flags, e.g. "--all2all-backend naive"')
    p.add_argument("--dry-run", action="store_true", help="print the commands without running anything")
    args = p.parse_args()
    if args.max_model_len is None:
        args.max_model_len = (
            32768 if args.workload == "tracelab" else 4096
        )
    if args.dataset_path is None:
        if args.workload == "tracelab":
            args.dataset_path = DEFAULT_TRACELAB
        else:
            args.dataset_path = DEFAULT_DATASET
    if args.devices is None:
        args.devices = 2 * GPUS_PER_NODE if args.config in MULTI_NODE else 4
    if args.config in MULTI_NODE:
        if args.platform != "gpu":
            p.error(f"{args.config} is GPU-only for now (TPU v6e-8 is a single host; not wired up yet)")
        if args.devices != 2 * GPUS_PER_NODE:
            p.error(f"{args.config} is defined for 2 nodes x {GPUS_PER_NODE} GPUs = {2 * GPUS_PER_NODE} devices")
    return args


def server_cmd(args):
    return (
        ["vllm", "serve", args.model]
        + CONFIGS[args.config](args.devices)
        + SERVER_FLAGS
        + ["--max-model-len", str(args.max_model_len)]
        + ["--port", str(args.port)]
        + shlex.split(args.extra_server_args)
    )


def host_ip(name):
    try:
        return socket.gethostbyname(name)
    except OSError:
        return name  # dry run off-cluster: show the hostname instead


def job_nodes():
    """Hostnames of this Slurm allocation, current node first (it runs the API / proxy)."""
    nodelist = os.environ.get("SLURM_JOB_NODELIST")
    if not nodelist:
        return []
    names = subprocess.run(["scontrol", "show", "hostnames", nodelist],
                           capture_output=True, text=True).stdout.split()
    here = socket.gethostname().split(".")[0]
    return sorted(names, key=lambda n: n != here)


def server_plan(args, nodes):
    """[(node or None for this one, role, command)]; plus the URLs that must answer /health."""
    extra = shlex.split(args.extra_server_args)
    base = (
        ["vllm", "serve", args.model]
        + SERVER_FLAGS
        + ["--max-model-len", str(args.max_model_len)]
    )
    if args.config not in MULTI_NODE:
        return [(None, "server", server_cmd(args))], [f"http://localhost:{args.port}/health"]
    head, worker = nodes[0], nodes[1]
    if args.config == "C4":
        # One server over both nodes: each DP rank is TP=4 inside a node; EP = TP x DP = 8.
        dp = ["--tensor-parallel-size", str(GPUS_PER_NODE), "--enable-expert-parallel",
              "--data-parallel-size", "2", "--data-parallel-size-local", "1",
              "--data-parallel-address", host_ip(head),
              "--data-parallel-rpc-port", str(DP_RPC_PORT)]
        return ([(None, "server", base + dp + ["--port", str(args.port)] + extra),
                 (worker, "server_node1", base + dp + ["--headless", "--data-parallel-start-rank", "1"] + extra)],
                [f"http://localhost:{args.port}/health"])
    # C5: two independent C3 replicas, one per node, behind the least-loaded proxy on --port.
    replica = base + CONFIGS["C3"](GPUS_PER_NODE) + ["--port", str(REPLICA_PORT)] + extra
    proxy = [sys.executable, str(ROOT / "scripts" / "lb_proxy.py"), "--port", str(args.port),
             "--upstream", f"http://localhost:{REPLICA_PORT}", f"http://{worker}:{REPLICA_PORT}"]
    return ([(None, "server", replica), (worker, "server_node1", replica), (None, "proxy", proxy)],
            [f"http://localhost:{REPLICA_PORT}/health", f"http://{worker}:{REPLICA_PORT}/health",
             f"http://localhost:{args.port}/health"])


def launch(node, cmd, log_path):
    """Start cmd here, or on another node of the allocation via srun (inherits this env)."""
    if node:
        cmd = ["srun", "--nodes=1", "--ntasks=1", f"--nodelist={node}",
               f"--gpus-per-node={GPUS_PER_NODE}", "--overlap"] + cmd
    log = open(log_path, "w")
    log.write(f"$ {shlex.join(cmd)}\n")
    log.flush()
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


def bench_cmd(args, concurrency, num_prompts, out_dir=None, filename=None):
    workload = [a.format(dataset_path=args.dataset_path) for a in WORKLOADS[args.workload]]
    cmd = (["vllm", "bench", "serve", "--backend", "vllm", "--model", args.model,
            "--endpoint", "/v1/completions", "--port", str(args.port)] + workload
           + ["--num-prompts", str(num_prompts), "--seed", "0", "--ignore-eos",
              "--request-rate", "inf", "--max-concurrency", str(concurrency)])
    if out_dir:
        cmd += ["--save-result", "--save-detailed", "--result-dir", str(out_dir), "--result-filename", filename]
    return cmd


class Tee:
    """Write to the terminal and a log file at once."""
    def __init__(self, stream, path):
        self.stream, self.file = stream, open(path, "a")

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stream.flush()


def run_logged(cmd, log_path):
    """Run cmd, streaming its output to the terminal and to log_path."""
    print(f"$ {shlex.join(cmd)}  (log: {log_path})")
    with open(log_path, "w") as log:
        log.write(f"$ {shlex.join(cmd)}\n")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        if proc.wait():
            sys.exit(f"command failed with exit code {proc.returncode}; see {log_path}")


def wait_for_servers(procs, urls, timeout):
    """procs: [(role, Popen, log_path)]. Waits until every URL answers, failing fast if a process exits."""
    start, pending = time.time(), list(urls)
    while time.time() - start < timeout:
        for role, proc, log_path in procs:
            if proc.poll() is not None:
                tail = log_path.read_text(errors="replace").splitlines()[-30:]
                sys.exit(f"{role} exited with code {proc.returncode} during startup. Last lines of {log_path}:\n"
                         + "\n".join(tail))
        while pending:
            try:
                with urllib.request.urlopen(pending[0], timeout=5):
                    print(f"ready: {pending[0]} after {time.time() - start:.0f}s")
                    pending.pop(0)
            except OSError:
                break
        if not pending:
            return
        time.sleep(5)
    sys.exit(f"not ready after {timeout}s: {pending[0]}; see logs/")


def stop_server(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


# Runs in a child process: importing torch/vLLM/JAX can claim the accelerator (only one process
# may hold a TPU), and the driver has to leave it free for vllm serve.
VERSION_PROBE = """
import json
out = {}
def probe(fn):
    try:
        out.update(fn())
    except Exception as e:
        out.setdefault("probe_errors", []).append(repr(e))
def vllm_torch():
    import torch, vllm
    return {"vllm": vllm.__version__, "torch": torch.__version__}
def cuda():
    import torch
    return {"cuda": torch.version.cuda, "nccl": ".".join(map(str, torch.cuda.nccl.version()))}
def jax_tpu():
    import jax
    return {"jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}
probe(vllm_torch)
probe(cuda)
probe(jax_tpu)
print(json.dumps(out))
"""


def versions(platform):
    """Best-effort versions and devices; whatever is missing on this platform is recorded, not fatal."""
    out = {"hostname": socket.gethostname()}
    probe = subprocess.run([sys.executable, "-c", VERSION_PROBE], capture_output=True, text=True)
    try:
        out.update(json.loads(probe.stdout.strip().splitlines()[-1]))
    except (IndexError, json.JSONDecodeError):
        out["probe_errors"] = [probe.stderr.strip()[-500:]]
    if platform == "gpu":
        try:
            out["gpus"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                         capture_output=True, text=True).stdout.strip().splitlines()
        except FileNotFoundError:
            pass
    return out


def main():
    args = parse_args()
    if args.startup_timeout is None:
        args.startup_timeout = 3600 if args.platform == "tpu" else 1200
    model_slug = args.model.split("/")[-1].lower()
    name = args.name or f"{args.config}-{args.workload}-{model_slug}-{args.devices}{args.platform}"
    out_dir = ROOT / "results" / args.platform / name
    nodes = job_nodes()
    if args.config in MULTI_NODE and len(nodes) != 2:
        if not args.dry_run:
            sys.exit(f"{args.config} needs a 2-node allocation (found {len(nodes) or 'none'}): "
                     'salloc -N 2 -C "gpu&hbm40g" --gpus-per-node 4 ...')
        nodes = ["<node0>", "<node1>"]
    elif args.config in MULTI_NODE and nodes[0] != socket.gethostname().split(".")[0] and not args.dry_run:
        sys.exit(f"run this from one of the job's nodes ({', '.join(nodes)}), not {socket.gethostname()}")
    plan, health_urls = server_plan(args, nodes)
    serve = plan[0][2]

    if args.dry_run:
        for node, role, cmd in plan:
            print(f"{role} ({node or 'this node'}):", shlex.join(cmd))
        if not args.no_warmup:
            print("warmup:", shlex.join(bench_cmd(args, 16, 50)))
        for c in args.concurrency:
            for rep in range(args.reps):
                print(f"c={c} r={rep}:", shlex.join(bench_cmd(args, c, args.num_prompts, out_dir, f"c{c}_r{rep}.json")))
        return

    if args.platform == "gpu" and socket.gethostname().startswith("login"):
        sys.exit("this is a login node; run inside `salloc` on a compute node (nid...)")
    if args.workload != "decode" and not Path(args.dataset_path).exists():
        sys.exit(f"dataset not found: {args.dataset_path} (see docs/setup-{args.platform}.md)")

    logs = out_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(sys.stdout, logs / "driver.log")
    meta = {"args": vars(args), "server_cmd": serve, **versions(args.platform)}
    if len(plan) > 1:
        meta["nodes"] = nodes
        meta["server_cmds"] = {role: {"node": node or nodes[0], "cmd": cmd} for node, role, cmd in plan}
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))

    procs = []
    try:
        for node, role, cmd in plan:
            log_path = logs / f"{role}.log"
            print(f"starting {role} on {node or 'this node'} (log: {log_path}):\n  {shlex.join(cmd)}")
            procs.append((role, launch(node, cmd, log_path), log_path))
        wait_for_servers(procs, health_urls, args.startup_timeout)
        if not args.no_warmup:
            print("warm-up (50 prompts, c=16, not saved)")
            run_logged(bench_cmd(args, 16, 50), logs / "warmup.log")
        for c in args.concurrency:
            for rep in range(args.reps):
                filename = f"c{c}_r{rep}.json"
                if args.skip_existing and (out_dir / filename).exists():
                    print(f"skip {filename} (exists)")
                    continue
                print(f"=== c={c} rep={rep}")
                run_logged(bench_cmd(args, c, args.num_prompts, out_dir, filename), logs / f"c{c}_r{rep}.log")
    finally:
        for _, proc, _ in reversed(procs):  # proxy first, then the servers
            stop_server(proc)
    print(f"done; results in {out_dir}. Plot: python analysis/plot_throughput.py")
    print("CCL-Bench: export this run in the separate Python 3.12 analysis environment; see docs/ccl-bench.md")


if __name__ == "__main__":
    main()
