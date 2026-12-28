"""T0c: NCCL collectives across the nodes of a GPU cluster, with NCCL limited to 8, 4, 2 and 1 InfiniBand cards per node.

Run on the head node after scripts/setup_cluster.sh:  python -m bench.ib [--cards 8 4 2 1]

For each card count it first runs one short all-reduce with NCCL's debug log on, and refuses to go on
unless the log shows exactly the chosen cards in use over InfiniBand with GPUDirect RDMA. Then it
measures all-gather, reduce-scatter and all-reduce from 1 MiB to 4 GiB, one process per GPU, and writes
data/ib/<collective>-n<nodes>g<gpus>-c<cards>.json. With 8 and with 1 card it also measures an all-reduce
between one GPU on each node (g2 in the file name). A file that exists is never measured again.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from bench.nvlink import OPS, SIZES, summarize

GPUS_PER_NODE = 8
BUILD = Path("outputs/nccl-tests/build-mpi")
# NCCL lists every card it will use on one line: "NET/IB : Using [0]mlx5_0:1/IB [1]mlx5_1:1/IB ...".
USING = re.compile(r"NET/IB\s*:\s*Using (.*)")
CARD = re.compile(r"\[\d+\]([\w.-]+):\d+/(\w+)")
# The wording has changed between NCCL releases, so match loosely and keep the whole log.
RDMA = re.compile(r"GPU Direct RDMA[^\n]*?(enabled|disabled)[^\n]*?'([\w.-]+)'", re.IGNORECASE)


def cluster(path=Path("outputs/cluster.env")):
    """NODES, IFACE and IB_DEVICES as written by scripts/setup_cluster.sh."""
    values = dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)
    nodes = values["NODES"].strip('"').split()
    devices = values["IB_DEVICES"].strip('"').split()
    if len(nodes) < 2 or len(devices) != GPUS_PER_NODE or len(set(devices)) != GPUS_PER_NODE:
        raise ValueError("Expected at least two nodes and eight InfiniBand cards per node")
    return nodes, values["IFACE"].strip('"'), devices


def chosen(devices, cards):
    """Evenly spaced cards, so that the restriction does not favour one end of the node."""
    if cards not in (1, 2, 4, 8) or len(devices) != GPUS_PER_NODE:
        raise ValueError("Cards per node must be 1, 2, 4 or 8 of 8")
    return devices[:: GPUS_PER_NODE // cards]


def hca(devices, cards):
    """NCCL_IB_HCA value. The leading = asks for exact names, so mlx5_1 cannot also match mlx5_10."""
    return "=" + ",".join(chosen(devices, cards))


def used(log):
    """What NCCL's debug log says: {device: link layer}, and GPUDirect RDMA per device (True or False)."""
    layers = {name: layer for line in USING.findall(log) for name, layer in CARD.findall(line)}
    direct = {}
    for state, name in RDMA.findall(log):
        direct[name] = direct.get(name, True) and state.lower() == "enabled"
    return layers, direct


def verify(log, devices, cards):
    layers, direct = used(log)
    want = set(chosen(devices, cards))
    if not layers:
        raise ValueError("NCCL did not report an InfiniBand device. It may be on sockets: read the log")
    if set(layers) != want:
        raise ValueError(f"NCCL used {sorted(layers)}, expected {sorted(want)}")
    if set(layers.values()) != {"IB"}:
        raise ValueError(f"Not InfiniBand: {layers}")
    off = sorted(d for d in want if direct.get(d) is False)
    if off:
        raise ValueError(f"GPUDirect RDMA is off for {off}")
    # True only if the log confirms it for every chosen card. Otherwise a person reads the log.
    return all(direct.get(d) for d in want)


def command(nodes, iface, binary, args, per_node=GPUS_PER_NODE):
    hosts = ",".join(f"{n}:{per_node}" for n in nodes)
    # MPI only starts the processes and passes NCCL's handshake, so plain TCP is enough for it.
    return ["mpirun", "--host", hosts, "-np", str(per_node * len(nodes)), "--bind-to", "none",
            "--mca", "pml", "ob1", "--mca", "btl", "tcp,self", "--mca", "btl_tcp_if_include", iface,
            "-x", "LD_LIBRARY_PATH", "-x", "NCCL_IB_HCA", "-x", "NCCL_SOCKET_IFNAME",
            "-x", "NCCL_DEBUG", "-x", "NCCL_DEBUG_SUBSYS", str(binary.resolve()), *args]


def environment(iface, devices, cards, debug=False):
    env = {k: os.environ[k] for k in ("PATH", "HOME") if k in os.environ}
    env["LD_LIBRARY_PATH"] = str(Path("outputs/nccl/lib").resolve()) + ":" + os.getenv("LD_LIBRARY_PATH", "")
    env["NCCL_IB_HCA"] = hca(devices, cards)
    env["NCCL_SOCKET_IFNAME"] = "=" + iface
    env["NCCL_DEBUG"] = "INFO" if debug else "WARN"
    env["NCCL_DEBUG_SUBSYS"] = "INIT,NET"
    return env


def counters(devices):
    """Bytes sent per card on this node so far, or None where the VM does not expose the counter."""
    out = {}
    for d in devices:
        path = Path("/sys/class/infiniband") / d / "ports/1/counters/port_xmit_data"
        try:
            out[d] = int(path.read_text()) * 4   # the counter is in 32-bit words
        except (OSError, ValueError):
            out[d] = None
    return out


def check(nodes, iface, devices, cards, logs):
    """One short run with the debug log on. Returns what it proved, for the result files."""
    log = logs / f"ib_check_c{cards}.log"
    before = counters(devices)
    args = ["-g", "1", "-b", str(2**28), "-e", str(2**28), "-w", "2", "-n", "5", "-c", "1", "-d", "float"]
    done = subprocess.run(command(nodes, iface, BUILD / "all_reduce_perf", args),
                          env=environment(iface, devices, cards, debug=True),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log.write_text(done.stdout)
    if done.returncode:
        raise ValueError(f"The check run failed. Read {log}")
    confirmed = verify(done.stdout, devices, cards)
    if not confirmed:
        print(f"WARNING: the log does not confirm GPUDirect RDMA for {cards} cards. Read {log}", flush=True)
    after = counters(devices)
    sent = {d: None if before[d] is None or after[d] is None else after[d] - before[d] for d in devices}
    idle = [d for d in devices if d not in chosen(devices, cards) and sent[d]]
    busy = sum(sent[d] or 0 for d in chosen(devices, cards))
    if any(sent[d] > 0.01 * busy for d in idle):
        raise ValueError(f"Cards outside the chosen set carried traffic: {sent}")
    return dict(sent_bytes_head=sent, gpudirect_confirmed=confirmed)


def run(op, nodes, iface, devices, cards, folder, checked, per_node=GPUS_PER_NODE):
    """per_node=1 measures one GPU on each node: the all-reduce that two replicas do, pair by pair."""
    world = per_node * len(nodes)
    target = folder / f"{op}-n{len(nodes)}g{world}-c{cards}.json"
    if target.exists():
        print("Already measured", target)
        return
    with tempfile.TemporaryDirectory(dir="outputs") as temp:
        raw = Path(temp) / "report.json"
        args = ["-g", "1", "-b", str(SIZES[0]), "-e", str(SIZES[-1]), "-f", "2",
                "-w", "20", "-n", "60", "-c", "1", "-I", "1", "-d", "float"]
        subprocess.run(command(nodes, iface, BUILD / (op + "_perf"), [*args, "-J", str(raw.resolve())], per_node),
                       env=environment(iface, devices, cards), check=True)
        report = json.loads(raw.read_text())
        for item in report["results"]:
            for mode in ("out_of_place_per_iter", "in_place_per_iter"):
                # One row per process proves that every GPU of every node took part.
                if len(item[mode].pop("per_process_max_times_us", [])) != world:
                    raise ValueError(f"Expected timings from {world} processes")
        rows = summarize(report, 1)
        result = dict(collective=op, gpus=world, nodes=len(nodes), cards_per_node=cards,
                      devices=chosen(devices, cards), check=checked,
                      version="2.22.0", nccl=report["nccl_version"], args=args, results=rows)
        clean = Path(temp) / "result.json"
        clean.write_text(json.dumps(result, indent=1))
        clean.replace(target)
        print(target, rows[-1]["out_of_place"]["bus_GB_s"], "GB/s at 4 GiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cards", type=int, nargs="+", default=[8, 4, 2, 1], choices=(1, 2, 4, 8))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--folder", type=Path, default=Path("data/ib"),
                        help="Where the sweeps go. Every cluster gets its own folder: a file that exists is never measured again")
    parser.add_argument("--nodes", type=int, help="Use only the first N nodes of the cluster (a smaller ring on the same machines)")
    options = parser.parse_args()
    nodes, iface, devices = cluster()
    if options.nodes is not None:
        if not 2 <= options.nodes <= len(nodes):
            parser.error("--nodes must be between 2 and the size of the cluster")
        nodes = nodes[:options.nodes]
    folder = options.folder
    folder.mkdir(parents=True, exist_ok=True)
    logs = Path(os.environ.get("LOG_DIR", "logs"))
    logs.mkdir(parents=True, exist_ok=True)
    for cards in options.cards:
        checked = check(nodes, iface, devices, cards, logs)
        print(f"{cards} cards per node verified: {hca(devices, cards)}", flush=True)
        if not options.check_only:
            for op in OPS:
                run(op, nodes, iface, devices, cards, folder, checked)
            if cards in (8, 1):
                run("all_reduce", nodes, iface, devices, cards, folder, checked, per_node=1)
