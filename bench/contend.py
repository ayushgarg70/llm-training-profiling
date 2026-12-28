"""Does a matrix multiply slow down when communication runs beside it on the same GPU? A timed test, no profiler.

    torchrun --nproc_per_node=8 -m bench.contend --model 1b --tokens 4096 --name s6-contend-1b-t4096
    python -m bench.contend --cpu --name local-check --folder outputs/contend-check      (plumbing only, no GPU)
    python -m bench.contend --summarize data/contend/s6-contend-1b-t4096.json

Every GPU runs the same burst of multiplies: the linear layers of one transformer block, forward and backward
(21 multiplies per block: each layer's forward, its gradient for the input and its gradient for the weight), on
the shapes of a real step, in BF16. A CUDA event is recorded between every two multiplies, so every multiply is
timed on the GPU's own clock. The burst runs under several conditions, interleaved so that drift cannot favour one:

    alone1       GPU 0 runs the burst, the other GPUs are idle
    alone        every GPU runs the burst at the same moment, nothing beside it
    gather       every GPU runs the burst while a train of all-gathers of one block's parameters runs beside it
    scatter      the same with reduce-scatters of one block's gradients
    copy         the same with a train of plain copies inside the GPU (no NCCL, no NVLink) on a second stream
    neighbours   GPU 0 runs the burst while the other GPUs all-gather among themselves
    gather_only, scatter_only, copy_only     the train with no burst, for the train's own time

The train's collectives are issued async, so the stream the multiplies run on never waits for them (PyTorch runs
them one after another on the process group's own stream), and its copies go to a separate high-priority stream
like the ones FSDP uses. The train's start and end are CUDA events as well, and a multiply counts as "beside"
the train only if it lies wholly between them. The table also shows the multiplies of the same bursts that
began after the train had ended ("rest"): if those are slow too, the cost outlasts the overlap.

Writes <folder>/<name>.json once and never replaces it. --summarize prints the table of a finished file.
"""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import time

# Same switch as launch/train.py: each rank on its own block of CPU cores.
if os.environ.get("TP_PIN") and hasattr(os, "sched_setaffinity"):
    _n, _rank = int(os.environ["TP_PIN"]), int(os.environ.get("LOCAL_RANK", "0"))
    os.sched_setaffinity(0, range(_rank * _n, (_rank + 1) * _n))

# Linear layers of one block: name, inputs, outputs. From TorchTitan's Llama 3 configurations.
MODELS = {
    "1b": dict(dim=2048, kv=512, hidden=8192),
    "8b": dict(dim=4096, kv=1024, hidden=14336),
    "tiny": dict(dim=64, kv=32, hidden=128),
}
CONDITIONS = ("alone1", "alone", "gather", "scatter", "copy", "neighbours", "gather_only", "scatter_only", "copy_only")
TRAINS = dict(gather="gather", scatter="scatter", copy="copy", neighbours="gather",
              gather_only="gather", scatter_only="scatter", copy_only="copy")


def layers(model):
    m = MODELS[model]
    d, kv, h = m["dim"], m["kv"], m["hidden"]
    return [("wq", d, d), ("wk", d, kv), ("wv", d, kv), ("wo", d, d), ("w1", d, h), ("w3", d, h), ("w2", h, d)]


def block_parameters(model):
    return sum(i * o for _, i, o in layers(model))


def multiplies(model, tokens):
    """The burst's multiplies for one block: (label, rows, inner, columns)."""
    out = []
    for name, i, o in layers(model):
        out.append((f"{name}.forward", tokens, i, o))
        out.append((f"{name}.grad_input", tokens, o, i))
        out.append((f"{name}.grad_weight", o, tokens, i))
    return out


def train_length(burst_ms, one_ms):
    """Collectives needed to cover a burst with room for both to slow down."""
    return max(4, math.ceil(2.5 * burst_ms / one_ms) + 4)


class Bench:
    """One rank's side of the test. `cpu` replaces GPU events by the wall clock and collectives by copies."""

    def __init__(self, model, tokens, blocks, cpu=False, pause_ms=0):
        import torch
        self.torch, self.cpu, self.pause = torch, cpu, pause_ms / 1e3
        self.rank = 0 if cpu else torch.distributed.get_rank()
        self.world = 1 if cpu else torch.distributed.get_world_size()
        self.device = torch.device("cpu") if cpu else torch.device("cuda", torch.cuda.current_device())
        dtype = torch.float32 if cpu else torch.bfloat16
        gen = torch.Generator().manual_seed(1234 + self.rank)
        self.labels, self.ops = [], []
        made = {}

        def tensor(*shape):
            if shape not in made:
                made[shape] = (torch.randn(*shape, generator=gen) * 0.02).to(self.device, dtype)
            return made[shape]

        for label, rows, inner, cols in multiplies(model, tokens):
            self.labels.append(label)
            self.ops.append((tensor(rows, inner), tensor(inner, cols), torch.empty(rows, cols, device=self.device, dtype=dtype)))
        self.labels = self.labels * blocks
        self.ops = self.ops * blocks
        # FSDP gathers parameters in BF16 and reduces gradients in FP32 (TorchTitan's mixed precision).
        numel = block_parameters(model)
        shard = -(-numel // max(self.world, 1))
        self.gather_in = torch.zeros(shard, device=self.device, dtype=dtype)
        self.gather_out = torch.empty(shard * self.world, device=self.device, dtype=dtype)
        self.scatter_in = torch.zeros(shard * self.world, device=self.device, dtype=torch.float32)
        self.scatter_out = torch.empty(shard, device=self.device, dtype=torch.float32)
        self.copy_out = torch.empty_like(self.gather_out)
        self.others = None
        if not cpu:
            # The same priority FSDP gives its all-gather and reduce-scatter streams.
            self.side = torch.cuda.Stream(priority=-1)
            if self.world >= 3:
                self.others = torch.distributed.new_group(ranks=list(range(1, self.world)))
                if self.rank > 0:
                    self.near_in = torch.zeros(shard, device=self.device, dtype=dtype)
                    self.near_out = torch.empty(shard * (self.world - 1), device=self.device, dtype=dtype)

    # -- clocks ---------------------------------------------------------------------------------------------
    def mark(self, stream=None):
        if self.cpu:
            return time.perf_counter()
        event = self.torch.cuda.Event(enable_timing=True)
        event.record(stream) if stream is not None else event.record()
        return event

    def between(self, a, b):
        return (b - a) * 1e3 if self.cpu else a.elapsed_time(b)

    def settle(self):
        if not self.cpu:
            self.torch.cuda.synchronize()

    def barrier(self):
        if not self.cpu:
            self.torch.distributed.barrier()
            self.torch.cuda.synchronize()

    # -- the two things that run ---------------------------------------------------------------------------
    def burst(self):
        marks = [self.mark()]
        for a, b, c in self.ops:
            self.torch.mm(a, b, out=c)
            marks.append(self.mark())
        return marks

    def train(self, kind, count, group=None):
        """Issue `count` operations back to back without waiting for them. Returns (start mark, last collective).

        Collectives are issued async, as FSDP's are when it overlaps them with compute: PyTorch runs them one after
        another on the process group's own stream, and the stream the multiplies run on never waits for them."""
        torch = self.torch
        if self.cpu:
            start = self.mark()
            for _ in range(count):
                self.copy_out.copy_(self.gather_out)
            return start, None
        dist = torch.distributed
        work = None
        with torch.cuda.stream(self.side):
            start = self.mark(self.side)
            for _ in range(count):
                if kind == "copy":
                    self.copy_out.copy_(self.gather_out)
                elif kind == "scatter":
                    work = dist.reduce_scatter_tensor(self.scatter_out, self.scatter_in, op=dist.ReduceOp.SUM, async_op=True)
                elif group is not None:
                    work = dist.all_gather_into_tensor(self.near_out, self.near_in, group=group, async_op=True)
                else:
                    work = dist.all_gather_into_tensor(self.gather_out, self.gather_in, async_op=True)
        return start, work

    def train_end(self, work):
        """A mark that completes when the train does. Called after the burst has been queued."""
        if self.cpu:
            return self.mark()
        with self.torch.cuda.stream(self.side):
            if work is not None:
                work.wait()   # makes the side stream (or, with blocking waits, this thread) wait for the last collective
            return self.mark(self.side)

    def once(self, condition, count):
        """One repetition of one condition on this rank. Every rank calls this with the same arguments."""
        if self.pause:
            # Every GPU idle for the same time first: a GPU is briefly slower right after a burst (Dec 25),
            # so without this a condition inherits the state the one before it left.
            time.sleep(self.pause)
        self.barrier()
        wall = time.perf_counter()
        kind = TRAINS.get(condition)
        computes = condition in ("alone", "gather", "scatter", "copy") or (condition in ("alone1", "neighbours") and self.rank == 0)
        span = issued = None
        if condition == "neighbours":
            if self.rank > 0 and self.others is not None:
                issued = self.train(kind, count, self.others)
        elif kind:
            issued = self.train(kind, count)
        marks = self.burst() if computes else None
        if issued:
            span = (issued[0], self.train_end(issued[1]))
        self.settle()
        out = dict(wall_ms=round((time.perf_counter() - wall) * 1e3, 4))
        if span:
            out["train_ms"] = round(self.between(*span), 4)
        if marks:
            out["burst_ms"] = round(self.between(marks[0], marks[-1]), 4)
            out["mult_ms"] = [round(self.between(a, b), 4) for a, b in zip(marks, marks[1:])]
            if span:
                # Where each multiply began and the burst ended, measured from the train's start.
                out["mult_start_ms"] = [round(self.between(span[0], m), 4) for m in marks[:-1]]
        return out


def beside(rep):
    """For each multiply of a repetition: True if it lay wholly inside the train, False if it began after the
    train had ended, None if it ran across the train's start or end."""
    if "mult_start_ms" not in rep:
        return [False] * len(rep["mult_ms"])
    return [True if s >= 0 and s + d <= rep["train_ms"] else False if s >= rep["train_ms"] else None
            for s, d in zip(rep["mult_start_ms"], rep["mult_ms"])]


def summarize(doc):
    """Per condition: every multiply position's median alone and beside the train, summed over the positions seen both ways."""
    ranks = doc["ranks"]
    drop = doc["config"]["discard"]
    count = len(doc["labels"])

    def samples(condition, want=None):
        """Each position's durations: all of them, or only those beside the train (want=True) or not (want=False)."""
        per = [[] for _ in range(count)]
        for rank in ranks:
            for rep in rank["conditions"].get(condition, [])[drop:]:
                if "mult_ms" not in rep:
                    continue
                flags = [True] * count if want is None else [f == want for f in beside(rep)]
                for i, (ms, ok) in enumerate(zip(rep["mult_ms"], flags)):
                    if ok:
                        per[i].append(ms)
        return per

    def values(condition, key, need=None):
        return [rep[key] for rank in ranks for rep in rank["conditions"].get(condition, [])[drop:] if key in rep and (need is None or need in rep)]

    base = samples("alone")
    rows = {}
    for condition in doc["config"]["conditions"]:
        row = {}
        if condition.endswith("_only"):
            train = values(condition, "train_ms")
            if train:
                row["train_ms"] = round(median(train), 3)
            rows[condition] = row
            continue
        own_train = condition in ("gather", "scatter", "copy")
        got = samples(condition, True if own_train else None)
        both = [i for i in range(count) if len(got[i]) >= 3 and len(base[i]) >= 3]
        if both:
            with_, without = sum(median(got[i]) for i in both), sum(median(base[i]) for i in both)
            ratios = sorted(median(got[i]) / median(base[i]) for i in both)
            row.update(positions=len(both), ms=round(with_, 3), alone_ms=round(without, 3), ratio=round(with_ / without, 3),
                       ratio_p10=round(ratios[len(ratios) // 10], 3), ratio_p90=round(ratios[9 * len(ratios) // 10], 3))
        if own_train:
            # The same bursts' multiplies that began after the train had ended.
            rest = samples(condition, False)
            late = [i for i in range(count) if len(rest[i]) >= 3 and len(base[i]) >= 3]
            if late:
                row.update(rest_positions=len(late), rest_ratio=round(sum(median(rest[i]) for i in late) / sum(median(base[i]) for i in late), 3))
        burst = values(condition, "burst_ms")
        if burst:
            row["burst_ms"] = round(median(burst), 3)
        train = values(condition, "train_ms", "burst_ms" if own_train else None)
        if train:
            row["train_ms"] = round(median(train), 3)
            alone = values(TRAINS[condition] + "_only", "train_ms")
            if alone and own_train:
                row["train_alone_ms"] = round(median(alone), 3)
        rows[condition] = row
    return rows


def show(doc):
    c = doc["config"]
    print(f"{c['name']}: {c['model']} at {c['tokens']} tokens, {c['world']} ranks, {len(doc['labels'])} multiplies per burst, "
          f"{c['reps'] - c['discard']} repetitions kept, trains of {doc['train']}, pause {c.get('pause_ms', 0)} ms" + (" (CPU stand-in: nothing overlaps)" if c["cpu"] else ""))
    print(f"{'condition':14}{'burst ms':>10}{'positions':>11}{'alone ms':>10}{'here ms':>10}{'ratio':>8}{'p10-p90':>14}{'train ms':>10}{'train alone':>13}{'rest':>8}")
    for name, r in summarize(doc).items():
        spread = f"{r['ratio_p10']:.2f}-{r['ratio_p90']:.2f}" if "ratio" in r else ""
        cell = lambda key, digits=2: f"{r[key]:.{digits}f}" if key in r else ""
        print(f"{name:14}{cell('burst_ms'):>10}{str(r.get('positions', '')):>11}{cell('alone_ms'):>10}{cell('ms'):>10}{cell('ratio', 3):>8}{spread:>14}"
              f"{cell('train_ms'):>10}{cell('train_alone_ms'):>13}{cell('rest_ratio', 3):>8}")


def run(args):
    import torch
    cpu = args.cpu
    if not cpu:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        torch.distributed.init_process_group("nccl")
    bench = Bench(args.model, args.tokens, args.blocks, cpu, args.pause_ms)
    rank, world = bench.rank, bench.world
    target = args.folder / f"{args.name}.json"
    if rank == 0 and target.exists():
        raise SystemExit(f"{target} exists: a measurement is never replaced")
    conditions = [c for c in CONDITIONS if world >= 3 or c not in ("alone1", "neighbours")]

    def agree(value):  # the largest value any rank has, so that every rank issues the same train
        if cpu:
            return value
        t = torch.tensor([float(value)], device=bench.device)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
        return t.item()

    # Calibration: how long the burst and one operation of each train take alone, to size the trains.
    for _ in range(3):
        for condition in ("alone", "gather_only", "scatter_only", "copy_only"):
            bench.once(condition, 4)
    burst = agree(median(bench.once("alone", 0)["burst_ms"] for _ in range(5)))
    train = {}
    for kind in ("gather", "scatter", "copy"):
        one = agree(median(bench.once(kind + "_only", 8)["train_ms"] for _ in range(5))) / 8
        train[kind] = train_length(burst, max(one, 1e-3)) if not args.train else args.train
    results = {c: [] for c in conditions}
    for _ in range(args.reps):
        for condition in conditions:
            results[condition].append(bench.once(condition, train[TRAINS[condition]] if condition in TRAINS else 0))
    mine = dict(rank=rank, conditions=results)
    if cpu:
        everyone, env = [mine], dict(torch=torch.__version__)
    else:
        gathered = [None] * world
        torch.distributed.all_gather_object(gathered, mine)
        everyone = gathered
        env = dict(torch=torch.__version__, cuda=torch.version.cuda, nccl=".".join(map(str, torch.cuda.nccl.version())),
                   gpu=torch.cuda.get_device_name(0), pin=os.environ.get("TP_PIN", ""),
                   nccl_env={k: v for k, v in os.environ.items() if k.startswith("NCCL_")})
    if rank == 0:
        doc = dict(config=dict(name=args.name, model=args.model, tokens=args.tokens, blocks=args.blocks, reps=args.reps,
                               discard=args.discard, world=world, cpu=cpu, conditions=conditions, pause_ms=args.pause_ms,
                               block_parameters=block_parameters(args.model)),
                   env=env, labels=bench.labels, train=train, ranks=everyone)
        args.folder.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc))
        tmp.replace(target)
        show(doc)
        if not cpu and world > 1:
            # The whole point is multiplies that ran beside a collective. If there are none, say so loudly.
            table = summarize(doc)
            if any("ratio" not in table[c] for c in ("gather", "scatter")):
                print("NO MULTIPLY RAN WHOLLY BESIDE A COLLECTIVE: the trains do not overlap the burst", file=sys.stderr)
                return 3
    if not cpu:
        torch.distributed.destroy_process_group()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--summarize", type=Path, help="print the table of a finished file and exit")
    ap.add_argument("--name")
    ap.add_argument("--folder", type=Path, default=Path("data/contend"))
    ap.add_argument("--model", choices=tuple(MODELS), default="1b")
    ap.add_argument("--tokens", type=int, default=4096, help="tokens per GPU: the rows of every activation")
    ap.add_argument("--blocks", type=int, default=4, help="blocks' worth of multiplies in one burst")
    ap.add_argument("--reps", type=int, default=14)
    ap.add_argument("--discard", type=int, default=2)
    ap.add_argument("--train", type=int, default=0, help="operations per train (default: sized from a calibration)")
    ap.add_argument("--pause-ms", type=int, default=0, help="idle time before every repetition, so each starts from a rested GPU")
    ap.add_argument("--cpu", action="store_true", help="one process, no GPU: checks the plumbing only")
    args = ap.parse_args(argv)
    if args.summarize:
        show(json.loads(args.summarize.read_text()))
        return 0
    if not args.name or not args.name.replace("-", "").replace("_", "").isalnum():
        ap.error("--name is required: letters, digits, - and _")
    if args.reps - args.discard < 3:
        ap.error("keep at least three repetitions")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
