"""Independent monitoring/Nsight entry point; production training code is unchanged."""
import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import csv
from datetime import datetime, timezone
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from unittest.mock import patch

ROOT = Path(__file__).absolute().parent
METRICS = ['gpu_util_pct', 'gpu_memory_mib', 'gpu_memory_peak_mib', 'gpu_temperature_c',
           'gpu_power_w', 'cpu_util_pct', 'step_ms', 'forward_ms', 'backward_ms',
           'optimizer_ms', 'data_load_ms', 'samples_per_sec']
HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def table(path, rows, fields=None):
    if not rows and not fields:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(value):
    try:
        return float(value.strip())
    except ValueError:
        return None


class Resources:
    """System-wide CPU and selected physical GPU; NOT process-only memory."""
    def __init__(self, output, interval, gpu):
        import psutil
        self.psutil, self.output, self.interval, self.gpu = psutil, output, interval, gpu
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.query_lock = threading.Lock()
        self.rows, self.latest, self.errors = [], {}, []
        self.peak = None

    def sample(self):
        with self.query_lock:
            self._sample()

    def _sample(self):
        t = time.perf_counter_ns()
        row = dict(perf_ns=t, utc=datetime.now(timezone.utc).isoformat(),
                   gpu_util_pct=None, gpu_memory_mib=None, gpu_memory_peak_mib=self.peak,
                   gpu_temperature_c=None, gpu_power_w=None,
                   cpu_util_pct=self.psutil.cpu_percent(interval=None), error='')
        try:
            result = subprocess.run(['nvidia-smi', '-i', str(self.gpu),
                '--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw',
                '--format=csv,noheader,nounits'], capture_output=True, text=True,
                timeout=5, creationflags=HIDDEN)
            if result.returncode:
                raise RuntimeError(result.stderr.strip())
            values = next(csv.reader(result.stdout.splitlines()))
            if len(values) != 4:
                raise ValueError('Unexpected nvidia-smi output')
            for key, value in zip(('gpu_util_pct', 'gpu_memory_mib', 'gpu_temperature_c', 'gpu_power_w'), values):
                row[key] = number(value)
            used = row['gpu_memory_mib']
            if used is not None:
                self.peak = max(self.peak or 0, used)
            row['gpu_memory_peak_mib'] = self.peak
        except Exception as exc:
            row['error'] = str(exc)
            self.errors.append(str(exc))
        row['query_ms'] = (time.perf_counter_ns()-t)/1e6
        with self.lock:
            self.latest = row
            self.rows.append(row)

    def start(self):
        self.psutil.cpu_percent(interval=None)
        self.sample()
        def loop():
            while not self.stop.wait(self.interval):
                self.sample()
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=7)
        table(self.output/'resources.csv', self.rows)


class Recorder:
    def __init__(self, args, cp, resources):
        self.args, self.cp, self.resources = args, cp, resources
        self.output = Path(args.output)
        self.steps, self.sources, self.stack = [], {}, []
        self.current, self.active, self.epoch, self.index = None, False, 0, 0
        self.origin = time.perf_counter_ns()
        self.events = (self.output/'host_events.jsonl').open('w', encoding='utf-8')

    def source(self, fn):
        fn = inspect.unwrap(fn)
        key = f'{fn.__module__}.{fn.__qualname__}'
        if key in self.sources:
            return key
        file = inspect.getsourcefile(fn)
        if file is None:
            return ''
        line = inspect.getsourcelines(fn)[1]
        if key not in self.sources:
            self.sources[key] = dict(file=str(Path(file).absolute()), line=line,
                sha256=hashlib.sha256(Path(file).read_bytes()).hexdigest())
        return key

    def push(self, label):
        self.cp.cuda.nvtx.RangePush(label)
        self.stack.append((label, time.perf_counter_ns()))

    def pop(self):
        label, start = self.stack.pop()
        end = time.perf_counter_ns()
        self.cp.cuda.nvtx.RangePop()
        self.events.write(json.dumps(dict(name=label, start_ns=start, end_ns=end,
            epoch=self.epoch, step=self.index, tid=threading.get_ident()))+'\n')

    @contextmanager
    def phase(self, name):
        if not self.active:
            yield
            return
        if self.args.mode == 'monitor':
            self.cp.cuda.get_current_stream().synchronize()
        start = time.perf_counter_ns()
        self.push('phase:'+name)
        try:
            yield
        finally:
            if self.args.mode == 'monitor':
                self.cp.cuda.get_current_stream().synchronize()
            self.pop()
            if self.current is not None:
                self.current[name+'_ms'] += (time.perf_counter_ns()-start)/1e6

    def finish_step(self):
        if self.current is None:
            return
        self.cp.cuda.get_current_stream().synchronize()
        now = time.perf_counter_ns()
        if self.index == self.args.warmup + 1:
            self.pop()  # ncu_target
        self.pop()  # training-loop source
        self.pop()  # step
        row = self.current
        row['step_ms'] = (now-row.pop('_start'))/1e6
        row['samples_per_sec'] = row['batch_samples']/(row['step_ms']/1000)
        row['other_ms'] = row['step_ms'] - sum(row[k] for k in
            ('forward_ms', 'backward_ms', 'optimizer_ms', 'data_load_ms'))
        with self.resources.lock:
            sample = dict(self.resources.latest)
        row.update({k: sample.get(k) for k in METRICS[:6]})
        row['resource_age_ms'] = (now-sample['perf_ns'])/1e6 if sample else None
        self.steps.append(row)
        with (self.output/'metrics.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row)+'\n')
        self.current = None

    def next_batch(self, original, loader):
        if not self.active:
            return original(loader)
        self.finish_step()
        self.index += 1
        self.current = dict(epoch=self.epoch, step=self.index, warmup=self.index <= self.args.warmup,
            _start=time.perf_counter_ns(), forward_ms=0., backward_ms=0., optimizer_ms=0., data_load_ms=0.)
        self.push(f'step:{self.epoch}:{self.index}')
        self.push('src:'+self.train_source)
        if self.index == self.args.warmup+1:
            self.push('ncu_target')
        try:
            with self.phase('data_load'):
                batch = original(loader)
            self.current['batch_samples'] = batch[0].data.shape[0]
            return batch
        except BaseException:
            if self.index == self.args.warmup+1:
                self.pop()
            self.pop()
            self.pop()
            self.current = None
            raise

    def close(self):
        self.events.close()
        table(self.output/'metrics.csv', self.steps)
        dump(self.output/'sources.json', self.sources)
        measured = [r for r in self.steps if not r['warmup']]
        summary = {k: sum(r[k] for r in measured if r.get(k) is not None) /
                   sum(r.get(k) is not None for r in measured)
                   if any(r.get(k) is not None for r in measured) else None for k in METRICS}
        if measured:
            summary['samples_per_sec'] = sum(r['batch_samples'] for r in measured) / (sum(r['step_ms'] for r in measured)/1000)
        summary.update(measured_steps=len(measured), total_steps=len(self.steps), mode=self.args.mode,
            timing='synchronized wall time' if self.args.mode == 'monitor' else 'host phase time; step-end synchronized',
            memory_scope='sampled device-wide peak, not exact allocation peak',
            resources_errors=self.resources.errors)
        peaks = [r['gpu_memory_peak_mib'] for r in measured if r.get('gpu_memory_peak_mib') is not None]
        summary['gpu_memory_peak_mib'] = max(peaks) if peaks else None
        dump(self.output/'summary.json', summary)


def worker(args):
    # CuPy 12 on Windows can invoke nvcc for CUB reductions with an incompatible
    # host compiler under profiler injection. Use NVRTC reductions in ALL modes.
    os.environ['CUPY_ACCELERATORS'] = ''
    import cupy as cp
    import train_driving as train
    from mytorch import function as functions
    from mytorch.modules import Module
    from mytorch.tensor import Tensor
    cp.cuda.Device(args.gpu).use()
    resources = Resources(Path(args.output), args.interval, args.gpu)
    rec = Recorder(args, cp, resources)
    resources.start()
    original_epoch = train.train_epoch
    rec.train_source = rec.source(original_epoch)
    original_next = train.Dataloader.__next__
    original_call = Module.__call__
    # Decorators preserve actual function names; all replacements are scoped to this process.
    def traced(fn):
        key = rec.source(fn)
        @functools.wraps(fn)
        def wrapped(*a, **kw):
            if not rec.active or args.mode == 'monitor':
                return fn(*a, **kw)
            rec.push('src:'+key)
            try:
                return fn(*a, **kw)
            finally:
                rec.pop()
        return wrapped

    def epoch(model, optimizer, loader, xp, config):
        resources.sample()  # fresh device sample after model allocation, outside step timing
        rec.epoch += 1
        rec.index, rec.active = 0, True
        forward, backward = model.forward, Tensor.backward
        def forward_phase(*a, **kw):
            with rec.phase('forward'):
                return traced_forward(*a, **kw)
        traced_forward = traced(forward)
        def backward_phase(*a, **kw):
            with rec.phase('backward'):
                return traced_backward(*a, **kw)
        traced_backward = traced(backward)
        def timed_opt(fn):
            traced_fn = traced(fn)
            def wrapped(*a, **kw):
                with rec.phase('optimizer'):
                    return traced_fn(*a, **kw)
            return wrapped
        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(model, 'forward', forward_phase))
                stack.enter_context(patch.object(Tensor, 'backward', backward_phase))
                stack.enter_context(patch.object(optimizer, 'step', timed_opt(optimizer.step)))
                stack.enter_context(patch.object(optimizer, 'zero_grad', timed_opt(optimizer.zero_grad)))
                return original_epoch(model, optimizer, loader, xp, config)
        finally:
            rec.finish_step()
            rec.active = False

    def module_call(module, *a, **kw):
        if not rec.active or args.mode == 'monitor':
            return original_call(module, *a, **kw)
        key = rec.source(module.forward)
        rec.push('src:'+key)
        try:
            return original_call(module, *a, **kw)
        finally:
            rec.pop()
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(train, 'train_epoch', epoch))
            stack.enter_context(patch.object(train.Dataloader, '__next__', lambda s: rec.next_batch(original_next, s)))
            stack.enter_context(patch.object(Module, '__call__', module_call))
            seen = set()
            for cls in vars(functions).values():
                if inspect.isclass(cls) and issubclass(cls, functions.Function) and cls not in seen:
                    seen.add(cls)
                    for method in ('forward', 'backward'):
                        if method in cls.__dict__:
                            stack.enter_context(patch.object(cls, method, traced(getattr(cls, method))))
            train.main(['--data-root', args.data_root, '--output', str(Path(args.output)/'training'),
                '--epochs', str(args.epochs), '--batch-size', str(args.batch_size), '--seed', str(args.seed),
                '--backend', args.backend, '--gemm-backend', args.gemm_backend,
                '--max-train-steps', str(args.steps), '--max-val-steps', str(args.val_steps)])
    finally:
        resources.close()
        rec.close()


def find_tool(name, override=None):
    if override:
        return override
    found = shutil.which(name)
    if found and (os.name != 'nt' or Path(found).suffix.lower() == '.exe'):
        return found
    vendor = Path(os.environ.get('ProgramFiles', 'C:/Program Files'))/'NVIDIA Corporation'
    pattern = 'Nsight Systems */target-windows-x64/nsys.exe' if name == 'nsys' else 'Nsight Compute */target/windows-desktop-win7-x64/ncu.exe'
    candidates = sorted(vendor.glob(pattern), reverse=True)
    if not candidates:
        raise FileNotFoundError(f'{name} not found; pass --{name} PATH')
    return str(candidates[0])


def command(args, logfile):
    print('RUN:', subprocess.list2cmdline(list(map(str, args))), flush=True)
    with logfile.open('w', encoding='utf-8') as log:
        result = subprocess.run(list(map(str, args)), stdout=log, stderr=subprocess.STDOUT,
                                creationflags=HIDDEN, cwd=str(ROOT))
    if result.returncode:
        raise RuntimeError(f'Command exited {result.returncode}: see {logfile}')


def export_systems(database, output):
    """Correlate kernels -> unique CUDA API -> innermost source NVTX on same thread."""
    db = sqlite3.connect(str(database))
    db.row_factory = sqlite3.Row
    try:
        names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        strings = dict(db.execute('SELECT id,value FROM StringIds')) if 'StringIds' in names else {}
        sources = json.loads((output/'sources.json').read_text(encoding='utf-8'))
        ranges, by_thread = [], defaultdict(list)
        if 'NVTX_EVENTS' not in names:
            raise ValueError('No NVTX_EVENTS in Systems capture')
        for event in db.execute('SELECT * FROM NVTX_EVENTS WHERE end IS NOT NULL'):
            e = dict(event)
            label = e.get('text') or strings.get(e.get('textId'), '')
            if not label.startswith(('src:', 'phase:', 'step:')):
                continue
            source = sources.get(label[4:], {}) if label.startswith('src:') else {}
            row = dict(label=label, start_ns=e['start'], end_ns=e['end'],
                       duration_ms=(e['end']-e['start'])/1e6, global_tid=e.get('globalTid'),
                       file=source.get('file', ''), line=source.get('line', ''))
            ranges.append(row)
            by_thread[e.get('globalTid')].append(row)
        table(output/'nsys_ranges.csv', ranges)
        apis = defaultdict(list)
        for kind in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER'):
            if kind in names:
                for row in db.execute('SELECT * FROM '+kind):
                    apis[row['correlationId']].append(dict(row))
        # Sweep intervals once per thread, rather than scan every NVTX range
        # for every kernel (full epochs can contain hundreds of thousands).
        thread_apis, contexts = defaultdict(list), {}
        for correlation, candidates in apis.items():
            if len(candidates) == 1:
                api = candidates[0]
                thread_apis[api['globalTid']].append((correlation, api))
        for tid, calls in thread_apis.items():
            intervals = sorted(by_thread[tid], key=lambda r:r['start_ns'])
            position, active = 0, []
            for correlation, api in sorted(calls, key=lambda pair:pair[1]['start']):
                stamp = api['start']
                while position < len(intervals) and intervals[position]['start_ns'] <= stamp:
                    active.append(intervals[position])
                    position += 1
                active = [r for r in active if r['end_ns'] >= stamp]
                contexts[correlation] = list(active)
        kernels = []
        if 'CUPTI_ACTIVITY_KIND_KERNEL' in names:
            for row in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL'):
                k = dict(row)
                candidates = apis[k['correlationId']]
                # Avoid guessing across processes or runtime/driver ambiguity.
                if len(candidates) != 1:
                    continue
                enclosing = contexts.get(k['correlationId'], [])
                src = sorted((r for r in enclosing if r['file']), key=lambda r:r['duration_ms'])
                steps = [r['label'] for r in enclosing if r['label'].startswith('step:')]
                if not steps:
                    continue
                kernels.append(dict(kernel=strings.get(k.get('demangledName'), str(k.get('shortName', ''))),
                    start_ns=k['start'], end_ns=k['end'], gpu_ms=(k['end']-k['start'])/1e6,
                    step=steps[0], file=src[0]['file'] if src else '', line=src[0]['line'] if src else '',
                    source=src[0]['label'] if src else '', correlation_id=k['correlationId']))
        table(output/'kernel_sources.csv', kernels)
        totals = defaultdict(lambda:[0, 0.0])
        for row in kernels:
            key = row['source'], row['file'], row['line']
            totals[key][0] += 1
            totals[key][1] += row['gpu_ms']
        table(output/'source_hotspots.csv', [dict(source=k[0], file=k[1], line=k[2], kernels=v[0], gpu_ms=v[1])
            for k,v in sorted(totals.items(), key=lambda item:-item[1][1])])
        dump(output/'nsys_export_summary.json', dict(nvtx_ranges=len(ranges), mapped_kernels=len(kernels),
            note='Kernel sums may overlap across streams. Unmatched/ambiguous API correlations are excluded. Source is Python launch context, not CUDA instruction source.'))
        if not ranges or not kernels:
            raise ValueError('Systems capture has no matched training ranges/kernels')
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['monitor','systems','compute','all'], default='monitor')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--output', default=None)
    parser.add_argument('--data-root', default=str(ROOT/'data'))
    parser.add_argument('--backend', choices=['cupy','cuda'], default='cuda')
    parser.add_argument('--gemm-backend', default='cupy', choices=['cupy','naive','tiled16','shared16','tiled32','shared32'])
    for name, default in [('steps',20),('val-steps',2),('warmup',3),('epochs',1),('batch-size',2),('gpu',0),('seed',2026),('launch-count',8)]:
        parser.add_argument('--'+name, type=int, default=default)
    parser.add_argument('--interval', type=float, default=1.)
    parser.add_argument('--kernel', help='Optional Nsight Compute kernel-name regex (without regex: prefix)')
    parser.add_argument('--nsys')
    parser.add_argument('--ncu')
    args = parser.parse_args()
    if min(args.steps,args.val_steps,args.warmup,args.gpu,args.seed) < 0 or min(args.epochs,args.batch_size,args.launch_count)<=0 or args.interval<0.2:
        parser.error('Invalid counts or interval (minimum 0.2 s)')
    if args.steps and args.steps <= args.warmup:
        parser.error('steps must exceed warmup (or be 0 for full epoch)')
    if args.worker:
        worker(args)
        return
    output = Path(args.output or ROOT/'output'/'profiling'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).absolute()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output must be empty: {output}')
    output.mkdir(parents=True, exist_ok=True)
    dump(output/'request.json', vars(args))
    statuses = {}
    for mode in (['monitor','systems','compute'] if args.mode=='all' else [args.mode]):
        dest = output/mode
        dest.mkdir()
        child = [sys.executable, str(Path(__file__).absolute()), '--worker', '--mode', mode, '--output', str(dest), '--data-root', str(Path(args.data_root).absolute()), '--backend', args.backend, '--gemm-backend', args.gemm_backend]
        for key in ['steps','val_steps','warmup','epochs','batch_size','gpu','seed','interval']:
            child.extend(['--'+key.replace('_','-'), str(getattr(args,key))])
        try:
            if mode == 'monitor':
                command(child, dest/'run.log')
            elif mode == 'systems':
                tool = find_tool('nsys', args.nsys)
                command([tool,'profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',
                         '--output',str(dest/'timeline')]+child, dest/'run.log')
                command([tool,'export','--type=sqlite','--output',str(dest/'timeline.sqlite'),str(dest/'timeline.nsys-rep')], dest/'export.log')
                export_systems(dest/'timeline.sqlite', dest)
            else:
                tool = find_tool('ncu', args.ncu)
                options = [tool,'--nvtx','--nvtx-include','ncu_target/','--launch-count',str(args.launch_count),
                    '--section','SpeedOfLight','--section','MemoryWorkloadAnalysis','--section','SchedulerStats',
                    '--export',str(dest/'kernels')]
                if args.kernel:
                    options += ['--kernel-name','regex:'+args.kernel]
                command(options+child, dest/'run.log')
                command([tool,'--import',str(dest/'kernels.ncu-rep'),'--page','details','--csv'], dest/'ncu_metrics.csv')
                with (dest/'ncu_metrics.csv').open(encoding='utf-8-sig') as f:
                    rows = list(csv.DictReader(f))
                if not rows or 'Metric Name' not in rows[0]:
                    raise ValueError('No Compute metric rows; inspect run.log (permissions/filter)')
                selected = [r for r in rows if r.get('Metric Name') in
                    ('DRAM Throughput','Memory Throughput','Compute (SM) Throughput','Issued Warp Per Scheduler','Issue Slots Busy','Achieved Occupancy','Duration')]
                table(dest/'ncu_summary.csv', selected)
            statuses[mode] = {'status':'ok'}
        except Exception as exc:
            statuses[mode] = {'status':'failed','error':str(exc)}
            print(mode, 'FAILED:', exc, flush=True)
        dump(output/'status.json', statuses)
        print(mode, statuses[mode]['status'], flush=True)
    print('Reports:', output, flush=True)
    if any(s['status'] != 'ok' for s in statuses.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
