"""Independent read-only observer for the timed windows only."""
import json
import time
from pathlib import Path

def load(p):
    return json.loads(p.read_text())

def sample_task(p):
    proc = Path('/proc') / str(p['pid'])
    try:
        fields = (proc/'stat').read_text().rsplit(')',1)[1].split()
        if int(fields[19]) != p['start_ticks']:
            return None
        run, wait, slices = map(int, (proc/'schedstat').read_text().split())
        return [fields[0], run, wait, slices, (proc/'wchan').read_text().strip()]
    except (OSError, ValueError):
        return None

def busy(g):
    try:
        return int((Path('/sys/class/drm')/('renderD%d'%g['drm_render_minor'])/'device/gpu_busy_percent').read_text())
    except (OSError, ValueError):
        return None

for name in ['p4385off-ret1','p4385on-ret1','p4385on-gsm2','p4385off-gsm2']:
    out = Path('results')/name
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        if (out/'state.json').exists():
            phase = load(out/'state.json')['phase']
            if phase == 'benchmarking':
                break
            if phase in ['completed','cleanup','failed','evaluating']:
                raise RuntimeError((name,phase))
        time.sleep(.2)
    else:
        raise TimeoutError(name)
    topology = load(out/'settings.json')['gpu_topology']
    tasks = [p for p in load(out/'server-pids.json') if p['owned'] and p['comm'].startswith('ATOM::')]
    print(name, [p['comm'] for p in tasks], flush=True)
    with (out/'observer.jsonl').open('x') as fp:
        while load(out/'state.json')['phase']=='benchmarking':
            start=time.monotonic()
            row={'ts':time.time(),'tasks':{p['comm']:sample_task(p) for p in tasks}, 'gpu_busy':[busy(g) for g in topology]}
            row['read_ms']=round((time.monotonic()-start)*1000,3)
            print(json.dumps(row),file=fp,flush=True)
            time.sleep(max(.02, .2-(time.monotonic()-start)))
