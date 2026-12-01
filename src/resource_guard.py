"""Read-only Windows WDDM guard; desktop contexts are not GPU research jobs.

Reviewed executable names are limited to apps actually observed on this host.
Unknown processes, Python peers and unreconciled permission errors fail closed.
No process is terminated, reprioritized or modified by this module.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

DESKTOP_NAMES = frozenset({
    'dwm.exe', 'explorer.exe', 'qoder.exe', 'msedge.exe', 'chrome.exe', 'firefox.exe',
    'fcbrowser.exe', 'awesun.exe', 'qianwen.exe', 'qianwen_campus.exe', 'doubao.exe',
    'cxstudy.exe', 'deepseek harness.exe', 'shellexperiencehost.exe', 'textinputhost.exe',
    'searchapp.exe', 'msedgewebview2.exe', 'lockapp.exe', 'logonui.exe', '360se.exe',
    'wechatappex.exe', 'promecefpluginhost.exe', 'startmenuexperiencehost.exe',
    '360entmsgcenter.exe',  # observed Windows message-center desktop context; never stop security apps
})
# Microsoft shell/UI processes that own a WDDM context while the session is locked or a
# credential prompt is open. Both were observed on this host: lockapp.exe is recorded in
# every accepted timing session and logonui.exe appeared during stage 6, where it aborted
# the queue although it is the same class of context. They never run compute work here;
# real interference is still detected by the GEMM probes, which are independent of this set.

MAX_WAIT_SECONDS = 120  # bounded grace for a transient shell context, then fail closed


def process_metadata():
    script = ('Get-CimInstance Win32_Process | Select-Object ProcessId,Name,CreationDate,ExecutablePath '
              '| ConvertTo-Json -Compress')
    r = subprocess.run(['powershell.exe', '-NoProfile', '-Command', script], capture_output=True,
                       encoding='utf-8', errors='replace', timeout=20, check=True)
    data = json.loads(r.stdout.lstrip('\ufeff'))
    return {int(row['ProcessId']): row for row in (data if isinstance(data, list) else [data])}


def _snapshot():
    cmd = ['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader']
    r = subprocess.run(cmd, capture_output=True, encoding='utf-8', errors='replace', timeout=15, check=True)
    metadata = process_metadata() if os.name == 'nt' else {}
    contexts, conflicts = [], []
    for line in r.stdout.splitlines():
        if not line.strip():
            continue
        tokens = line.split(',', 1)
        if len(tokens) != 2:
            raise RuntimeError(f'Unexpected GPU process response: {line!r}')
        pid, reported = int(tokens[0].strip()), tokens[1].strip()
        if pid == os.getpid():
            continue
        info = metadata.get(pid)
        if os.name == 'nt' and not info:
            conflicts.append({'pid': pid, 'reported': reported, 'reason': 'GPU context absent from OS snapshot'})
            continue
        name = str(info.get('Name', '') if info else Path(reported).name).casefold()
        record = {'pid': pid, 'reported': reported, 'name': name,
                  'created': info.get('CreationDate') if info else None,
                  'executable': info.get('ExecutablePath') if info else reported}
        contexts.append(record)
        if name not in DESKTOP_NAMES:
            conflicts.append(record)
    return contexts, conflicts


def check_compute_idle(max_wait_seconds=MAX_WAIT_SECONDS):
    deadline = time.monotonic() + max(0.0, max_wait_seconds)
    waited = 0.0
    while True:
        contexts, conflicts = _snapshot()
        if not conflicts:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError('Peer or unresolved GPU contexts; no new work authorized: '
                               + json.dumps(conflicts) + f' (waited {waited:.1f}s)')
        pause = min(5.0, deadline - time.monotonic())
        time.sleep(pause)
        waited += pause
    return {'contexts': contexts, 'shared_desktop_device': bool(contexts),
            'guard': 'windows-metadata-reviewed-desktop-v2', 'waited_seconds': round(waited, 1),
            'self_pid': os.getpid()}


if __name__ == '__main__':
    print(json.dumps(check_compute_idle(), ensure_ascii=True))
