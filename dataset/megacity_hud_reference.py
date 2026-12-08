"""Measure a native Megacity HUD after the engine has received a different window size."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import megacity_replay as mc

def run(a, out):
    def shell(command):
        return mc.adb(a.serial, 'shell', command)
    def root(command):
        return shell('su -c ' + shlex.quote(command))
    def wait_for(test, timeout):
        deadline = time.monotonic()+timeout
        while time.monotonic()<deadline:
            value=test()
            if value: return value
            time.sleep(.5)
        raise TimeoutError('capture timed out')
    base = '/data/data/' + mc.PACKAGE + '/files/ui_ref_' + str(time.time_ns())
    control = str(out/'control')
    original = shell('wm size')
    override = re.search(r'Override size: (\d+x\d+)', original)
    original_setting = override.group(1) if override else 'reset'
    dims = tuple(map(int,(override or re.search(r'Physical size: (\d+x\d+)',original)).group(1).split('x')))
    props = {'framedump':'1','framedump_dir':base,'framedump_go':'','framedump_n':'5','framedump_slots':'4',
             'framedump_replay':mc.SIG,'framedump_forward_tone':'1','framedump_replay_atts':'',
             'framedump_replay_heights':str(a.height),'framedump_replay_ref':'0','framedump_replay_burst':'0',
             'framedump_replay_beauty':'0','framedump_att':''}
    props={'debug.knobs.'+k:v for k,v in props.items()}
    saved={k:shell('getprop '+k) for k in props}
    def apply(values):
        shell(' && '.join(f'setprop {k} {shlex.quote(v)}' for k,v in values.items()))
    report={'requested':[a.width,a.height],'original_wm':original,'attempts':[]}
    process=None
    changed=False
    def sample(label, collect=True):
        folder=base+'/'+label
        shell('setprop debug.knobs.framedump_go '+label)
        wait_for(lambda: root('test -f '+folder+'/summary.json && echo yes || true'),55)
        session=json.loads(root('cat '+folder+'/session.json'))
        size=session['w'],session['h']
        print(label,'actual native swapchain',size, flush=True)
        if collect:
            local=out/label
            local.mkdir()
            files=root('ls '+folder).split()
            names=['session.json','index.csv','summary.json']
            if 'replay.json' in files:
                names+=['replay.json']
                manifest=json.loads(root('cat '+folder+'/replay.json'))
                fid=manifest['frame']
                names += [n for n in manifest['files'] if n.endswith('_%dx%d.raw'%size)]
            else:
                fid=None
            rows=list(csv.DictReader(io.StringIO(root('cat '+folder+'/index.csv'))))
            presents=[r for r in rows if r['file'] in files and r['file'].endswith('.raw')]
            row=next((r for r in presents if int(r['frame'])==fid),presents[0])
            names.append(row['file'])
            mc.pull_frame(a.serial,folder,local,names)
            (local/row['file']).rename(local/'present.rgba8')
            record={'label':label,'native_size':size,'present_frame':int(row['frame']),'replay_frame':fid}
            report['attempts'].append(record)
            if fid==int(row['frame']):
                ui=local/f'f{fid:010d}_replay_u_a1_{size[0]}x{size[1]}.raw'
                if ui.exists(): record['native_hud_equals_present']=ui.read_bytes()==(local/'present.rgba8').read_bytes()
        root('rm -rf '+shlex.quote(folder))
        return size
    try:
        apply(props)
        with (out/'control.log').open('w') as log:
            process=subprocess.Popen([mc.replay.PF,'gray-layer','session','--package',mc.PACKAGE,'--so',a.so,
                '--serial',a.serial,'--mode','probe','--keep-prop','--out',control,'--max-seconds','520'],
                stdout=log,stderr=subprocess.STDOUT,env=mc.replay.ab.SESSION_ENV,pass_fds=mc.replay.lock_fds())
        wait_for(lambda:mc.replay.ab.pf_json(mc.replay.PF,'gray-layer','session-status','--out',control,'--json')[1].get('phase')=='ready',105)
        mc.enter_flight(a.serial,json.loads(Path(a.references).read_text()),out)
        actual=sample('initial',False)
        logical=(max(dims),min(dims))
        seen=set()
        for i in range(5):
            logical=tuple(round(l*t/v) for l,t,v in zip(logical,(a.width,a.height),actual))
            if logical in seen: break
            seen.add(logical)
            setting=logical[::-1] if dims[0]<dims[1] else logical
            changed=True
            shell('wm size %dx%d'%setting)
            time.sleep(6)
            actual=sample('reference_'+str(i))
            report['attempts'][-1]['wm_size']=setting
            if actual==(a.width,a.height): break
            if max(logical)>5000: break
        report['exact']=actual==(a.width,a.height)
    finally:
        try:
            if changed: shell('wm size '+original_setting)
            report['restored_wm']=shell('wm size')==original
        finally:
            if process and process.poll() is None:
                process.send_signal(signal.SIGINT)
                process.wait(timeout=125)
            root('rm -rf '+shlex.quote(base))
            apply(saved)
            receipt=Path(control)/'session-control.json'
            report['restored']=report.get('restored_wm') and all(shell('getprop '+k)==v for k,v in saved.items()) and receipt.exists() and json.loads(receipt.read_text())['recovery']['status']=='reported_complete'
            (out/'reference.json').write_text(json.dumps(report,indent=2))
            print(json.dumps(report),flush=True)
    return 0 if report['exact'] and report['restored'] else 1

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('serial')
    p.add_argument('--references',required=True)
    p.add_argument('--so',required=True)
    p.add_argument('--width',type=int,required=True)
    p.add_argument('--height',type=int,required=True)
    a=p.parse_args()
    if not mc.replay.lock_fds():
        os.execv(mc.replay.PF,[mc.replay.PF,'lease','--serial',a.serial,'--',sys.executable,'-I',str(Path(__file__).resolve()),*sys.argv[1:]])
    def stop(sig,frame):
        signal.signal(sig,signal.SIG_IGN)
        raise RuntimeError('interrupted')
    for sig in (signal.SIGINT,signal.SIGTERM): signal.signal(sig,stop)
    out=Path(os.environ['PF_JOB_OUT'])/'hud-reference'
    out.mkdir()
    sys.exit(run(a,out))
