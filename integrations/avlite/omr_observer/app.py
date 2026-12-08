"""AVLite app hosting a passive OMR observer in the combined environment."""
from __future__ import annotations
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading

from avlite.c60_apps.c61_app_strategy import AppStrategy

# Import only the standard-library interchange module, never native OMR here.
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from omr.avlite import Observation,PROTOCOL,observations,to_avlite,observer_arguments,native_command


def native_packets(args):
    """Drain the native process continuously; a slow plot drops display frames.

    Terminal results and software errors are never dropped. stderr is inherited
    so it cannot fill an unread second pipe. Closing the UI terminates the owned
    child, and never an unrelated simulator process.
    """
    command=native_command(args,ROOT)
    packets=queue.Queue(maxsize=1);control=queue.SimpleQueue();stop=threading.Event()
    process=subprocess.Popen(command,stdout=subprocess.PIPE,text=True,bufsize=1,cwd=ROOT)
    def drain():
        try:
            for line in process.stdout:
                packet=json.loads(line)
                if packet.get('protocol')!=PROTOCOL:raise ValueError('Unexpected native stream protocol')
                if packet.get('type')=='observation':
                    value=Observation.from_packet(packet)
                    try:packets.put_nowait(value)
                    except queue.Full:
                        try:packets.get_nowait()
                        except queue.Empty:pass
                        try:packets.put_nowait(value)
                        except queue.Full:pass
                else:control.put(packet)
        except Exception as error:control.put(dict(type='error',error=str(error)))
        finally:stop.set()
    thread=threading.Thread(target=drain,daemon=True);thread.start()
    terminal=False
    try:
        while not stop.is_set() or not packets.empty() or not control.empty():
            while not control.empty():
                packet=control.get()
                if packet['type']=='error':raise RuntimeError(packet['error'])
                if packet['type']=='result':
                    terminal=True;print(json.dumps(packet['result'],allow_nan=False))
            try:yield packets.get(timeout=.1)
            except queue.Empty:continue
        if process.wait(timeout=5)!=0 or not terminal:raise RuntimeError('Native stream ended without a successful result record')
    finally:
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        if process.stdout:process.stdout.close()
        thread.join(timeout=2)


class OMRObserver(AppStrategy):
    cli_name='omr-observe'
    help='Replay OMR traces or observe its native engine in a separate process'

    @classmethod
    def configure_parser(cls,parser):
        observer_arguments(parser)

    def run(self,args,unknown):
        if unknown:raise ValueError(f'Unknown observer arguments: {unknown}')
        if args.check_api:
            import importlib.metadata
            value=Observation(0.,0.,0.,0.,0.,0.,0.,0.,0.)
            ego,command=to_avlite(value)
            if ego.x!=0. or command.linear!=0.:raise RuntimeError('Unexpected AVLite model conversion')
            if getattr(type(self),'__abstractmethods__',set()):raise RuntimeError('AVLite app interface has changed')
            print(json.dumps(dict(avlite=importlib.metadata.version('avlite'),numpy=importlib.metadata.version('numpy'),
                                 models='compatible',app='compatible',native_physics_executed=False)))
            return 0
        stream=observations(args.trace) if args.trace else native_packets(args)
        count=0
        try:
            if not args.headless:
                import matplotlib.pyplot as plt
                plt.ion();figure,axes=plt.subplots();axes.set(xlabel='x (m)',ylabel='y (m)',title='OMR read only observation',aspect='equal')
                driven,=axes.plot([],[],color='#24689b');planned,=axes.plot([],[],color='#bdbdbd',linestyle='--')
                x=[];y=[]
            for observation in stream:
                ego,command=to_avlite(observation);count+=1
                if args.headless:continue
                if not plt.fignum_exists(figure.number):break
                x.append(ego.x);y.append(ego.y);driven.set_data(x,y)
                planned.set_data(*zip(*observation.path_xy)) if observation.path_xy else planned.set_data([],[])
                axes.set_title(f'OMR  t={observation.time_s:.1f} s  v={command.linear:.2f} m/s  yaw rate={command.angular:.2f} rad/s')
                axes.relim();axes.autoscale_view();plt.pause(.001)
            if not count:raise ValueError('No observations received')
            if not args.headless:plt.ioff();plt.show()
        finally:
            stream.close()
        print(f'Observed {count} display frames; native physics and commands owned by OMR')
        return 0
