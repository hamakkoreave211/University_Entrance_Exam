"""Balanced process-cold boot latency check on synthetic emulator; no learner data."""
import pathlib,json,sys,time,statistics,importlib.util
root=pathlib.Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('storage',root/'tools/storage_control/upgrade-storage-controlled.py')
storage=importlib.util.module_from_spec(spec);spec.loader.exec_module(storage);d=storage.d
def main(base,new,out):
    assert d.adb('shell','getprop','ro.kernel.qemu')=='1'
    assert d.adb('shell','getprop','ro.product.cpu.abi')=='x86_64'
    rows=[]
    # ABBA repeated, alternating the initial order; each sample resets app data.
    for name,apk in [('base',base),('new',new),('new',new),('base',base),('new',new),('base',base),('base',base),('new',new)]:
        d.adb('install','-r',str(apk));d.adb('shell','pm','clear',storage.PACKAGE);d.adb('shell','am','force-stop',storage.PACKAGE)
        t=time.monotonic();p=storage.connect();ms=round((time.monotonic()-t)*1000);storage.close(p)
        d.adb('shell','am','force-stop',storage.PACKAGE)
        rows.append({'apk':name,'ready_ms':ms});print(rows[-1],flush=True)
    a=statistics.median(x['ready_ms'] for x in rows if x['apk']=='base')
    b=statistics.median(x['ready_ms'] for x in rows if x['apk']=='new')
    report={'scope':'x86_64 emulator, synthetic reset, 4 samples per APK','base_median_ms':a,'candidate_median_ms':b,'pass':b<=1.05*a,'samples':rows}
    out.write_text(json.dumps(report,indent=2));print(report);assert report['pass'],report
if __name__=='__main__':main(*map(pathlib.Path,sys.argv[1:4]))
