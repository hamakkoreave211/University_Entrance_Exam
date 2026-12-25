"""Record diagnostic context if a synthetic emulator launch/recognition fails.
Never use on a personal device; dump only the disposable emulator app.
"""
import pathlib,subprocess,json,sys
assert subprocess.check_output(['adb','shell','getprop','ro.kernel.qemu'],text=True).strip()=='1'
out=pathlib.Path(sys.argv[1]);out.mkdir(exist_ok=True)
for name,args in [('crash',['logcat','-d','-b','crash','-t','500']),('activity',['shell','dumpsys','activity','activities']),('webview',['shell','dumpsys','webviewupdate']),('process',['shell','pidof','-s','jp.nekoasuka.universityexam']),('sockets',['shell','cat','/proc/net/unix'])]:
 try:
  r=subprocess.run(['adb',*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=20)
  data=r.stdout
  if name=='activity':data='\n'.join(l for l in data.splitlines() if 'jp.nekoasuka.universityexam' in l or 'mResumedActivity' in l)
  if name=='sockets':data='\n'.join(l for l in data.splitlines() if 'webview_devtools' in l)
  (out/(name+'.txt')).write_text(data[-60000:])
 except Exception as e:(out/(name+'.txt')).write_text(str(e))
