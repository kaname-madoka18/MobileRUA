"""Stop only the owned unit and verify release twice."""

CLEANUP_SCRIPT = r'''import pathlib,json,subprocess,time,re,shutil,fcntl
p=pathlib.Path(TASK)
lock=(p.parent/'.cleanup.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
m=json.loads(p.read_text())
def show():
 r=subprocess.run(['systemctl','show',m['unit'],'-p','ActiveState','-p','LoadState','-p','Description','-p','InvocationID','-p','ControlGroup'],text=True,capture_output=True)
 return dict(l.split('=',1) for l in r.stdout.splitlines() if '=' in l)
s=show();owned=s.get('Description')==(m.get('unit_description') or ('mobilerua-sim:'+m['run_id']))
if s.get('ActiveState') in ['active','activating','deactivating']:
 if not owned or (m.get('invocation_id') and m['invocation_id']!=s.get('InvocationID')): raise RuntimeError('GPU unit identity mismatch')
 subprocess.run(['systemctl','stop',m['unit']],check=True,timeout=55)
checks=[]
for i in range(2):
 cg=pathlib.Path('/sys/fs/cgroup')/m.get('cgroup','/nonexistent').lstrip('/')
 remaining=[x for f in cg.rglob('cgroup.procs') for x in f.read_text().split()] if cg.exists() else []
 raw=subprocess.check_output(['nvidia-smi'],text=True,timeout=25)
 entries=[{'gpu':int(g),'pid':int(pid),'kind':kind,'memory_mib':int(mem)} for g,pid,kind,mem in re.findall(r'^\|\s+(\d+)\s+N/A\s+N/A\s+(\d+)\s+(C\+G|C|G)\s+.*?\s+(\d+)MiB\s*\|',raw,re.M)]
 ours=[r for r in entries if r['pid'] in m.get('observed_pids',[m.get('main_pid')])]
 used=subprocess.check_output(['nvidia-smi','-i',m['gpu_uuid'],'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=25).strip()
 checks.append({'remaining_cgroup_pids':remaining,'own_gpu_processes':ours,'total_memory_mib':int(used),'full_gpu_table':raw})
 if i==0:time.sleep(3)
released=all(not c['remaining_cgroup_pids'] and not c['own_gpu_processes'] for c in checks)
deferred=[]
aliases=[]
if released:
 for record in p.parent.glob('worker*/deferred_cleanup.json'):
  target=pathlib.Path(json.loads(record.read_text())['path']).resolve()
  target.relative_to((record.parent/'tmp').resolve())
  if target.exists():shutil.rmtree(target)
  deferred.append({'path':str(target),'removed_after_cgroup_exit':not target.exists()})
 for item in m.get('temporary_path_aliases',[]):
  alias=pathlib.Path(item['alias']);target=pathlib.Path(item['target']).resolve()
  alias.relative_to(pathlib.Path(m['workspace'])/'.simtmp')
  target.relative_to(p.parent.resolve())
  if alias.is_symlink():
   assert alias.resolve()==target,(alias,target)
   alias.unlink()
  elif alias.exists():raise RuntimeError('Owned temporary alias was replaced with a real path')
  if alias.parent.exists() and not any(alias.parent.iterdir()):alias.parent.rmdir()
  aliases.append({'alias':str(alias),'target':str(target),'removed_after_cgroup_exit':not alias.is_symlink()})
m.update(status='released' if released else 'cleanup_pending',release_checks=checks,deferred_cleanup=deferred,temporary_alias_cleanup=aliases,finished_utc=time.time())
p.write_text(json.dumps(m,indent=2)+'\n');print(json.dumps({'status':m['status'],'unit':m['unit']}))
'''


def cleanup_script(manifest):
    return CLEANUP_SCRIPT.replace("TASK", repr(str(manifest)))
