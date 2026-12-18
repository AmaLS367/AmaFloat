from pathlib import Path
def change(file,a,b):
 p=Path(file);s=p.read_text()
 assert s.count(a)==1,(file,a)
 p.write_text(s.replace(a,b))
change('pack.py',"'gpu','scaler','scalerc','phase'","'gpu','scaler','scalerc','tuned','phase'")
change('pack.py',"'gpu','scaler','scalerc','rows'","'gpu','scaler','scalerc','tuned','rows'")
change('channels.py',"flags={'scaler':1","flags={'tuned':1,'scaler':1")
change('channels.py',"if kind in ('scaler','scalerc'): scales=np.load('work/scale.npz')","if kind in ('scaler','scalerc','tuned'): scales=np.load('work/tuned.npz' if kind=='tuned' else 'work/scale.npz')")
change('channels.py',"if kind in ('scaler','scalerc'):\n                r=scales[f'r{idx}' if kind=='scaler' else f'a{idx}']","if kind in ('scaler','scalerc','tuned'):\n                r=scales[f'r{idx}' if kind!='scalerc' else f'a{idx}']")
change('channels.py',"""                assert np.max(abs(r))<=768 and np.max(abs(c))<=512
                assert ((r%128)==0).all() and ((c%128)==0).all()""","""                if kind!='tuned':
                    assert np.max(abs(r))<=768 and np.max(abs(c))<=512
                    assert ((r%128)==0).all() and ((c%128)==0).all()""")
change('archive.sh','|scaler|scalerc)','|scaler|scalerc|tuned)')
change('gpu.py',"""    method=style[-1] if style[-1] in 'npqjxl' else ''
    variant=style.removesuffix(method)""","""    direct=style.endswith('d')
    kernel=style.removesuffix('d')
    method=kernel[-1] if kernel[-1] in 'npqjxl' else ''
    variant=kernel.removesuffix(method)""")
change('gpu.py','''    if method:
        updated=lean(Path(src).read_text(),method)
        src='work/'+style+'.cu'
        Path(src).write_text(updated)''','''    if method or direct:
        updated=Path(src).read_text()
        if method: updated=lean(updated,method)
        if direct:
            start=updated.index(', a = max(g / HZ_EVERY * HZ_EVERY, g0);')
            end=updated.index('    unsigned hi = word(0)',start)
            updated=updated[:start]+';\\n'+Path('direct.cuh').read_text()+updated[end:]
        src='work/'+style+'.cu'
        Path(src).write_text(updated)''')
change('gpu.py','''    if not audit:
        sp.run(['ptxas',''','''    ptx=Path(path+'.ptx')
    ptx.write_text(f'// CX-v1 {variant} {int(direct)}\\n'+ptx.read_text())
    if not audit:
        sp.run(['ptxas',''')
