"""Patch only the disposable Rust workspace. Use the engine's existing PTX override."""
from pathlib import Path
import shutil
SRC=Path('../../crates/amafloat-engine/src')
OUT=Path('work/src/crates/amafloat-engine/src')
def replace(src,a,b):
    assert src.count(a)==1,(a,src.count(a))
    return src.replace(a,b)
def put(path,data):
    if not path.exists() or path.read_text()!=data:path.write_text(data)
s=(SRC/'fast.rs').read_text()
s=replace(s,'let from_bf16 = |v: Vec<u16>,',Path('layout.rs').read_text()+'        let from_bf16 = |v: Vec<u16>,')
s=replace(s,'let every = if rows { HZ_EVERY } else { 0 };','let every = if rows && !direct { HZ_EVERY } else { 0 };')
s=replace(s,'let goff = if rows { Some(stream.clone_htod(&go)?) } else { None };\n            let desc =',
          'let goff = if rows && !direct { Some(stream.clone_htod(&go)?) } else { None };\n            let desc =')
s=replace(s,'let sp = split_slices(n, kd, nw, split);','let sp = split_slices(n, kd, nw, split); ensure!(!(cx||direct)||sp==0, "CX has no split-K");')
s=replace(s,'let max_in = layers.iter()', '''if let Some(plan)=&cx_layers {
            ensure!(cursor.get()==plan.len(), "CX plan not exhausted");
        }
        let max_in = layers.iter()''')
s=replace(s,'(stream.clone_htod(&l.stream)?, stream.clone_htod(&meta)?, stream.clone_htod(&l.lo)?, stream.clone_htod(&l.lut_u16_rev())?, go)', '''{
                    let mut lut=l.lut_u16_rev();
                    let extra = w.get("model.language_model.cx_aux");
                    if rows && let Some(aux) = extra {
                        let trailer = aux.bf16()?;
                        ensure!(trailer.len()==1040 && n==248064 && kd==1024 && sp==0, "unsupported experiment shape");
                        ensure!(match style {
                            0=>trailer[..1024].iter().all(|&x| x==0),
                            2|5=>trailer[..1024].iter().all(|&x| (x&32767)==128),
                            10|11=>trailer[..1024].iter().all(|&x| x&127==0),
                            1|3|4|6|7|8|9=>true,
                            _=>false,
                        }, "incompatible embedding translation");
                        lut.extend_from_slice(&trailer);
                    }
                    if !rows && let Some(plan)=&cx_layers {
                        let p=cursor.get();
                        let (flags,step)=(plan[p+2] as usize,plan[p+3] as usize);
                        ensure!(plan[p] as usize==n && plan[p+1] as usize==kd && sp==0 && (1..=3).contains(&flags) && [1,8].contains(&step),"CX plan shape mismatch");
                        let count=(if flags&1!=0 {n} else {0})+(if flags&2!=0 {kd} else {0});
                        let end=p+4+count/(if step==8 {2} else {1});
                        ensure!((flags,step)==match style {
                            3|8|10=>(1,8), 4|9|11=>(3,8), 5|7=>(1,1), 6=>(3,1), _=>(0,0)
                        }, "incompatible layer translation");
                        if style>=8 {
                            ensure!(plan[p+4..end].iter().all(|x| x&0x0f0f==0),"need dyadic biases");
                        }
                        lut.extend_from_slice(&plan[p+4..end]);
                        cursor.set(end);
                    }
                    if rows {
                        eprintln!("E n={n} k={kd} slices={slices} low={} stream={} meta={} lut={} extra={} anchors={} desc=48",
                           l.lo.len(),l.stream.len()*4,meta.len()*4,1024,(lut.len()-512)*2,go.len()*2);
                    }
                    (stream.clone_htod(&l.stream)?, stream.clone_htod(&meta)?, stream.clone_htod(&l.lo)?, stream.clone_htod(&lut)?, go)
                }''')
s=replace(s,'let func = m.load_function("mega_step")?;', '''let func = m.load_function("mega_step")?;
        if let Some(path) = std::env::var_os("CX_DUMP") && let Ok(dump) = m.load_function("cx_dump") {
            use std::io::Write;
            let mut out=std::io::BufWriter::new(std::fs::File::create(path)?);
            let ptr=self.embed.ptr(s);
            // Temporary test buffer only, dropped before timing.
            let mut raw=s.alloc_zeros::<u16>(2048*1024)?;
            for r in (0..c.vocab).step_by(2048) {
                let n=(c.vocab-r).min(2048);
                let first=r as u32;
                unsafe { s.launch_builder(&dump).arg(&ptr).arg(&mut raw).arg(&first).launch(LaunchConfig {
                    grid_dim:(n as u32,1,1), block_dim:(256,1,1), shared_mem_bytes:12288,
                })?; }
                out.write_all(bytemuck::cast_slice(&s.clone_dtoh(&raw)?[..n*1024]))?;
            }
            out.flush()?;
        }
''' + Path('matrix_audit.rs').read_text()+'''        eprintln!("CX weights={} E={} regs={} local={}",self.weight_bytes(),self.embed.bytes(),
            func.get_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS)?,
            func.get_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?);''')
put(OUT/'fast.rs',s)
s=(SRC/'runtime.rs').read_text()
s=replace(s,'let alt = std::env::var("AMAF_MEGA_PTX").ok().map(std::fs::read_to_string).transpose()?;', '''let cx=w.contains_key("model.language_model.cx_aux");
                let alt = if cx {
                    anyhow::ensure!(a.hz && !a.kvz && !a.mtp && !a.no_mega,"CX builds: use --hz only");
                    Some(std::fs::read_to_string(std::env::var("CX_PTX")?)?)
                } else {
                    std::env::var("AMAF_MEGA_PTX").ok().map(std::fs::read_to_string).transpose()?
                };''')
put(OUT/'runtime.rs',s)
s=(SRC/'bin/amafloat-run.rs').read_text()
s=replace(s,'ensure!(!ids.is_empty(), "empty prompt");','''let ids = if let Ok(list) = std::env::var("CX_IDS") {
        list.split(',').map(|s| s.parse::<u32>().unwrap()).collect::<Vec<_>>()
    } else { ids };
    ensure!(!ids.is_empty(), "empty prompt");
    if let Ok(path) = std::env::var("CX_OTHER") {
        let mut b=a.engine.clone(); b.weights=vec![path.into()];
        let mut other=runtime::load(&b)?.runner;
        other.sync()?;
        println!("both resident: {}",vram_mib());
        return cx_compare(&mut r,&mut other,&ids,a.max_tokens);
    }''')
s=replace(s,'println!("load: ', 'cx_pool("load")?; println!("load: ')
s=replace(s,'println!("VRAM   : ', 'cx_pool("after_decode")?; println!("VRAM   : ')
s+='\n'+Path('compare.rs').read_text()+'\n'+Path('pool.rs').read_text()
put(OUT/'bin/amafloat-run.rs',s)
