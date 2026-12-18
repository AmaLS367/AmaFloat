        // Testing only. Use the production batched-prefill dequantizer, then
        // stream the text GEMV matrices to disk, one matrix at a time.
        if let Some(path) = std::env::var_os("CX_DENSE") {
            use std::io::Write;
            let dump=m.load_function("pf_dequant")?;
            let mut out=std::io::BufWriter::new(std::fs::File::create(path)?);
            let mut bytes=0; let mut total=0; let mut side=0;
            for l in &self.layers {
                let (a,b,_)=l.mixer.mats();
                for mat in [a,b,&l.w_gate_up,&l.w_down] {
                    let Mat::Hz(h)=mat else { anyhow::bail!("need HZ") };
                    let ptr=mat.ptr(s); let k=h.k as i32; let split=h.split as i32;
                    let mut raw=s.alloc_zeros::<u16>(h.n*h.k)?;
                    unsafe {s.launch_builder(&dump).arg(&ptr).arg(&k).arg(&split).arg(&mut raw).launch(LaunchConfig {
                        grid_dim:((h.slices*128).div_ceil(256) as u32,1,1),block_dim:(256,1,1),shared_mem_bytes:0,
                    })?;}
                    out.write_all(bytemuck::cast_slice(&s.clone_dtoh(&raw)?))?;
                    bytes+=mat.bytes();total+=h.n*h.k;side+=h._lut.len()*2-1024;
                }
            }
            out.flush()?;
            eprintln!("dense words={total} VRAM={bytes} incl translations={side}");
        }
