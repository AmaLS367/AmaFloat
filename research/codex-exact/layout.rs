        // Do not combine an incompatible GEMV, checkpoint layout and gather.
        let cx=w.contains_key("model.language_model.cx_aux");
        let cx_layers=w.get("model.language_model.cx_layers").map(|q| q.bf16()).transpose()?;
        let cx_file=std::env::var_os(if cx { "CX_PTX" } else { "AMAF_MEGA_PTX" });
        let (style,direct)=if let Some(file)=cx_file {
            use std::io::BufRead;
            let line=std::io::BufReader::new(std::fs::File::open(file)?).lines().next().context("empty PTX")??;
            let hdr=line.split_whitespace().collect::<Vec<_>>();
            ensure!(hdr.len()==4 && hdr[..2]==["//","CX-v1"],"need the PTX from gpu.py");
            ensure!(cx==(hdr[2]!="stock"),"PTX/archive mismatch");
            (if cx { hdr[2].parse::<i32>()? } else { -1 },hdr[3]=="1")
        } else {
            ensure!(!cx,"missing CX_PTX");
            (-1,false)
        };
        ensure!(cx_layers.is_some()==(style>=3),"missing/unexpected layer parameters");
        ensure!(!(cx||direct) || (hz2 && split<=1), "CX requires HZ2 with no active split");
        let cursor=std::cell::Cell::new(0usize);
