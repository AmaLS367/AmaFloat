from pathlib import Path
p=Path('instrument.py');s=p.read_text()
a=s.index("s=replace(s,'let from_bf16")
b=s.index("s=replace(s,'let max_in",a)
s=s[:a]+"""s=replace(s,'let from_bf16 = |v: Vec<u16>,',Path('layout.rs').read_text()+'        let from_bf16 = |v: Vec<u16>,')
s=replace(s,'let every = if rows { HZ_EVERY } else { 0 };','let every = if rows && !direct { HZ_EVERY } else { 0 };')
s=replace(s,'let goff = if rows { Some(stream.clone_htod(&go)?) } else { None };\\n            let desc =',
          'let goff = if rows && !direct { Some(stream.clone_htod(&go)?) } else { None };\\n            let desc =')
s=replace(s,'let sp = split_slices(n, kd, nw, split);','let sp = split_slices(n, kd, nw, split); ensure!(!(cx||direct)||sp==0, "CX has no split-K");')
"""+s[b:]
s=s.replace('''                        lut.extend_from_slice(&trailer);''','''                        ensure!(match style {
                            0=>trailer[..1024].iter().all(|&x| x==0),
                            2|5=>trailer[..1024].iter().all(|&x| (x&32767)==128),
                            10|11=>trailer[..1024].iter().all(|&x| x&127==0),
                            1|3|4|6|7|8|9=>true,
                            _=>false,
                        }, "incompatible embedding translation");
                        lut.extend_from_slice(&trailer);''')
s=s.replace('''                        lut.extend_from_slice(&plan[p+4..end]);''','''                        ensure!((flags,step)==match style {
                            3|8|10=>(1,8), 4|9|11=>(3,8), 5|7=>(1,1), 6=>(3,1), _=>(0,0)
                        }, "incompatible layer translation");
                        if style>=8 {
                            ensure!(plan[p+4..end].iter().all(|x| x&0x0f0f==0),"need dyadic biases");
                        }
                        lut.extend_from_slice(&plan[p+4..end]);''')
p.write_text(s)
