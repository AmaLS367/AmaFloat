// Two models resident on the same GPU, sequential, alternating A/B then B/A.
// Never time loading, prefill, trace I/O or the optional verification kernel.
fn cx_compare(a: &mut Runner, b: &mut Runner, ids: &[u32], n: usize) -> Result<()> {
    let arg = |name, d| std::env::var(name).ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(d);
    let pairs = arg("CX_PAIRS", 6);
    let check = arg("CX_CHECK", 0);
    let warm = arg("CX_WARM", 128);
    fn compare_logits(a: &Runner, b: &Runner, t: usize) -> Result<()> {
        let x = a.logits()?;
        let y = b.logits()?;
        ensure!(x.len() == 248320 && y.len()==x.len(),"wrong vocab");
        let mut mismatches=0;
        for (j,(u,v)) in x.iter().zip(&y).enumerate() {
            if u.to_bits()!=v.to_bits() {
                if mismatches<8 {eprintln!("diff at step {t} row {j}: {u:?} vs {v:?}");}
                mismatches+=1;
            }
        }
        ensure!(mismatches==0,"{mismatches} differing logits at step {t}");
        Ok(())
    }
    if check != 0 {
        a.reset()?; b.reset()?;
        let tests=[123u32,124,125,176,177,178,179,180,181,182,183,184,233708,248063,248064,248069,248070,248071,248072,248073,248074,248081,248319,0];
        for (step,&id) in tests.iter().enumerate() {
            let x=a.feed(&[id])?; let y=b.feed(&[id])?;
            compare_logits(a,b,step)?;ensure!(x==y,"forced token {step}");
        }
        println!("OK forced {} inputs x 248320 logits incl. holes + moved rows",tests.len());
        a.reset()?; b.reset()?;
        let mut x=a.feed(ids)?; let mut y=b.feed(ids)?;
        for i in 0..check {
            compare_logits(a,b,i)?;
            ensure!(x==y,"trace id {i}");
            x=a.next(x)?; y=b.next(y)?;
        }
        println!("OK greedy {check} x 248320 logits, {check} IDs");
    }
    fn trial(r:&mut Runner, ids:&[u32], n:usize) -> Result<(f64,Vec<u32>)> {
        r.reset()?;
        let mut t=r.feed(ids)?;
        let mut out=Vec::with_capacity(n);
        let tic=Instant::now();
        for _ in 0..n { t=r.next(t)?; out.push(t); }
        r.sync()?;
        Ok((tic.elapsed().as_secs_f64()*1e3/n as f64,out))
    }
    if warm!=0 {
        let aa=trial(a,ids,warm)?; let bb=trial(b,ids,warm)?;
        ensure!(aa.1==bb.1,"warmup IDs");
        println!("warm {warm} each, paired timed runs {pairs} x {n} steps each");
    }
    for i in 0..pairs {
        let (aa,bb) = if i%2==0 {
            (trial(a,ids,n)?,trial(b,ids,n)?)
        } else {
            let second=trial(b,ids,n)?;
            (trial(a,ids,n)?,second)
        };
        ensure!(aa.1==bb.1,"timed IDs, pair {i}");
        println!("PAIR {i} {} {n} {:.7} {:.7} delta_ms_pct={:+.4} all_ids_match",
            if i%2==0 {"AB"} else {"BA"},aa.0,bb.0,100.*(bb.0/aa.0-1.));
    }
    Ok(())
}
