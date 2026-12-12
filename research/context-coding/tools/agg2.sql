create or replace table r as select * from read_json_auto('res_*.jsonl', union_by_name=true, sample_size=-1);
create or replace table base as select model, tensor, sym, L, bpw b0 from r where kind='block' and K=1 and B=256;
.print '== C. block clustering: actual Huffman bits/w saved vs per-tensor table (same symbol, same L), incl. tables+ids; all models'
create or replace table blk as select r.*, b.b0 from r join base b using (model,tensor,sym,L) where kind='block';
pivot (select sym, L, B, K, round(sum((b0-bpw)*numel)/sum(numel),4) gain from blk where K>1 group by all) on K using first(gain) group by sym, L, B order by sym, L, B;
.print '== C2. same, held-out codebooks (trained on other half of the blocks)'
pivot (select sym, L, B, K, round(sum((b0-heldout)*numel)/sum(numel),4) gain from blk where K>1 group by all) on K using first(gain) group by sym, L, B order by sym, L, B;
.print '== C3. entropy-ideal gain (no table/id, ideal code lengths)'
pivot (select sym, B, K, round(sum(((select first(ideal) from blk b2 where b2.model=blk.model and b2.tensor=blk.tensor and b2.sym=blk.sym and b2.K=1 and b2.B=256 and b2.L=8)-ideal)*numel)/sum(numel),4) gain from blk where K>1 and L=8 group by all) on K using first(gain) group by sym, B order by sym, B;
.print '== D. row / column clustering gain (bits/w, actual, incl. costs)'
create or replace table cl as select r.*, b.b0 from r join base b using (model,tensor,sym,L) where kind='cluster';
pivot (select sym, unit, L, K, round(sum((b0-bpw)*numel)/sum(numel),4) gain from cl group by all) on K using first(gain) group by sym, unit, L order by all;
.print '== E. scale-derived deterministic contexts (B=256, L=12)'
create or replace table sc as select r.*, b.b0 from r join base b on b.model=r.model and b.tensor=r.tensor and b.sym=r.sym and b.L=12 where kind='scale_ctx';
pivot (select sym, feat, K, round(sum((b0-bpw)*numel)/sum(numel),4) gain from sc group by all) on K using first(gain) group by sym, feat order by all;
.print '== F. hierarchical (entropy, bits/w): block8 vs block8 x prev4 vs block8 x causal scale'
select sym, round(sum(H_block8*numel)/sum(numel),4) H_b8, round(sum(H_block8_prev4*numel)/sum(numel),4) H_b8_prev4, round(sum(H_block8_scale*numel)/sum(numel),4) H_b8_scale from r where kind='hier' group by sym;
