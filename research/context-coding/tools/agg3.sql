create or replace table r as select * from read_json_auto('res_*.jsonl', union_by_name=true, sample_size=-1);
create or replace table now_ as select model, tensor, type, numel, bpw b_now from r where kind='alphabet' and alpha='hi' and L=8;
-- absolute bits/w per option (incl. tables/ids), relative to the current codec (hi, L=8)
create or replace table opt as
  select model, tensor, 'hi L12' o, bpw from r where kind='alphabet' and alpha='hi' and L=12
  union all select model, tensor, 'exp8 L8', bpw from r where kind='alphabet' and alpha='exp8' and L=8
  union all select model, tensor, 'exp8 L12', bpw from r where kind='alphabet' and alpha='exp8' and L=12
  union all select model, tensor, 'hi L8 +blk256x16', bpw from r where kind='block' and sym='hi' and L=8 and B=256 and K=16
  union all select model, tensor, 'hi L8 +blk1024x32', bpw from r where kind='block' and sym='hi' and L=8 and B=1024 and K=32
  union all select model, tensor, 'exp8 L8 +blk256x16', bpw from r where kind='block' and sym='exp8' and L=8 and B=256 and K=16
  union all select model, tensor, 'exp8 L12 +blk512x16', bpw from r where kind='block' and sym='exp8' and L=12 and B=512 and K=16
  union all select model, tensor, 'hi L8 +col-cluster16', bpw from r where kind='cluster' and sym='hi' and unit='col' and L=8 and K=16
  union all select model, tensor, 'hi L8 +row-cluster16', bpw from r where kind='cluster' and sym='hi' and unit='row' and L=8 and K=16;
.print '== G. saving vs current codec (bits/weight; 0.16 b/w = 1 pt of ratio), by tensor type'
pivot (select n.type, o.o, round(sum((n.b_now-o.bpw)*n.numel)/sum(n.numel),3) s from now_ n join opt o using (model,tensor) group by all) on o using first(s) group by type order by type;
.print '== H. by model'
pivot (select n.model, o.o, round(sum((n.b_now-o.bpw)*n.numel)/sum(n.numel),3) s from now_ n join opt o using (model,tensor) group by all) on o using first(s) group by model order by model;
.print '== H2. all'
select o.o, round(sum((n.b_now-o.bpw)*n.numel)/sum(n.numel),4) saving_bpw, round(100*sum((n.b_now-o.bpw)*n.numel)/sum(n.numel)/16,3) ratio_pt from now_ n join opt o using (model,tensor) group by all order by 2 desc;
.print '== I. current codec: Huffman L8 vs entropy floor (hi), bits/w'
select round(sum((bpw-ent)*numel)/sum(numel),4) l8_minus_entropy from r where kind='alphabet' and alpha='hi' and L=8;
