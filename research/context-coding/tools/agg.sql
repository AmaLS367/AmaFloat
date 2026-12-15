create or replace table r as select * from read_json_auto('res_*.jsonl', union_by_name=true, sample_size=-1);
-- A. alphabets: bits/weight incl. table, weighted by tensor size (all 2D tensors analysed)
.print '== A. alphabets (bits/weight incl. table; numel-weighted)'
select model,
  round(sum(case when alpha='hi' and L=8 then bpw*numel end)/sum(case when alpha='hi' and L=8 then numel end),4) hi_L8_now,
  round(sum(case when alpha='hi' and L=12 then bpw*numel end)/sum(case when alpha='hi' and L=12 then numel end),4) hi_L12,
  round(sum(case when alpha='exp8' and L=8 then bpw*numel end)/sum(case when alpha='exp8' and L=8 then numel end),4) exp8_L8,
  round(sum(case when alpha='exp8' and L=12 then bpw*numel end)/sum(case when alpha='exp8' and L=12 then numel end),4) exp8_L12,
  round(sum(case when alpha='sign_exp9' then bpw*numel end)/sum(case when alpha='sign_exp9' then numel end),4) sexp9_L12,
  round(sum(case when alpha='hi' and L=0 then ent*numel end)/sum(case when alpha='hi' and L=0 then numel end),4) H_hi_floor,
  round(sum(case when alpha='exp8' and L=0 then ent*numel end)/sum(case when alpha='exp8' and L=0 then numel end),4) H_exp8_floor
from r where kind='alphabet' group by model order by model;
.print '== A2. entropy decomposition (bits/weight)'
select model, round(sum(H_hi*numel)/sum(numel),4) H_hi, round(sum(H_exp*numel)/sum(numel),4) H_exp,
  round(sum(H_sign_given_exp*numel)/sum(numel),4) H_s_e, round(sum(H_mant*numel)/sum(numel),4) H_m,
  round(sum(H_mant_given_exp*numel)/sum(numel),4) H_m_e, round(sum(H_mtop2_given_exp*numel)/sum(numel),4) H_mtop2_e,
  round(sum(H_lo_given_hi*numel)/sum(numel),4) H_lo_hi, round(sum(H_u16*numel)/sum(numel),4) H_u16_order0
from r where kind='entropy' group by model order by model;
-- B. per-symbol contexts: entropy gain vs order-0 (bits/weight; negative = saving), no table/ID costs
.print '== B. symbol-level contexts, entropy delta vs order-0 (hi byte)'
select model,
  round(sum((H_prev-H0)*numel)/sum(numel),4) d_prev1, round(sum((H_prev2-H0)*numel)/sum(numel),4) d_prev2_full,
  round(sum((H_prev_q4-H0)*numel)/sum(numel),4) d_prev_q4
from r where kind='ctx_prev' and sym='hi' group by model order by model;
select r1.model, round(sum((r1.H - r2.H0)*r1.numel)/sum(r1.numel),4) d_scale_causal
from r r1 join r r2 on r1.tensor=r2.tensor and r1.model=r2.model and r2.kind='ctx_prev' and r2.sym='hi'
where r1.kind='ctx_scale_causal' and r1.sym='hi' group by r1.model order by 1;
select model, round(sum((H-H0)*numel)/sum(numel),4) d_rowxcol16 from r where kind='rowxcol' and sym='hi' group by model order by model;
