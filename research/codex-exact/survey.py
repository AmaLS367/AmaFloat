"""Census of *every* word; check long vectors up to modular shifts and reflections."""
from model import *
import csv, sys
from collections import Counter,defaultdict

def matrix(x):
    return x.reshape(x.shape[0],-1) if x.ndim>1 else x[None,:]

def vectors(x):
    a=matrix(x)
    for ax,b in [('r',a),('c',a.T)]:
        if b.shape[1]>=32:yield ax,b

def fingerprint(m):
    # A candidate is always checked against the original vector, even for hashes.
    h=hashlib.blake2b
    book={}; groups=defaultdict(list); signs=defaultdict(list)
    def getvec(tag):
        t,ax,i=tag
        a=matrix(m[m.names[t]])
        return a[i] if ax=='r' else a[:,i]
    for t,(k,x) in enumerate(m):
        for ax,b in vectors(x):
            for ii in range(0,len(b),1024):
                a=np.ascontiguousarray(b[ii:ii+1024])
                d=a-a[:,:1]
                # Pick the same sign for u and -u in Z/(2^b); neutral differences
                # (0 and 2^(b-1)) do not distinguish them.
                mask=(d+d)!=0
                neg=(d[np.arange(len(d)),mask.argmax(axis=1)]>>(8*d.itemsize-1))!=0
                d[neg]=-d[neg]
                for i,row in enumerate(d):
                    key=h(row,digest_size=16).digest()
                    tag=(t,ax,i+ii)
                    if key not in book:
                        book[key]=tag
                    else:
                        src=book[key]
                        y=getvec(src)
                        assert y.dtype==a.dtype and len(y)==len(row)
                        z=y-y[:1]
                        assert np.array_equal(z,row) or np.array_equal(-z,row)
                        q=a[i]
                        if np.array_equal(y,q):kind='copy'
                        elif np.array_equal((q-q[:1]),z):kind='shift'
                        else:kind='reflection'
                        groups[src,kind].append(tag)
    print('affine check',len(book)+sum(map(len,groups.values())), 'vectors, distinct',len(book),'matching groups',len(groups))
    for (src,mode),hits in groups.items():
        print(mode,'from',m.names[src[0]],src[1:],len(hits),'examples',hits[:8],'last',hits[-1])

def census(m):
    counts=Counter(); vals=Counter(); zerocount=0
    with open('logs/census.csv','w') as f:
        out=csv.writer(f)
        out.writerow('tensor shape dtype words sha256 unique zeros const_abs_rows const_abs_cols lsb_zero_rate low16_zero low16_zero_minus_one'.split())
        for k,x in m:
            bf16=x.dtype.itemsize==2
            dtype='BF16' if bf16 else 'F32'
            sign=(1<<(x.itemsize*8-1))-1
            counts[dtype]+=1; vals[dtype]+=x.size
            hist=np.zeros(65536,'i8')
            if bf16:
                z=x.ravel()
                for i in range(0,len(z),1<<21):hist+=np.bincount(z[i:i+(1<<21)],minlength=65536)
                nuniq=np.count_nonzero(hist); zeros=int(hist[0]+hist[32768])
                low=float(hist[::2].sum()/x.size)
                loz=omz=''
            else:
                y=x.view('f4')
                nuniq=np.unique(x).size; zeros=int((y==0).sum()); low=float(np.mean(x%2==0))
                loz=int(np.sum((x&0xffff)==0))
                b=y-np.float32(1); omz=int(np.sum((b.view('u4')&65535)==0))
                assert loz==x.size if k.endswith('A_log') else omz==x.size
                if k.endswith('norm.weight'): assert np.array_equal((b+np.float32(1)).view('u4'),x)
            zerocount+=zeros
            a=matrix(x)
            r=[];cm=[];cM=[]
            for i in range(0,len(a),4096):
                u=a[i:i+4096]&sign
                cm.append(u.min(0)); cM.append(u.max(0))
                r.extend((np.flatnonzero(u.min(1)==u.max(1))+i).tolist())
            c=np.flatnonzero(np.min(cm,axis=0)==np.max(cM,axis=0)).tolist() if len(a)>1 else []
            if r or c:print('constant |w|',k, 'shape',x.shape,'rows',len(r),r[:30], 'cols',len(c),c[:30])
            out.writerow([k,'x'.join(map(str,x.shape)),dtype,x.size,hashlib.sha256(x).hexdigest(),nuniq,zeros,len(r),len(c),f'{low:.8f}',loz,omz])
    print('totals',counts,vals,'zeros',zerocount,'file',len(m.data),'header',len(m.raw),'sha256',m.sha())

def f32controls(m):
    rng=np.random.default_rng(297138)
    n=np.concatenate([x for k,x in m if k.endswith('.linear_attn.norm.weight')])
    # Shuffle low halves separately in each original F32 exponent bucket.
    def score(q):
        d=q.view('f4')-np.float32(1)
        return int(np.count_nonzero(((d.view('u4')&65535)==0)&((d+np.float32(1)).view('u4')==q)))
    def shift(c):return int(np.sum(((n.view('f4')-np.float32(c)).view('u4')&65535)==0))
    print('F32 norm offset scan',(len(n),score(n)),[(v,shift(v)) for v in [-1,0,.25,.5,.75,.875,.9375,.96875,1,1.03125,1.0625,1.125,1.25,1.5,2]])
    out=[]
    for rep in range(256):
        lo=n&65535
        for e in np.unique(n>>23):
            ix=n>>23==e
            lo[ix]=rng.permutation(lo[ix])
        out.append(score((n&0xffff0000)|lo))
    print('F32 split control',len(out),np.min(out),np.mean(out),np.max(out))

def near(m):
    e=m[EMBED]
    ar=np.load('work/metrics.npy')
    ids=np.flatnonzero(ar[:,5]<5e-5)
    u,first,inv,cnt=np.unique(e[ids],return_index=True,return_counts=True,return_inverse=True,axis=0)
    for i in np.argsort(-cnt):
        d=(u[i]-e[124]).view('i2')
        print('near reference',ids[first[i]],'count',cnt[i],'exact to 124',np.sum(d==0),'max abs diff uint16',abs(d).max(),'same hi',np.sum((e[124]>>8)==(u[i]>>8)))
    q=m[QKV]
    rows=np.flatnonzero(np.all((q&0x7fff)==0x220,1))
    conv=m[CONV]
    print('qkv and conv constant abs',rows,hex(int(q[rows[0],0]&0x7fff)),int(np.sum((conv[rows]&0x7fff)==0x220)),'conv abs codes',np.unique(conv[rows]&0x7fff))
    print('q/k signs agreement',np.mean(q[rows[:7]]==q[rows[7:]],1))
    # Duplicates and |w|-constant rows, under independent within-row (E)
    # or within-column (projection) permutations. Use discovery by row order,
    # and report the unselected independent 512-coordinate witness as well.
    test=rng=np.random.default_rng(629731)
    cols=rng.permutation(e.shape[1]); a=cols[:512]; b=cols[512:]
    matches=[]
    for i in range(0,len(e),4096):
        x=e[i:i+4096]
        matches.extend(np.flatnonzero((x[:,a]==e[124,a]).all(1))+i)
    print('exact A on first 512',len(matches),'on remaining',int(np.all(e[matches][:,b]==e[124,b],1).sum()))
    # All rows, uniformly random within-row shuffle, count max matches to A (fixed).
    for rep in range(3):
        mm=[]
        for i in range(0,len(e),4096):
            x=e[i:i+4096]
            z=rng.permuted(x,axis=1)
            mm.append((z==e[124]).sum(1))
        mm=np.concatenate(mm)
        print('shuffled E',rep,len(mm),'mean/max',np.mean(mm),np.max(mm),'>=512',np.sum(mm>=512))
    y=q&0x7fff
    colsums=(y==0x220).sum(0)
    print('qkv # tiny / column min/max',colsums.min(),colsums.max(),'tiny total',colsums.sum())
    out=[]
    for i in range(16):
        out.append(np.max(rng.permuted(y==0x220,axis=0).sum(1)))
    print('qkv column-preserving controls max/matrix',out)

if __name__=='__main__':
    m=Model();census(m);f32controls(m);fingerprint(m);near(m)
