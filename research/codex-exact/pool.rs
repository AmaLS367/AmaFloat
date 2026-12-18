// Diagnostic only, no trimming and no allocator configuration changes.
// Run on the only CUDA device, after synchronizing its active context.
fn cx_pool(label: &str) -> Result<()> {
    if std::env::var_os("CX_POOL").is_none() { return Ok(()) }
    use cudarc::driver::sys as cu;
    use cu::CUmemPool_attribute as Attr;
    unsafe {
        cu::cuCtxSynchronize().result()?;
        let mut dev=0;
        let mut pool=std::ptr::null_mut();
        cu::cuCtxGetDevice(&mut dev).result()?;
        cu::cuDeviceGetDefaultMemPool(&mut pool,dev).result()?;
        let get=|attr| -> Result<u64> {
            let mut x=0u64;
            cu::cuMemPoolGetAttribute(pool,attr,(&mut x as *mut u64).cast()).result()?;
            Ok(x)
        };
        let used=get(Attr::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?;
        let reserved=get(Attr::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?;
        let peak=get(Attr::CU_MEMPOOL_ATTR_USED_MEM_HIGH)?;
        let mut free=0;
        let mut total=0;
        cu::cuMemGetInfo_v2(&mut free,&mut total).result()?;
        println!("pool {label} in_use={used} reserved={reserved} peak={peak} device_free={free} device_total={total}");
    }
    Ok(())
}
