// Native wgpu integer extension. Only included for wide kernels.
fn pow_wide(x:u64,y:u64)->u64{
    var a=x;
    var b=y;
    var r=u64(1);
    while(b!=u64(0)){
        if((b&u64(1))!=u64(0)){r=r*a;}
        a=a*a;
        b=b>>1u;
    }
    return r;
}
fn signed_pow_wide(x:i64,y:i64)->i64{
    if(y<i64(0) && x!=i64(1) && x!=i64(-1)){return i64(0);}
    return i64(pow_wide(u64(x),u64(y)));
}
fn threefry(counter:u64,key:u64)->u64{
    let lo=u32(key);
    let hi=u32(key>>32u);
    let keys=array<u32,3>(hi,lo^hi^0x1bd11bdau,lo);
    let rot=array<u32,8>(13u,15u,26u,6u,17u,29u,16u,24u);
    var x=u32(counter)+lo;
    var y=u32(counter>>32u)+hi;
    for(var i=0u;i<5u;i++){
        for(var j=0u;j<4u;j++){
            let n=rot[(i%2u)*4u+j];
            x=x+y;
            y=x^((y<<n)|(y>>(32u-n)));
        }
        x=x+keys[i%3u];
        y=y+keys[(i+1u)%3u]+i+1u;
    }
    return u64(x)|(u64(y)<<32u);
}
