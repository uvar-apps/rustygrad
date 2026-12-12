// Compact storage formats, matching dtype::Format.
fn fp8_value(word:u32,m:u32,bias:i32,inf:u32,fnuz:bool)->f32{
    let bits=word&255u;
    let mag=bits&127u;
    if((fnuz && bits==128u) || mag>inf || (inf==127u && mag==inf)){return from_bits(0x7fc00000u);}
    let signbit=(bits&128u)<<24u;
    if(mag==inf){return from_bits(signbit|0x7f800000u);}
    let expn=mag>>m;
    let unit=1u<<m;
    let mant=(mag&(unit-1u))+select(unit,0u,expn==0u);
    let scale=from_bits(u32(127+max(i32(expn),1)-bias-i32(m))<<23u);
    return from_bits(signbit|bitcast<u32>(f32(mant)*scale));
}
fn fp8_bits(x:f32,m:u32,bias:i32,inf:u32,fnuz:bool)->u32{
    let raw=bitcast<u32>(x);
    let mag=raw&0x7fffffffu;
    let signbit=(raw>>24u)&128u;
    if(mag>=0x7f800000u){
        if(fnuz){return 128u;}
        return signbit|select(inf,127u,mag>0x7f800000u);
    }
    let expn=max(1,i32(mag>>23u)-127+bias);
    let limit=inf-1u;
    if(u32(expn)>(limit>>m)){return signbit|limit;}
    let scale=from_bits(u32(127+bias+i32(m)-expn)<<23u);
    let bits=min(limit,((u32(expn)-1u)<<m)+u32(round(abs(x)*scale)));
    if(fnuz && bits==0u){return 0u;}
    return bits|signbit;
}
