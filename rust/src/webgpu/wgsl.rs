//! Scalar WGSL lowering. Storage is addressed in 32-bit words, including
//! for views of byte and half tensors. One invocation owns one output word.
use crate::{
    DType::{self, *},
    Result, Scalar,
    engine::{Instr, Kernel},
    tensor::{Binary, Unary},
};
use std::fmt::Write;

fn ty(dt: DType) -> &'static str {
    match dt {
        F32 | F16 | BF16 | Fp8E4M3 | Fp8E5M2 | Fp8E4M3Fnuz | Fp8E5M2Fnuz => "f32",
        F64 => "f64",
        U8 | U16 | U32 | Bool => "u32",
        I8 | I16 | I32 => "i32",
        I64 => "i64",
        U64 => "u64",
    }
}
fn zero(dt: DType) -> &'static str {
    if dt == F64 {
        "f64(0)"
    } else if dt == I64 {
        "i64(0)"
    } else if dt == U64 {
        "u64(0)"
    } else if dt.is_float() {
        "0.0f"
    } else if dt.is_unsigned() || dt == Bool {
        "0u"
    } else {
        "0i"
    }
}
fn fields(dt: DType) -> String {
    let f = dt.compact().unwrap();
    format!("{}u,{}i,{}u,{}", f.mantissa, f.bias, f.inf, f.fnuz)
}
fn narrow(dt: DType, v: &str) -> String {
    match dt {
        Fp8E4M3 | Fp8E5M2 | Fp8E4M3Fnuz | Fp8E5M2Fnuz => unpack(dt, &pack(dt, v)),
        I8 | I16 => {
            let b = 32 - dt.itemsize() * 8;
            format!("(bitcast<i32>(u32({v}) << {b}u) >> {b}u)")
        }
        U8 => format!("(({v}) & 255u)"),
        U16 => format!("(({v}) & 65535u)"),
        F16 => format!("unpack2x16float(half_bits({v})).x"),
        BF16 => format!("bitcast<f32>(bf16({v}) << 16u)"),
        Bool => format!("select(0u,1u,({v}) != 0u)"),
        _ => v.into(),
    }
}
fn unpack(dt: DType, bits: &str) -> String {
    match dt {
        Fp8E4M3 | Fp8E5M2 | Fp8E4M3Fnuz | Fp8E5M2Fnuz => {
            format!("fp8_value({bits},{})", fields(dt))
        }
        F32 => format!("from_bits({bits})"),
        F16 => format!("unpack2x16float({bits}).x"),
        BF16 => format!("bitcast<f32>(({bits}) << 16u)"),
        I32 => format!("bitcast<i32>({bits})"),
        Bool => format!("select(0u,1u,(({bits}) & 255u)!=0u)"),
        _ => narrow(dt, bits),
    }
}
fn pack(dt: DType, v: &str) -> String {
    match dt {
        Fp8E4M3 | Fp8E5M2 | Fp8E4M3Fnuz | Fp8E5M2Fnuz => format!("fp8_bits({v},{})", fields(dt)),
        F32 | I32 => format!("bitcast<u32>({v})"),
        BF16 => format!("bf16({v})"),
        F16 => format!("half_bits({v})"),
        I8 | I16 => format!("(u32({v}) & {}u)", (1 << (dt.itemsize() * 8)) - 1),
        _ => v.into(),
    }
}
fn literal(dt: DType, s: Scalar, special: &mut bool) -> String {
    if dt.is_float() && dt != F64 && !s.float().is_finite() {
        *special = true;
        let name = if s.float().is_nan() {
            "z"
        } else if s.float().is_sign_negative() {
            "y"
        } else {
            "x"
        };
        return format!("from_bits(nonfinite.{name})");
    }
    if matches!(dt, I8 | I16 | I32) {
        return format!("bitcast<i32>({}u)", s.int() as u32);
    }
    let mut bytes = [0; 8];
    dt.encode(s, &mut bytes);
    let bits = u64::from_le_bytes(bytes);
    if dt.itemsize() == 8 {
        let value = format!("(u64({}u) | (u64({}u)<<32u))", bits as u32, bits >> 32);
        return if dt == F64 {
            format!("bitcast<f64>({value})")
        } else if dt == I64 {
            format!("i64({value})")
        } else {
            value
        };
    }
    unpack(dt, &format!("{bits}u"))
}
fn binary(op: Binary, a: &str, b: &str, dt: DType) -> Result<String> {
    let z = zero(dt);
    Ok(match op {
        Binary::Add => format!("{a}+{b}"),
        Binary::Mul if dt.is_float() && dt != F64 => format!("mul_float({a},{b})"),
        Binary::Mul => format!("{a}*{b}"),
        Binary::Max => format!("max({a},{b})"),
        Binary::Less => format!("select(0u,1u,{a} < {b})"),
        Binary::Equal if dt.is_float() && dt != F64 => {
            format!("select(0u,1u,({a} == {b}) && !nan32({a}) && !nan32({b}))")
        }
        Binary::Equal => format!("select(0u,1u,{a} == {b})"),
        Binary::And => format!("{a} & {b}"),
        Binary::Or => format!("{a} | {b}"),
        Binary::Xor => format!("{a} ^ {b}"),
        Binary::Shl | Binary::Shr => {
            let bits = if dt.itemsize() == 8 { 64 } else { 32 };
            let sign = if matches!(op, Binary::Shr) && !dt.is_unsigned() {
                format!("({a} >> {}u)", bits - 1)
            } else {
                z.to_owned()
            };
            let sym = if matches!(op, Binary::Shl) {
                "<<"
            } else {
                ">>"
            };
            let bound = format!("{}({bits})", ty(dt));
            format!(
                "select({sign},{a} {sym} (u32({b}) & {}u),{b} >= {z} && {b} < {bound})",
                bits - 1
            )
        }
        Binary::TruncDiv => format!("select({a}/{b},{z},{b}=={z})"),
        Binary::TruncMod => format!("select({a}%{b},{a},{b}=={z})"),
        Binary::Pow if dt == I64 => format!("signed_pow_wide({a},{b})"),
        Binary::Pow if dt == U64 => format!("pow_wide({a},{b})"),
        Binary::Pow if dt == F64 => return Err("WebGPU f64 pow is unsupported".into()),
        Binary::Pow if dt.is_float() => format!("real_pow({a},{b})"),
        Binary::Pow if dt.is_unsigned() => format!("int_pow(u32({a}),u32({b}))"),
        Binary::Pow => format!("signed_pow({a},{b})"),
        Binary::Threefry => format!("threefry({a},{b})"),
    })
}
const HELPERS: &str = r#"
fn from_bits(bits:u32)->f32{return bitcast<f32>(bits);}
fn mul_float(x:f32,y:f32)->f32{
    let a=bitcast<u32>(x)&0x7fffffffu;
    let b=bitcast<u32>(y)&0x7fffffffu;
    if((a==0u && b==0x7f800000u)||(a==0x7f800000u && b==0u)){return from_bits(0x7fc00000u);}
    // Vulkan can fold a multiplication by -0 to +0. Preserve the sign
    // through integer operations when the other operand is finite.
    if((a==0u && b<0x7f800000u)||(b==0u && a<0x7f800000u)){
        return from_bits((bitcast<u32>(x)^bitcast<u32>(y))&0x80000000u);
    }
    return x*y;
}
fn reciprocal(x:f32)->f32{
    let bits=bitcast<u32>(x);
    if((bits&0x7fffffffu)==0u){return from_bits((bits&0x80000000u)|0x7f800000u);}
    return 1.0/x;
}
// WGSL pack2x16float can truncate. Round explicitly to nearest, ties to even.
fn half_bits(x:f32)->u32{
    let bits=bitcast<u32>(x);
    let signbit=(bits>>16u)&32768u;
    let mag=bits&0x7fffffffu;
    if(mag>0x7f800000u){return signbit|0x7e00u;}
    if(mag>=0x477ff000u){return signbit|0x7c00u;}
    if(mag<0x33000000u){return signbit;}
    if(mag<0x38800000u){
        let value=(mag&0x7fffffu)|0x800000u;
        let shift=126u-(mag>>23u);
        let bias=(1u<<(shift-1u))-1u+((value>>shift)&1u);
        return signbit|((value+bias)>>shift);
    }
    return signbit|((mag-0x38000000u+4095u+((mag>>13u)&1u))>>13u);
}
fn nan32(x:f32)->bool {return (bitcast<u32>(x)&0x7fffffffu)>0x7f800000u;}
fn bf16(x:f32)->u32{
    let bits=bitcast<u32>(x);
    return select((bits+32767u+((bits>>16u)&1u))>>16u,0x7fc0u,nan32(x));
}
fn real_pow(x:f32,y:f32)->f32{
    if(y==0.0){return 1.0;}
    if(x==0.0){return select(0.0,bitcast<f32>(0x7f800000u),y<0.0);}
    if(x<0.0 && trunc(y)!=y){return bitcast<f32>(0x7fc00000u);}
    return pow(abs(x),y)*select(1.0,-1.0,x<0.0 && (i32(y)&1i)!=0i);
}
fn int_pow(x:u32,y:u32)->u32{
    var a=x;
    var b=y;
    var r=1u;
    while(b!=0u){
        if((b&1u)!=0u){r=r*a;}
        a=a*a;
        b=b>>1u;
    }
    return r;
}
fn signed_pow(x:i32,y:i32)->i32{
    if(y<0i && abs(x)!=1i){return 0i;}
    return i32(int_pow(u32(x),u32(y)));
}
"#;
pub(super) fn render(k: &Kernel, inputs: usize) -> Result<(String, bool)> {
    let mut special = false;
    let dt = k.dtype;
    let output_ty = ty(dt);
    let mut src = String::new();
    if dt == F64 || k.code.iter().any(|(d, _)| *d == F64) {
        src.push_str("enable wgpu_f64;\n");
    }
    src.push_str(HELPERS);
    if k.code
        .iter()
        .any(|(d, _)| d.is_float() && d.itemsize() == 1)
    {
        src.push_str(include_str!("fp8.wgsl"));
    }
    if k.code.iter().any(|(d, _)| matches!(d, I64 | U64)) {
        src.push_str(include_str!("wide.wgsl"));
    }
    writeln!(
        src,
        "@group(0) @binding(0) var<storage,read_write> dst:array<u32>;"
    )?;
    for i in 0..inputs {
        writeln!(
            src,
            "@group(0) @binding({}) var<storage,read> buf{i}:array<u32>;",
            i + 1
        )?;
    }
    let size = u32::try_from(k.size)?;
    if k.count
        .checked_mul(k.size)
        .is_none_or(|n| n > u32::MAX as usize)
    {
        return Err("WebGPU index overflow".into());
    }
    let init = if let Some(r) = k.reduce {
        literal(dt, r.identity(dt), &mut special)
    } else {
        zero(dt).into()
    };
    writeln!(
        src,
        "fn element(gid:u32)->{output_ty}{{var acc:{output_ty}={init};"
    )?;
    if !k.code.is_empty() {
        writeln!(
            src,
            "for(var r=0u;r<{}u;r++){{let idx0=r*{size}u+gid;",
            k.count
        )?;
        for (view, v) in k.views.iter().enumerate() {
            let j = view + 1;
            let mut terms = vec![format!("{}u", u32::try_from(v.offset)?)];
            let mut valid = vec![];
            for (i, a) in v.axes.iter().enumerate() {
                let name = format!("p{j}_{i}");
                writeln!(
                    src,
                    "let {name}=(idx{}/{}u)%{}u;",
                    v.parent,
                    u32::try_from(a.divisor)?,
                    u32::try_from(a.extent)?
                )?;
                let mut coord = name.clone();
                if let Some((lo, hi)) = a.valid {
                    valid.push(format!("({name}>={lo}u && {name}<{hi}u)"));
                    coord = format!("({name}-{lo}u)");
                }
                if a.reverse {
                    coord = format!("({}u-{coord})", a.extent - 1);
                }
                terms.push(format!("{coord}*{}u", u32::try_from(a.stride)?));
            }
            let index = terms.join("+");
            if valid.is_empty() {
                writeln!(src, "let idx{j}={index};")?;
            } else {
                writeln!(
                    src,
                    "let ok{j}={};let idx{j}=select(0u,{index},ok{j});",
                    valid.join("&&")
                )?;
            }
        }
        for (i, &(d, op)) in k.code.iter().enumerate() {
            let t = ty(d);
            let val = match op {
                Instr::Const(c) => literal(d, c, &mut special),
                Instr::Load(arg, index) => {
                    let per = 4 / d.itemsize();
                    let bits = if d == F64 {
                        format!(
                            "bitcast<f64>(u64(buf{arg}[idx{index}*2u])|(u64(buf{arg}[idx{index}*2u+1u])<<32u))"
                        )
                    } else if per == 0 {
                        format!(
                            "{t}(u64(buf{arg}[idx{index}*2u])|(u64(buf{arg}[idx{index}*2u+1u])<<32u))"
                        )
                    } else if per == 1 {
                        format!("buf{arg}[idx{index}]")
                    } else {
                        format!(
                            "buf{arg}[idx{index}/{per}u] >> ((idx{index}%{per}u)*{}u)",
                            d.itemsize() * 8
                        )
                    };
                    unpack(d, &bits)
                }
                Instr::Index(index) => format!("{t}(idx{index})"),
                Instr::Cast(a) => {
                    let from = k.code[a].0;
                    if d == Bool {
                        format!("select(0u,1u,v{a}!={})", zero(from))
                    } else {
                        narrow(d, &format!("{t}(v{a})"))
                    }
                }
                Instr::Unary(op, a) => {
                    let v = match op {
                        Unary::Neg => format!("{}-v{a}", zero(d)),
                        Unary::Recip if d == F64 => format!("f64(1)/v{a}"),
                        Unary::Recip => format!("reciprocal(v{a})"),
                        Unary::Exp2 => format!("exp2(v{a})"),
                        Unary::Log2 => format!("log2(v{a})"),
                        Unary::Sin => format!("sin(v{a})"),
                        Unary::Cos => format!("cos(v{a})"),
                        Unary::Sqrt => format!("sqrt(v{a})"),
                        Unary::Trunc => format!("trunc(v{a})"),
                    };
                    narrow(d, &v)
                }
                Instr::Binary(op, a, b) => narrow(
                    d,
                    &binary(op, &format!("v{a}"), &format!("v{b}"), k.code[a].0)?,
                ),
                Instr::Where(c, a, b) => format!("select(v{b},v{a},v{c}!={})", zero(k.code[c].0)),
                Instr::Mask(idx, a) => format!("select({},v{a},ok{idx})", zero(d)),
            };
            writeln!(src, "let v{i}:{t}={val};")?;
        }
        let mut result = format!("v{}", k.code.len() - 1);
        if let Some(r) = k.reduce {
            result = narrow(dt, &binary(r.binary(), "acc", &result, dt)?);
        }
        writeln!(src, "acc={result};}}")?;
    }
    writeln!(src, "return acc;}}")?;
    // Vulkan drivers can discard the non-finite arm of a constant select
    // in a fused softmax. Keep these bit patterns in a uniform buffer.
    if special {
        writeln!(
            src,
            "@group(0) @binding({}) var<uniform> nonfinite:vec4u;",
            inputs + 1
        )?;
    }
    if dt.itemsize() == 8 {
        writeln!(
            src,
            "@compute @workgroup_size(64) fn run(@builtin(global_invocation_id) tid:vec3u){{
            let i=tid.x+tid.y*4194240u;
            if(i>={size}u){{return;}}
            let bits=bitcast<u64>(element(i));
            dst[2u*i]=u32(bits);
            dst[2u*i+1u]=u32(bits>>32u);
        }}"
        )?;
        return Ok((src, special));
    }
    let per = 4 / dt.itemsize();
    let bits = 8 * dt.itemsize();
    writeln!(
        src,
        "@compute @workgroup_size(64) fn run(@builtin(global_invocation_id) tid:vec3u){{
        let word=tid.x+tid.y*4194240u;
        if(word>={}u){{return;}}
        var packed=0u;
        for(var lane=0u;lane<{per}u;lane++){{
            let i=word*{per}u+lane;
            if(i<{size}u){{
                let v=element(i);
                packed=packed | ({} << (lane*{bits}u));
            }}
        }}
        dst[word]=packed;
    }}",
        k.size.div_ceil(per),
        pack(dt, "v")
    )?;
    Ok((src, special))
}
