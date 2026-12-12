//! SM 7.5 lacks native bfloat16 and FP8 instructions. Keep the computation
//! in f32 registers and round at every compact-typed graph node.
use crate::DType::{self, *};
use std::fmt::Write;

pub(super) fn unpack(d: DType, v: &str) -> String {
    if d == BF16 {
        return format!("shl.b32 {v},{v},16;");
    }
    let fmt = d.compact().unwrap();
    let shift = 23 - fmt.mantissa;
    let bias = (127 - fmt.bias) << 23;
    let unit = 1 << fmt.mantissa;
    let scale = 2f32.powi(1 - fmt.bias - fmt.mantissa as i32).to_bits();
    let mut code = format!(
        "{{ .reg .b32 mag,sign,sub;
        and.b32 mag,{v},127; and.b32 sign,{v},128; shl.b32 sign,sign,24;
        shl.b32 {v},mag,{shift}; add.u32 {v},{v},{bias};
        setp.lt.u32 %pred,mag,{unit}; cvt.rn.f32.u32 sub,mag;
        mul.f32 sub,sub,0f{scale:08x}; selp.b32 {v},sub,{v},%pred;"
    );
    match d {
        Fp8E4M3 => code.push_str("setp.eq.u32 %pred,mag,127;"),
        Fp8E5M2 => write!(
            code,
            "setp.ge.u32 %pred,mag,124; @%pred mov.b32 {v},0x7f800000; setp.gt.u32 %pred,mag,124;"
        )
        .unwrap(),
        Fp8E4M3Fnuz | Fp8E5M2Fnuz => {
            code.push_str("setp.ne.u32 %pred,sign,0; setp.eq.and.u32 %pred,mag,0,%pred;")
        }
        _ => unreachable!(),
    }
    write!(
        code,
        "or.b32 {v},{v},sign; @%pred mov.b32 {v},0x7fc00000; }}"
    )
    .unwrap();
    code
}

pub(super) fn pack(d: DType, v: &str) -> String {
    let fmt = d.compact().unwrap();
    let shift = 23 - fmt.mantissa;
    let halfway = (1u32 << (shift - 1)) - 1;
    // Bias the discarded bits by half an ulp minus one plus the last
    // retained bit. Exact ties therefore round to the even representation.
    let mut code = format!(
        "{{ .reg .b32 mag,lsb,sign,sub;
        and.b32 mag,{v},0x7fffffff; shr.u32 lsb,mag,{shift}; and.b32 lsb,lsb,1;
        shr.u32 sign,{v},{}; and.b32 sign,sign,{};
        add.u32 {v},mag,{halfway}; add.u32 {v},{v},lsb; shr.u32 {v},{v},{shift};",
        if d == BF16 { 16 } else { 24 },
        fmt.sign
    );
    if d != BF16 {
        let bias = (127 - fmt.bias) << fmt.mantissa;
        let normal = (128 - fmt.bias) << 23;
        let scale = 2f32.powi(fmt.bias + fmt.mantissa as i32 - 1).to_bits();
        let limit = fmt.inf - 1;
        write!(
            code,
            "sub.u32 {v},{v},{bias}; min.u32 {v},{v},{limit};
            setp.lt.u32 %pred,mag,{normal}; @%pred mul.f32 sub,mag,0f{scale:08x};
            @%pred cvt.rni.u32.f32 {v},sub;"
        )
        .unwrap();
    }
    if fmt.fnuz {
        write!(
            code,
            "setp.ne.u32 %pred,{v},0; @%pred or.b32 {v},{v},sign;
            setp.ge.u32 %pred,mag,0x7f800000; @%pred mov.b32 {v},128;"
        )
        .unwrap();
    } else {
        write!(
            code,
            "setp.eq.u32 %pred,mag,0x7f800000; @%pred mov.b32 {v},{};
            setp.gt.u32 %pred,mag,0x7f800000; @%pred mov.b32 {v},{};
            or.b32 {v},{v},sign;",
            fmt.inf,
            fmt.sign - 1
        )
        .unwrap();
    }
    code.push('}');
    code
}
