//! Direct PTX lowering for the scalar instruction stream. Return None
//! before compilation if the graph needs a CUDA C helper or wider indexing.
mod compact;
use crate::{
    Binary,
    DType::{self, *},
    Scalar, Unary,
    cstyle::narrow_indices,
    engine::{Instr, Kernel},
};
use std::fmt::Write;

fn ty(d: DType) -> &'static str {
    match d {
        Bool | U8 | U16 | U32 => "u32",
        I8 | I16 | I32 => "s32",
        U64 => "u64",
        I64 => "s64",
        F16 | F32 | BF16 | Fp8E4M3 | Fp8E5M2 | Fp8E4M3Fnuz | Fp8E5M2Fnuz => "f32",
        F64 => "f64",
    }
}
fn bits(d: DType) -> usize {
    d.itemsize().max(4) * 8
}
fn memory(d: DType) -> String {
    format!(
        "{}{}",
        if matches!(d, I8 | I16) { "s" } else { "u" },
        d.itemsize() * 8
    )
}
fn literal(d: DType, c: Scalar) -> String {
    match c {
        Scalar::Int(x) if bits(d) == 64 => format!("0x{:016x}", x as u64),
        Scalar::Int(x) => format!("0x{:08x}", x as u32),
        Scalar::Float(x) if d == F64 => format!("0x{:016x}", x.to_bits()),
        Scalar::Float(x) => format!("0x{:08x}", (x as f32).to_bits()),
    }
}

fn threefry(out: &str, counter: &str, key: &str) -> String {
    let mut code = format!(
        "{{ .reg .b32 x,y,k0,k1,k2;
        mov.b64 {{x,y}},{counter}; mov.b64 {{k2,k0}},{key};
        xor.b32 k1,k2,k0; xor.b32 k1,k1,0x1bd11bda;
        add.u32 x,x,k2; add.u32 y,y,k0;"
    );
    for r in 0..5 {
        for rot in [[13, 15, 26, 6], [17, 29, 16, 24]][r % 2] {
            writeln!(
                code,
                "add.u32 x,x,y; shf.l.wrap.b32 y,y,y,{rot}; xor.b32 y,y,x;"
            )
            .unwrap();
        }
        writeln!(
            code,
            "add.u32 x,x,k{}; add.u32 y,y,k{}; add.u32 y,y,{};",
            r % 3,
            (r + 1) % 3,
            r + 1
        )
        .unwrap();
    }
    write!(code, "mov.b64 {out},{{x,y}}; }}").unwrap();
    code
}

fn integer_power(d: DType, out: &str, x: &str, y: &str) -> String {
    let b = bits(d);
    let id = out.trim_start_matches('%');
    let mut code = format!(
        "{{ .reg .b{b} base,power,odd;
        mov.b{b} base,{x}; mov.b{b} power,{y}; mov.b{b} {out},1;"
    );
    if !d.is_unsigned() {
        // Negative integral powers truncate to zero except for bases 1 and -1.
        write!(
            code,
            "setp.lt.s{b} %pred,power,0; @!%pred bra POWER_{id};
            abs.s{b} odd,base; setp.ne.s{b} %pred,odd,1;
            @%pred mov.b{b} {out},0; and.b{b} power,power,1;"
        )
        .unwrap();
    }
    write!(
        code,
        "POWER_{id}:
        and.b{b} odd,power,1; setp.ne.u{b} %pred,odd,0;
        @%pred mul.lo.u{b} {out},{out},base; mul.lo.u{b} base,base,base;
        shr.u{b} power,power,1; setp.ne.u{b} %pred,power,0;
        @%pred bra POWER_{id}; }}"
    )
    .unwrap();
    code
}

fn binary(op: Binary, d: DType, out: &str, x: &str, y: &str) -> Option<String> {
    let t = ty(d);
    let b = bits(d);
    let inst = match op {
        Binary::Add if d == Bool => "or.b32".into(),
        Binary::Mul if d == Bool => "and.b32".into(),
        Binary::Add => format!("add.{t}"),
        Binary::Mul if d.is_int() => format!("mul.lo.{t}"),
        Binary::Mul => format!("mul.{t}"),
        Binary::Max => format!("max.{t}"),
        Binary::And => format!("and.b{b}"),
        Binary::Or => format!("or.b{b}"),
        Binary::Xor => format!("xor.b{b}"),
        Binary::Less | Binary::Equal => {
            let cmp = if op == Binary::Less { "lt" } else { "eq" };
            return Some(format!(
                "setp.{cmp}.{t} %pred,{x},{y}; selp.u32 {out},1,0,%pred;"
            ));
        }
        Binary::TruncDiv | Binary::TruncMod if d.is_int() => {
            let (instr, default) = if op == Binary::TruncDiv {
                ("div", "0")
            } else {
                ("rem", x)
            };
            return Some(format!(
                "setp.eq.{t} %pred,{y},0; @!%pred {instr}.{t} {out},{x},{y}; @%pred mov.b{b} {out},{default};"
            ));
        }
        Binary::Threefry => return Some(threefry(out, x, y)),
        Binary::Pow if d.is_int() => return Some(integer_power(d, out, x, y)),
        Binary::Shl | Binary::Shr if d.is_int() => {
            let inst = if op == Binary::Shl {
                format!("shl.b{b}")
            } else {
                format!("shr.{t}")
            };
            let mut code = String::from("{ .reg .u32 shift;");
            if b == 64 {
                write!(
                    code,
                    "cvt.u32.u64 shift,{y}; setp.ge.u64 %pred,{y},64; @%pred mov.u32 shift,64;"
                )
                .unwrap();
            } else {
                write!(code, "mov.b32 shift,{y};").unwrap();
            }
            if op == Binary::Shr && !d.is_unsigned() {
                write!(code, "setp.lt.{t} %pred,{y},0; @%pred mov.u32 shift,0;").unwrap();
            }
            write!(code, "{inst} {out},{x},shift; }}").unwrap();
            return Some(code);
        }
        _ => return None,
    };
    Some(format!("{inst} {out},{x},{y};"))
}

fn round(d: DType, v: &str) -> String {
    match d {
        F16 => format!("cvt.rn.f16.f32 %half,{v}; cvt.f32.f16 {v},%half;"),
        d if d.compact().is_some() => format!("{} {}", compact::pack(d, v), compact::unpack(d, v)),
        I8 | U8 | I16 | U16 => format!("cvt.{}.{} {v},{v};", memory(d), ty(d)),
        _ => String::new(),
    }
}

fn cast(d: DType, from: DType, out: &str, x: &str) -> Option<String> {
    let (a, b) = (ty(d), ty(from));
    if d == Bool {
        let zero = match from {
            F64 => "0d0000000000000000",
            d if d.is_float() => "0f00000000",
            _ => "0",
        };
        let cmp = if from.is_float() { "neu" } else { "ne" };
        return Some(format!(
            "setp.{cmp}.{b} %pred,{x},{zero}; selp.u32 {out},1,0,%pred;"
        ));
    }
    if a == b {
        return Some(format!("mov.b{} {out},{x};", bits(d)));
    }
    if d.is_int() && from.is_float() {
        // As in CUDA C, truncate before narrowing. Signed conversion handles
        // negative values and unsigned conversion retains the full u64 range.
        let zero = if from == F64 {
            "0d0000000000000000"
        } else {
            "0f00000000"
        };
        let low = literal(d, d.min_value());
        let high = literal(
            d,
            Scalar::Int(d.int_min() + (1i128 << (d.itemsize() * 8)) - 1),
        );
        let bits = bits(d);
        return Some(format!(
            "{{ .reg .b64 truncated; .reg .pred negative;
            setp.lt.{b} negative,{x},{zero};
            @negative cvt.rzi.s64.{b} truncated,{x};
            @!negative cvt.rzi.u64.{b} truncated,{x};
            cvt.{a}.u64 {out},truncated;
            testp.infinite.{b} %pred,{x}; @%pred selp.b{bits} {out},{low},{high},negative;
            setp.nan.{b} %pred,{x},{x}; @%pred mov.b{bits} {out},0; }}"
        ));
    }
    let modifier = if d.is_float() && (!from.is_float() || from == F64) {
        ".rn"
    } else {
        ""
    };
    Some(format!("cvt{modifier}.{a}.{b} {out},{x};"))
}

fn expression(k: &Kernel, i: usize) -> Option<String> {
    let (d, op) = k.code[i];
    let t = ty(d);
    let b = bits(d);
    let v = format!("%v{i}");
    let mut src = match op {
        Instr::Load(slot, j) => {
            let base = format!(
                "mad.wide.u32 %addr,%i{j},{},%ptr{};",
                d.itemsize(),
                slot + 1
            );
            return Some(if d == F16 {
                format!("{base} ld.global.b16 %half,[%addr]; cvt.f32.f16 {v},%half;")
            } else if d.compact().is_some() {
                format!(
                    "{base} ld.global.{} {v},[%addr]; {}",
                    memory(d),
                    compact::unpack(d, &v)
                )
            } else {
                format!("{base} ld.global.{} {v},[%addr];", memory(d))
            });
        }
        Instr::Index(j) => cast(d, U32, &v, &format!("%i{j}"))?,
        Instr::Const(c) => format!("mov.b{b} {v},{};", literal(d, c)),
        Instr::Cast(a) => cast(d, k.code[a].0, &v, &format!("%v{a}"))?,
        Instr::Binary(op, a, b) => {
            binary(op, k.code[a].0, &v, &format!("%v{a}"), &format!("%v{b}"))?
        }
        Instr::Where(c, a, b) => format!(
            "setp.ne.u32 %pred,%v{c},0; selp.b{} {v},%v{a},%v{b},%pred;",
            bits(d)
        ),
        Instr::Mask(j, a) => format!("selp.b{b} {v},%v{a},0,%valid{j};"),
        Instr::Unary(op, a) => {
            let inst = match op {
                Unary::Neg if d.is_int() => format!("neg.s{b}"),
                Unary::Neg => format!("neg.{t}"),
                Unary::Sqrt => format!("sqrt.rn.{t}"),
                Unary::Recip => format!("rcp.rn.{t}"),
                Unary::Trunc if d.is_float() => format!("cvt.rzi.{t}.{t}"),
                Unary::Trunc => format!("mov.b{b}"),
                Unary::Exp2 if t == "f32" => "ex2.approx.f32".into(),
                Unary::Log2 if t == "f32" => "lg2.approx.f32".into(),
                // PTX approximate trig loses accuracy for large inputs.
                // Use CUDA C for libdevice argument reduction in both precisions.
                Unary::Sin | Unary::Cos => return None,
                _ => return None,
            };
            format!("{inst} {v},%v{a};")
        }
    };
    src.push_str(&round(d, &v));
    Some(src)
}

pub(super) fn render(k: &Kernel, parallel: bool, inputs: usize, threads: u32) -> Option<String> {
    if !narrow_indices(k) {
        return None;
    }
    let d = k.dtype;
    let b = bits(d);
    let mut src =
        String::from(".version VERSION\n.target TARGET\n.address_size 64\n.visible .entry run(");
    for i in 0..=inputs {
        if i != 0 {
            src.push(',');
        }
        write!(src, ".param .u64 arg{i}").unwrap();
    }
    src.push_str(") {\n.reg .pred %pred; .reg .b16 %half; .reg .b64 %addr;\n.reg .u32 %lane,%gid,%r,%coord,%i0;\n");
    writeln!(src, ".reg .b{b} %acc,%other;").unwrap();
    if parallel {
        writeln!(
            src,
            ".shared .align 8 .b{b} tmp[{threads}]; .reg .u32 %loc;"
        )
        .unwrap();
    }
    for i in 0..=inputs {
        writeln!(src, ".reg .u64 %ptr{i};").unwrap();
    }
    for i in 1..=k.views.len() {
        writeln!(src, ".reg .u32 %i{i}; .reg .pred %valid{i};").unwrap();
    }
    for (i, (dt, _)) in k.code.iter().enumerate() {
        writeln!(src, ".reg .b{} %v{i};", bits(*dt)).unwrap();
    }
    for i in 0..=inputs {
        writeln!(src, "ld.param.u64 %ptr{i},[arg{i}];").unwrap();
    }
    src.push_str("mov.u32 %lane,%tid.x; mov.u32 %gid,%ctaid.x;\n");
    if !parallel {
        writeln!(
            src,
            "mad.lo.u32 %gid,%gid,{threads},%lane; setp.ge.u32 %pred,%gid,{}; @%pred ret;",
            k.size
        )
        .unwrap();
    }
    let init = k.reduce.map_or(Scalar::Int(0), |op| op.identity(d));
    writeln!(src, "mov.b{b} %acc,{};", literal(d, init)).unwrap();
    if k.count > 0 {
        let (start, step) = if parallel {
            ("%lane", threads)
        } else {
            ("0", 1)
        };
        writeln!(
            src,
            "mov.u32 %r,{start};\nLOOP:\nsetp.ge.u32 %pred,%r,{}; @%pred bra DONE;",
            k.count
        )
        .unwrap();
        writeln!(src, "mad.lo.u32 %i0,%r,{},%gid;", k.size).unwrap();
        for (i, view) in k.views.iter().enumerate() {
            let j = i + 1;
            writeln!(
                src,
                "mov.u32 %i{j},{}; setp.eq.u32 %valid{j},0,0;",
                view.offset
            )
            .unwrap();
            let mut mask = false;
            for a in &view.axes {
                writeln!(
                    src,
                    "div.u32 %coord,%i{},{}; rem.u32 %coord,%coord,{};",
                    view.parent, a.divisor, a.extent
                )
                .unwrap();
                if let Some((lo, hi)) = a.valid {
                    mask = true;
                    writeln!(src,"sub.u32 %coord,%coord,{lo}; setp.lt.and.u32 %valid{j},%coord,{},%valid{j};",hi-lo).unwrap();
                }
                if a.reverse {
                    writeln!(src, "sub.u32 %coord,{},%coord;", a.extent - 1).unwrap();
                }
                writeln!(src, "mad.lo.u32 %i{j},%coord,{},%i{j};", a.stride).unwrap();
            }
            if mask {
                writeln!(src, "@!%valid{j} mov.u32 %i{j},0;").unwrap();
            }
        }
        for i in 0..k.code.len() {
            writeln!(src, "{}", expression(k, i)?).unwrap();
        }
        let last = format!("%v{}", k.code.len() - 1);
        if let Some(op) = k.reduce {
            writeln!(
                src,
                "{} {}",
                binary(op.binary(), d, "%acc", "%acc", &last)?,
                round(d, "%acc")
            )
            .unwrap();
        } else {
            writeln!(src, "mov.b{b} %acc,{last};").unwrap();
        }
        writeln!(src, "add.u32 %r,%r,{step}; bra LOOP;\nDONE:").unwrap();
    }
    if parallel {
        let combine = binary(k.reduce?.binary(), d, "%acc", "%acc", "%other")?;
        let bytes = b / 8;
        writeln!(
            src,
            "mov.u32 %loc,tmp; mad.lo.u32 %loc,%lane,{bytes},%loc; st.shared.b{b} [%loc],%acc;"
        )
        .unwrap();
        let mut step = threads / 2;
        while step > 0 {
            writeln!(
                src,
                "bar.sync 0; setp.ge.u32 %pred,%lane,{step}; @%pred bra SKIP{step};"
            )
            .unwrap();
            writeln!(src,"ld.shared.b{b} %other,[%loc+{}]; {combine} {} st.shared.b{b} [%loc],%acc;\nSKIP{step}:",step as usize*bytes,round(d,"%acc")).unwrap();
            step /= 2;
        }
        src.push_str("setp.ne.u32 %pred,%lane,0; @%pred ret;\n");
    }
    writeln!(src, "mad.wide.u32 %addr,%gid,{},%ptr0;", d.itemsize()).unwrap();
    if d == F16 {
        src.push_str("cvt.rn.f16.f32 %half,%acc; st.global.b16 [%addr],%half;\n");
    } else {
        if d.compact().is_some() {
            writeln!(src, "{}", compact::pack(d, "%acc")).unwrap();
        }
        writeln!(src, "st.global.u{} [%addr],%acc;", d.itemsize() * 8).unwrap();
    }
    src.push_str("ret;\n}\n");
    Some(src)
}
