use DType::*;
use rustygrad::{DType, Device, Result, Tensor, TinyJit};

fn devices() -> impl Iterator<Item = Device> {
    [
        Device::Cpu,
        Device::Python(rustygrad::PythonTarget::Generic),
        #[cfg(feature = "cuda")]
        Device::Cuda,
        #[cfg(feature = "rocm")]
        Device::Rocm,
        #[cfg(feature = "cuda")]
        "CUDA:PTX"
            .parse::<rustygrad::cuda::Target>()
            .unwrap()
            .device(),
        #[cfg(feature = "opencl")]
        Device::Cl,
        #[cfg(feature = "webgpu")]
        Device::WebGpu,
    ]
    .into_iter()
}

#[test]
fn typed_storage_and_math() -> Result<()> {
    for device in devices() {
        for dt in DType::ALL {
            let a = Tensor::from([0., 1., 2., 3.]).to(device).cast(dt);
            assert_eq!(a.nbytes(), dt.itemsize() * 4);
            let expect = if dt == Bool {
                [0., 1., 1., 1.]
            } else {
                [0., 1., 2., 3.]
            };
            let data = a.materialize()?;
            assert_eq!(data.to_vec()?, expect, "{device:?} {dt:?}");
            let doubled = &data + &data;
            assert_eq!(doubled.dtype(), dt);
            assert_eq!(
                doubled.to_vec()?,
                if dt == Bool { expect } else { [0., 2., 4., 6.] }
            );
            let sum = a.sum();
            assert_eq!(
                sum.dtype(),
                if dt.is_float() {
                    dt
                } else {
                    dt.sum_acc_dtype()
                }
            );
            assert_eq!(sum.item()?, if dt == Bool { 3. } else { 6. });
            assert_eq!(data.less(&data).dtype(), Bool);
            assert_eq!(data.to(Device::Cpu).to_bytes()?, data.to_bytes()?);
        }
    }
    Ok(())
}

#[test]
fn exact_wide_and_narrow_integers() -> Result<()> {
    for device in devices() {
        let x = Tensor::from_slice(&[u64::MAX, 1u64 << 60, 7], [3]).to(device);
        let y = Tensor::from_slice(&[1u64, 3, 2], [3]).to(device);
        assert_eq!((&x + &y).to_vec_as::<u64>()?, [0, (1u64 << 60) + 3, 9]);
        assert_eq!(
            x.bitwise_xor(&y).to_vec_as::<u64>()?,
            [u64::MAX - 1, (1u64 << 60) + 3, 5]
        );
        assert_eq!(
            x.lshift(&y).to_vec_as::<u64>()?,
            [u64::MAX - 1, 1u64 << 63, 28]
        );
        assert_eq!(
            x.rshift(&y).to_vec_as::<u64>()?,
            [u64::MAX >> 1, 1u64 << 57, 1]
        );
        let x = Tensor::from_slice(&[i8::MIN, 127, -7], [3]).to(device);
        let y = Tensor::from_slice(&[3i8], [1]).to(device);
        assert_eq!((&x * &y).to_vec_as::<i8>()?, [-128, 125, -21]);
        assert_eq!(x.trunc_div(&y).to_vec_as::<i8>()?, [-42, 42, -2]);
        assert_eq!(x.fmod(&y).to_vec_as::<i8>()?, [-2, 1, -1]);
        assert_eq!(x.modulo(&y).to_vec_as::<i8>()?, [1, 1, 2]);
        assert_eq!(x.bitwise_not().to_vec_as::<i8>()?, [127, -128, 6]);
        assert_eq!(x.sum().item_as::<i32>()?, -8);
        let x = Tensor::from_slice(&[i64::MIN, i64::MAX, 17], [3]).to(device);
        assert_eq!(x.max().item_as::<i64>()?, i64::MAX);
        assert_eq!(x.sum().item_as::<i64>()?, 16);
        let x = Tensor::from_slice(&[1.0 + f64::EPSILON, 1e-299], [2]).to(device);
        assert_eq!(
            x.square().to_vec_as::<f64>()?,
            [1.0 + 2. * f64::EPSILON, 0.]
        );
    }
    Ok(())
}

#[test]
fn raw_bits_and_jit_dtype_validation() -> Result<()> {
    for device in devices() {
        let a = Tensor::from_slice(&[0x3f800000u32, 0xbf800000], [1, 2]).to(device);
        let jit = TinyJit::capture([&a], |[x]| Ok([x.bitcast(U8), x.bitcast(F32).square()]))?;
        let [bytes, y] = jit.run([&a])?;
        assert_eq!(bytes.dtype(), U8);
        assert_eq!(bytes.shape(), [1, 8]);
        assert_eq!(bytes.to_bytes()?, [0, 0, 128, 63, 0, 0, 128, 191]);
        assert_eq!(y.to_vec()?, [1., 1.]);
        assert!(jit.run([&a.float()]).is_err());
        assert_eq!(bytes.bitcast(F32).to_vec()?, [1., -1.]);
    }
    Ok(())
}

#[test]
fn mixed_precision_gradients() -> Result<()> {
    for device in devices() {
        let x = Tensor::from([1., -2., 0., 3.]).to(device);
        let half = x.half();
        let y = half.matmul(&half).float();
        let [dx, dh] = y.gradient([&x, &half]);
        assert_eq!(y.item()?, 14.);
        assert_eq!(dx.dtype(), F32);
        assert_eq!(dh.dtype(), F16);
        assert_eq!(dx.to_vec()?, [2., -4., 0., 6.]);
        assert_eq!(dh.to_vec()?, dx.to_vec()?);
        assert_eq!((&half + x.bfloat16()).dtype(), F32);
        let round = Tensor::from([-2.5, -1.5, 0.5, 1.5, 2.5]).to(device).round();
        assert_eq!(round.to_vec()?, [-2., -2., 0., 2., 2.]);
        let y = x.powf(3.).sum();
        assert_eq!(y.gradient([&x])[0].to_vec()?, [3., 12., 0., 27.]);
    }
    Ok(())
}

#[test]
fn low_precision_roundtrip() -> Result<()> {
    for device in devices() {
        for dt in [Fp8E4M3, Fp8E5M2, Fp8E4M3Fnuz, Fp8E5M2Fnuz, F16, BF16] {
            let count = 1 << (dt.itemsize() * 8);
            let bytes = (0..count)
                .flat_map(|i: u32| i.to_le_bytes().into_iter().take(dt.itemsize()))
                .collect::<Vec<_>>();
            let original = Tensor::from_bytes(bytes.clone(), [count as usize], dt).to(device);
            let values = original.float().materialize()?;
            let decoded = values.to_vec()?;
            let roundtrip = values.cast(dt).to_bytes()?;
            for (i, v) in decoded.iter().enumerate() {
                if !v.is_nan() {
                    let range = i * dt.itemsize()..(i + 1) * dt.itemsize();
                    assert_eq!(bytes[range.clone()], roundtrip[range], "{dt:?} {i} {v}");
                }
            }
            let host = original.to(Device::Cpu).float().to_vec()?;
            assert!(
                decoded
                    .iter()
                    .zip(host)
                    .all(|(x, y)| (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits())
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "compares type rules to the checkout"]
fn python_lattice() -> Result<()> {
    let res=std::process::Command::new("python")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"),"/.."))
        .args(["-c",r#"
from tinygrad.dtype import dtypes, least_upper_dtype, can_lossless_cast, sum_acc_dtype, strong_dtype
for a in dtypes.all:
  for b in dtypes.all:
    print(a.name, b.name, strong_dtype(least_upper_dtype(a,b)).name, int(can_lossless_cast(a,b)),sum_acc_dtype(a).name)
"#]).output()?;
    assert!(
        res.status.success(),
        "{}",
        String::from_utf8_lossy(&res.stderr)
    );
    let parse = |s: &str| {
        DType::ALL
            .into_iter()
            .find(|d| format!("{d:?}").eq_ignore_ascii_case(s))
            .unwrap()
    };
    let text = String::from_utf8(res.stdout)?;
    assert_eq!(text.lines().count(), 17 * 17);
    for line in text.lines() {
        let f: Vec<_> = line.split_whitespace().collect();
        let (a, b) = (parse(f[0]), parse(f[1]));
        assert_eq!(a.promote(b), parse(f[2]), "{line}");
        assert_eq!(a.can_lossless_cast(b), f[3] == "1", "{line}");
        assert_eq!(a.sum_acc_dtype(), parse(f[4]), "{line}");
    }
    Ok(())
}

#[test]
fn random_bits_and_integer_extremes() -> rustygrad::Result<()> {
    for dev in devices() {
        let key = Tensor::from_slice(&[42u32, 123], [2]).to(dev);
        let counter = Tensor::from_slice(&[900u32, 1], [2]).to(dev);
        let bits = Tensor::random_bits(&key, &counter, 9);
        assert_eq!(
            bits.to_vec_as::<u32>()?,
            [
                391165612, 165171774, 1846282750, 3347467169, 1534629504, 1916639722, 1853934916,
                3640496097, 3442122890
            ]
        );
        let x = Tensor::from_slice(&[u64::MAX, 10000001], [2]).to(dev);
        let y = Tensor::from_slice(&[64u64, 3], [2]).to(dev);
        assert_eq!(
            x.pow(&y).to_vec_as::<u64>()?,
            [1, 10000001u64.wrapping_pow(3)]
        );
        assert_eq!(x.rshift(&y).to_vec_as::<u64>()?, [0, 1250000]);
        let min = Tensor::from_slice(&[i64::MIN], []).to(dev);
        let neg = Tensor::from_slice(&[-1i64], []).to(dev);
        assert_eq!(min.trunc_div(&neg).to_vec_as::<i64>()?, [i64::MIN]);
        assert_eq!(min.minimum(&neg).to_vec_as::<i64>()?, [i64::MIN]);
    }
    Ok(())
}

#[test]
fn keccak_messages_and_jit() -> Result<()> {
    use rustygrad::Keccak;
    let hex = |t: &Tensor| -> Result<String> {
        Ok(t.to_bytes()?.iter().map(|b| format!("{b:02x}")).collect())
    };
    for device in devices() {
        let x = Tensor::from_slice(b"abc", [3]).to(device);
        let jit = TinyJit::capture([&x], |[a]| Ok([a.keccak(Keccak::Sha3_256)]))?;
        let [digest] = jit.run([&x])?;
        assert_eq!(
            hex(&digest)?,
            "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532"
        );
        let x135 = Tensor::arange(135).cast(U8).to(device);
        assert_eq!(
            hex(&x135.keccak(Keccak::Sha3_256))?,
            "fded8fd9d6551c601eeb3b7c6bc5e5cfd8aad1d015b7e9aaa9c9b9475231d5e2"
        );
        let empty = Tensor::zeros([2, 0]).cast(U8).to(device);
        assert_eq!(
            hex(&empty.keccak(Keccak::Sha3_256))?,
            "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a".repeat(2)
        );
        assert_eq!(hex(&x.hash())?, "48dd63adb30a6701316bc52e27ccb404");
    }
    Ok(())
}

#[test]
fn literal_commit_and_alu() -> Result<()> {
    use rustygrad::{Alu, Binary, Scalar};
    let small = Tensor::r#const(Scalar::Int(30), None);
    assert_eq!(small.commit_dtype(Some(I8)), I8);
    let high = Tensor::r#const(Scalar::Int(u64::MAX as i128), None);
    assert_eq!(high.commit_dtype(None), U64);
    for device in devices() {
        let x = Tensor::from_slice(&[2i16, 3], [2]).to(device);
        let out = x.alu(Alu::Binary(Binary::Add), &[&x.ufix(30)]);
        assert_eq!(out.dtype(), I16);
        assert_eq!(out.to_vec_as::<i16>()?, [32, 33]);
        let mut dest = Tensor::invalids([2], I16, device);
        assert!(dest.to_bytes().is_err());
        dest.assign(&out);
        assert_eq!(dest.to_bytes()?, out.to_bytes()?);
        let a = Tensor::from_slice(&[1f64], []).to(device);
        let b = &a + a.ufix(1.0000000001f64);
        assert_eq!(b.item_as::<f64>()?, 2.0000000001);
        let c = a.half();
        assert_eq!((&c + c.ufix(1.)).dtype(), F16);
    }
    Ok(())
}

#[test]
fn explicit_accumulator() -> Result<()> {
    for dev in devices() {
        let x = Tensor::from_slice(&[100u8, 100, 100], [1, 3]).to(dev);
        let y = Tensor::from_slice(&[1u8, 1, 1], [3, 1]).to(dev);
        assert_eq!(x.matmul_dtype(&y, I64).to_vec_as::<i64>()?, [300]);
        assert_eq!(x.matmul(&y).to_vec_as::<u8>()?, [44]);
        let t = Tensor::from([2048., 1.]).half().to(dev);
        assert_eq!(t.sum_axes_dtype(&[0], false, F32).item()?, 2049.);
        assert_eq!(t.sum().item()?, 2048.);
    }
    Ok(())
}
