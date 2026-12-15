use safetensors::{Dtype, tensor::TensorView};

use crate::error::SchlierenError;

/// Convert an IEEE-754 binary16 (`F16`) bit pattern to `f64`.
#[inline]
pub fn f16_to_f64(bits: u16) -> f64 {
    let sign = u64::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);

    if exp == 0 {
        if frac == 0 {
            return if sign == 1 { -0.0 } else { 0.0 };
        }
        let mag = f64::from(frac) * (1.0_f64 / 16_777_216.0_f64);
        return if sign == 1 { -mag } else { mag };
    }

    if exp == 31 {
        if frac == 0 {
            return if sign == 1 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        return f64::NAN;
    }

    let f64_exp = u64::from(exp + 1023 - 15);
    let f64_frac = u64::from(frac) << 42;
    f64::from_bits((sign << 63) | (f64_exp << 52) | f64_frac)
}

/// Convert a Brain Float 16 (`BF16`) bit pattern to `f64`.
#[inline]
pub fn bf16_to_f64(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

/// Convert an OCP FP8 E4M3FN (`F8_E4M3`) byte to `f64`.
#[inline]
pub fn f8_e4m3_to_f64(bits: u8) -> f64 {
    let neg = (bits >> 7) & 1 == 1;
    let exp = i32::from((bits >> 3) & 0x0F);
    let mant = u32::from(bits & 0x07);
    if exp == 15 && mant == 7 {
        return f64::NAN;
    }
    let mag = if exp == 0 {
        if mant == 0 {
            return if neg { -0.0 } else { 0.0 };
        }
        f64::from(mant) * 2.0_f64.powi(-9)
    } else {
        (1.0 + f64::from(mant) / 8.0) * 2.0_f64.powi(exp - 7)
    };
    if neg { -mag } else { mag }
}

/// Convert an FP8 E5M2 (`F8_E5M2`) byte to `f64`.
#[inline]
pub fn f8_e5m2_to_f64(bits: u8) -> f64 {
    let neg = (bits >> 7) & 1 == 1;
    let exp = i32::from((bits >> 2) & 0x1F);
    let mant = u32::from(bits & 0x03);
    if exp == 31 {
        if mant == 0 {
            return if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        return f64::NAN;
    }
    let mag = if exp == 0 {
        if mant == 0 {
            return if neg { -0.0 } else { 0.0 };
        }
        f64::from(mant) * 2.0_f64.powi(-16)
    } else {
        (1.0 + f64::from(mant) / 4.0) * 2.0_f64.powi(exp - 15)
    };
    if neg { -mag } else { mag }
}

/// Decode a safetensors `TensorView` into finite `f64` values, failing closed on `NaN` or `Inf`.
pub fn decode_tensor_f64(name: &str, view: &TensorView<'_>) -> Result<Vec<f64>, SchlierenError> {
    let bytes = view.data();
    let dtype = view.dtype();
    let mut out = match dtype {
        Dtype::F64 => {
            if !bytes.len().is_multiple_of(8) {
                return Err(SchlierenError::InvalidInput(format!(
                    "tensor '{name}' F64 byte length {} is not divisible by 8",
                    bytes.len()
                )));
            }
            let mut vals = Vec::with_capacity(bytes.len() / 8);
            for chunk in bytes.as_chunks::<8>().0 {
                vals.push(f64::from_le_bytes(*chunk));
            }
            vals
        }
        Dtype::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(SchlierenError::InvalidInput(format!(
                    "tensor '{name}' F32 byte length {} is not divisible by 4",
                    bytes.len()
                )));
            }
            let mut vals = Vec::with_capacity(bytes.len() / 4);
            for chunk in bytes.as_chunks::<4>().0 {
                let raw = f32::from_le_bytes(*chunk);
                vals.push(f64::from(raw));
            }
            vals
        }
        Dtype::F16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(SchlierenError::InvalidInput(format!(
                    "tensor '{name}' F16 byte length {} is not divisible by 2",
                    bytes.len()
                )));
            }
            let mut vals = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(*chunk);
                vals.push(f16_to_f64(bits));
            }
            vals
        }
        Dtype::BF16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(SchlierenError::InvalidInput(format!(
                    "tensor '{name}' BF16 byte length {} is not divisible by 2",
                    bytes.len()
                )));
            }
            let mut vals = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(*chunk);
                vals.push(bf16_to_f64(bits));
            }
            vals
        }
        Dtype::F8_E4M3 => bytes.iter().map(|&b| f8_e4m3_to_f64(b)).collect(),
        Dtype::F8_E5M2 => bytes.iter().map(|&b| f8_e5m2_to_f64(b)).collect(),
        other => {
            return Err(SchlierenError::UnsupportedDtype {
                tensor: name.to_string(),
                dtype: other,
            });
        }
    };

    for (idx, val) in out.iter().enumerate() {
        if !val.is_finite() {
            return Err(SchlierenError::NonFiniteWeight {
                tensor: name.to_string(),
                index: idx,
            });
        }
    }
    let _ = &mut out;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_decoding_covers_normal_subnormal_and_specials() {
        assert!((f16_to_f64(0x3C00) - 1.0).abs() < 1e-12);
        assert!((f16_to_f64(0xC000) + 2.0).abs() < 1e-12);
        assert_eq!(f16_to_f64(0x0000), 0.0);
        assert!(f16_to_f64(0x8000).is_sign_negative());
        // Smallest positive f16 subnormal: 2^-24
        assert!((f16_to_f64(0x0001) - 2.0_f64.powi(-24)).abs() < 1e-16);
        assert!(f16_to_f64(0x7C00).is_infinite());
        assert!(f16_to_f64(0x7E00).is_nan());
    }

    #[test]
    fn bf16_decoding_and_fail_closed_non_finite() {
        assert!((bf16_to_f64(0x3F80) - 1.0).abs() < 1e-12);
        assert!((bf16_to_f64(0xBF80) + 1.0).abs() < 1e-12);
        assert!(bf16_to_f64(0x7FC0).is_nan());

        let mut raw = Vec::new();
        raw.extend_from_slice(&0x3F80_u16.to_le_bytes());
        raw.extend_from_slice(&0x7FC0_u16.to_le_bytes());
        let view = TensorView::new(Dtype::BF16, vec![2], &raw).unwrap();
        let err = decode_tensor_f64("w", &view).unwrap_err();
        assert!(matches!(
            err,
            SchlierenError::NonFiniteWeight { index: 1, .. }
        ));
    }

    #[test]
    fn fp8_e4m3_and_e5m2_decode_and_reject_non_finite() {
        // E4M3: 0x38 = sign 0, exp 7, mant 0 -> 1.0; 0x7F -> NaN
        assert!((f8_e4m3_to_f64(0x38) - 1.0).abs() < 1e-12);
        assert!((f8_e4m3_to_f64(0xB8) + 1.0).abs() < 1e-12);
        assert!(f8_e4m3_to_f64(0x7F).is_nan());

        // E5M2: 0x3C = sign 0, exp 15, mant 0 -> 1.0; 0x7C -> Inf
        assert!((f8_e5m2_to_f64(0x3C) - 1.0).abs() < 1e-12);
        assert!(f8_e5m2_to_f64(0x7C).is_infinite());

        let view_ok = TensorView::new(Dtype::F8_E4M3, vec![2], &[0x38, 0xB8]).unwrap();
        assert_eq!(decode_tensor_f64("fp8", &view_ok).unwrap(), vec![1.0, -1.0]);

        let view_nan = TensorView::new(Dtype::F8_E4M3, vec![2], &[0x38, 0x7F]).unwrap();
        assert!(matches!(
            decode_tensor_f64("fp8_nan", &view_nan),
            Err(SchlierenError::NonFiniteWeight { index: 1, .. })
        ));
    }
}
