//! Sizes a launcher was handed, checked on their way into a buffer's length,
//! a grid and the `int`s a kernel takes.
//!
//! The launchers are safe functions, so any numbers may come: a product that
//! wrapped would pass the check of a buffer it is far longer than, and a
//! narrowed one would reach the kernel as another size, or a negative one.

use super::qwen4::Qwen4Error;

/// Blocks the second and third axes of a grid take.
pub(super) const MAX_PLANES: usize = 65_535;

/// What `factors` multiply to.
pub(super) fn elements(what: &'static str, factors: &[usize]) -> Result<usize, Qwen4Error> {
    factors.iter().try_fold(1usize, |n, &value| {
        n.checked_mul(value)
            .ok_or(Qwen4Error::UnsupportedShape { what, value })
    })
}

/// `value` as a kernel's `int`.
pub(super) fn int(what: &'static str, value: usize) -> Result<i32, Qwen4Error> {
    i32::try_from(value).map_err(|_| Qwen4Error::UnsupportedShape { what, value })
}

/// `value` blocks as a grid's second axis.
pub(super) fn planes(what: &'static str, value: usize) -> Result<u32, Qwen4Error> {
    match value {
        0..=MAX_PLANES => Ok(value as u32),
        _ => Err(Qwen4Error::UnsupportedShape { what, value }),
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_PLANES, elements, int, planes};

    #[test]
    fn a_product_that_wraps_is_no_size() {
        assert_eq!(elements("n", &[3, 4, 5]).unwrap(), 60);
        assert_eq!(elements("n", &[]).unwrap(), 1);
        assert_eq!(elements("n", &[usize::MAX, 1]).unwrap(), usize::MAX);
        assert!(elements("n", &[3, usize::MAX / 3 + 1]).is_err());
        assert!(elements("n", &[1 << 32, 1 << 32]).is_err());
    }

    #[test]
    fn a_size_a_kernel_cannot_be_told_is_refused() {
        assert_eq!(int("n", i32::MAX as usize).unwrap(), i32::MAX);
        assert!(int("n", i32::MAX as usize + 1).is_err());
        assert!(int("n", usize::MAX).is_err());
        assert_eq!(planes("n", MAX_PLANES).unwrap(), 65_535);
        assert!(planes("n", MAX_PLANES + 1).is_err());
        assert!(planes("n", (1 << 32) + 1).is_err());
    }
}
