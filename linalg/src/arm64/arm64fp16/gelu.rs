use tract_data::internal::f16;

// gelu(x) = relu(x) - |x| * sigmoid(-|u|), u = x * (2*sqrt(2/pi) + 2*sqrt(2/pi)*0.044715 * x^2),
// the tanh form. sigmoid(-|u|) = q / (1 + q) with q = 2^w, w = -|u| * log2(e) clamped to
// [-23, 0] and split into an integer exponent added to the bits of a cubic 2^r.
macro_rules! gelu_f16_lane {
    ($p:literal, $r:literal, $s:literal, $u:literal) => {
        concat!(
            "fabs ", $s, ".8h, ", $p, ".8h\n",
            "fmul ", $r, ".8h, ", $p, ".8h, ", $p, ".8h\n",
            "fmul ", $r, ".8h, ", $r, ".8h, v1.8h\n",
            "fadd ", $r, ".8h, ", $r, ".8h, v0.8h\n",
            "fmul ", $u, ".8h, ", $s, ".8h, ", $r, ".8h\n",
            "fmax ", $u, ".8h, ", $u, ".8h, v3.8h\n",
            "frintn ", $r, ".8h, ", $u, ".8h\n",
            "fsub ", $u, ".8h, ", $u, ".8h, ", $r, ".8h\n",
            "fcvtzs ", $r, ".8h, ", $r, ".8h, #10\n",
            "add ", $r, ".8h, ", $r, ".8h, v2.8h\n",
            "mov ", $s, ".16b, v6.16b\n",
            "fmla ", $s, ".8h, ", $u, ".8h, v7.8h\n",
            "fmul ", $s, ".8h, ", $s, ".8h, ", $u, ".8h\n",
            "fadd ", $s, ".8h, ", $s, ".8h, v5.8h\n",
            "fmul ", $s, ".8h, ", $s, ".8h, ", $u, ".8h\n",
            "fadd ", $s, ".8h, ", $s, ".8h, v4.8h\n",
            "add ", $s, ".8h, ", $s, ".8h, ", $r, ".8h\n",
            "mov ", $u, ".16b, v13.16b\n",
            "fmla ", $u, ".8h, ", $s, ".8h, v12.8h\n",
            "frecpe ", $r, ".8h, ", $u, ".8h\n",
            "frecps ", $u, ".8h, ", $u, ".8h, ", $r, ".8h\n",
            "fmul ", $r, ".8h, ", $r, ".8h, ", $u, ".8h\n",
            "fabs ", $u, ".8h, ", $p, ".8h\n",
            "fmin ", $u, ".8h, ", $u, ".8h, v14.8h\n",
            "fmul ", $u, ".8h, ", $u, ".8h, ", $s, ".8h\n",
            "fmul ", $u, ".8h, ", $u, ".8h, ", $r, ".8h\n",
            "fmul ", $u, ".8h, ", $u, ".8h, v12.8h\n",
            "fmax ", $s, ".8h, ", $p, ".8h, v15.8h\n",
            "fsub ", $s, ".8h, ", $s, ".8h, ", $u, ".8h\n",
        )
    };
}

routine_ew_rust!(aarch64;
    f16,
    arm64fp16_gelu_f16_8n,
    8,
    8,
    #[inline(never)]
    fn run(buf: &mut [f16], _: ()) {
        assert!(buf.len() % 8 == 0);
        #[target_feature(enable = "fp16")]
        unsafe fn run(buf: &mut [f16]) {
            let mut coeffs: [u16; 11] = [
                -2.302208198f32,
                -0.10294323958,
                0.0,
                -23.0,
                0.9999285346,
                0.6932604787,
                0.2426042188,
                0.0551700488,
                1.0 / 1024.0,
                1.0,
                12.0,
            ]
            .map(|c| f16::from_f32(c).to_bits());
            coeffs[2] = 10 << 10;
            unsafe {
                std::arch::asm!(concat!("
                    ld1r {{v0.8h}}, [{coef}], #2
                    ld1r {{v1.8h}}, [{coef}], #2
                    ld1r {{v2.8h}}, [{coef}], #2
                    ld1r {{v3.8h}}, [{coef}], #2
                    ld1r {{v4.8h}}, [{coef}], #2
                    ld1r {{v5.8h}}, [{coef}], #2
                    ld1r {{v6.8h}}, [{coef}], #2
                    ld1r {{v7.8h}}, [{coef}], #2
                    ld1r {{v12.8h}}, [{coef}], #2
                    ld1r {{v13.8h}}, [{coef}], #2
                    ld1r {{v14.8h}}, [{coef}], #2
                    movi v15.8h, #0
                    cmp {len}, #32
                    blt 3f
                    2:
                    ldp q16, q17, [{ptr}]
                    ldp q18, q19, [{ptr}, #32]
                    ",
                    gelu_f16_lane!("v16", "v20", "v24", "v28"),
                    gelu_f16_lane!("v17", "v21", "v25", "v29"),
                    gelu_f16_lane!("v18", "v22", "v26", "v30"),
                    gelu_f16_lane!("v19", "v23", "v27", "v31"),
                    "
                    stp q24, q25, [{ptr}]
                    stp q26, q27, [{ptr}, #32]
                    add {ptr}, {ptr}, #64
                    sub {len}, {len}, #32
                    cmp {len}, #32
                    bge 2b
                    3:
                    cbz {len}, 5f
                    4:
                    ldr q16, [{ptr}]
                    ",
                    gelu_f16_lane!("v16", "v20", "v24", "v28"),
                    "
                    str q24, [{ptr}], #16
                    subs {len}, {len}, #8
                    bne 4b
                    5:
                "),
                coef = inout(reg) coeffs.as_ptr() => _,
                ptr = inout(reg) buf.as_mut_ptr() => _,
                len = inout(reg) buf.len() => _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                );
            }
        }
        unsafe { run(buf) }
    },
    func(Gelu),
    isa(Aarch64Fp16)
);

#[cfg(test)]
mod test {
    use super::arm64fp16_gelu_f16_8n;
    use crate::frame::element_wise::ElementWiseKer;
    use tract_data::internal::f16;

    fn reference(x: f64) -> f64 {
        0.5 * x * (1.0 + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh())
    }

    #[test]
    fn matches_the_f64_reference_on_every_finite_f16() {
        if !crate::isa::IsaReq::ANY
            .needing(&[crate::isa::Isa::Aarch64Fp16])
            .satisfied_by(crate::isa::native())
        {
            return;
        }
        let mut xs: Vec<f16> =
            (0..=u16::MAX).map(f16::from_bits).filter(|x| x.is_finite()).collect();
        xs.truncate(xs.len() / 8 * 8);
        let mut ys = xs.clone();
        arm64fp16_gelu_f16_8n::run(&mut ys, ());
        for (x, y) in xs.iter().zip(&ys) {
            let want = reference(x.to_f64());
            let err = (y.to_f64() - want).abs();
            assert!(err <= 6e-3 * want.abs() + 2e-5, "gelu({x}) = {y}, expected {want}");
        }
    }
}
