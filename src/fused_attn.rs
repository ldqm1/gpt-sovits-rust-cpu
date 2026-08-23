//! P3：FusedAttn custom op（single-query attention kernel）
//! 输入：k_hist (1,H,MAXL,Dh)、v_hist (1,H,MAXL,Dh)、q (1,H,1,Dh)、
//!       k_new (1,H,1,Dh)、v_new (1,H,1,Dh)、cur_len (i64[1])
//! 语义：score over [历史前 cur_len 列 + 本步新帧] = cur_len+1 个位置；
//!       与模型原 Concat(历史,新帧) → Q·K^T/√Dh → Softmax → ·V 等价（仅浮点顺序差异，非 bitwise）。
//! 输出：o (1,H,1,Dh)
use ort::operator::{BoxedKernel, ComputeContext, KernelContext, Operator, OperatorInput, OperatorOutput, ShapeInferenceContext};
use ort::value::{Shape, SymbolicDimensions, TensorElementType, ValueType};

const SCALE_F: f32 = 5.656854152679443; // sqrt(32)，与模型 /Div 一致

pub struct FusedAttnOp;
impl Operator for FusedAttnOp {
    type Kernel<'attr> = BoxedKernel<'attr>;
    fn name(&self) -> &str { "FusedAttn" }
    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        [
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Int64),
        ]
    }
    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [OperatorOutput::required(TensorElementType::Float32)]
    }
    fn infer_shape(&self, ctx: &mut ShapeInferenceContext) -> ort::Result<()> {
        let ins = ctx.inputs();
        let h = match ins.first() {
            Some(ValueType::Tensor { shape, .. }) if shape.len() >= 4 => shape[1],
            _ => -1,
        };
        let dh = match ins.first() {
            Some(ValueType::Tensor { shape, .. }) if shape.len() >= 4 => shape[3],
            _ => -1,
        };
        let ty = ValueType::Tensor {
            ty: TensorElementType::Float32,
            shape: Shape::new([1, h, 1, dh]),
            dimension_symbols: SymbolicDimensions::empty(4),
        };
        ctx.set_output(0, &ty)?;
        Ok(())
    }
    fn create_kernel<'attr>(&self, _: &KernelContext<'attr>) -> ort::Result<Self::Kernel<'attr>> {
        Ok(Box::new(|ctx: &ComputeContext| {
            let k_in = ctx.input(0)?.ok_or_else(|| ort::Error::new("k"))?;
            let v_in = ctx.input(1)?.ok_or_else(|| ort::Error::new("v"))?;
            let q_in = ctx.input(2)?.ok_or_else(|| ort::Error::new("q"))?;
            let kn_in = ctx.input(3)?.ok_or_else(|| ort::Error::new("kn"))?;
            let vn_in = ctx.input(4)?.ok_or_else(|| ort::Error::new("vn"))?;
            let cl_in = ctx.input(5)?.ok_or_else(|| ort::Error::new("cur"))?;
            let (k_s, kh) = k_in.try_extract_tensor::<f32>()?;
            let (_v_s, vh) = v_in.try_extract_tensor::<f32>()?;
            let (_q_s, qu) = q_in.try_extract_tensor::<f32>()?;
            let (_k_s, kn) = kn_in.try_extract_tensor::<f32>()?;
            let (_v_s, vn) = vn_in.try_extract_tensor::<f32>()?;
            let (_, cl) = cl_in.try_extract_tensor::<i64>()?;
            let h = k_s[1] as usize;
            let dh = k_s[3] as usize;
            let cur_len = cl[0] as usize; // 历史有效列数
            let lp = cur_len + 1;         // 含本步新帧
            let maxl = k_s[2] as usize;
            let debug = std::env::var("AR_P3_DEBUG").map(|v| v == "1").unwrap_or(false);
            if debug {
                eprintln!("FusedAttn kernel: h={h} cur_len={cur_len} maxl={maxl} k_len={} v_len={} q_len={} kn_len={} vn_len={}",
                    kh.len(), vh.len(), qu.len(), kn.len(), vn.len());
            }
            let mut o = ctx.output(0, vec![1, h as i64, 1, dh as i64])?.ok_or_else(|| ort::Error::new("o"))?;
            let (_, oref) = o.try_extract_tensor_mut::<f32>()?;
            for hh in 0..h {
                let qo = hh * dh;
                let ko = hh * maxl * dh; // k_hist[h][l][d]
                let mut mx = -f32::INFINITY;
                let mut scores = vec![0.0f32; lp];
                // 历史前 cur_len 列
                for li in 0..cur_len {
                    let row = ko + li * dh;
                    let mut s = 0.0f32;
                    for d in 0..dh { s += qu[qo + d] * kh[row + d]; }
                    scores[li] = s / SCALE_F;
                    if scores[li] > mx { mx = scores[li]; }
                }
                // 本步新帧
                let mut s = 0.0f32;
                let knrow = hh * dh;
                for d in 0..dh { s += qu[qo + d] * kn[knrow + d]; }
                scores[cur_len] = s / SCALE_F;
                if scores[cur_len] > mx { mx = scores[cur_len]; }
                let mut sum = 0.0f32;
                for li in 0..lp { sum += (scores[li] - mx).exp(); }
                for d in 0..dh { oref[hh * dh + d] = 0.0; }
                for li in 0..cur_len {
                    let w = (scores[li] - mx).exp() / sum;
                    let vrow = ko + li * dh;
                    for d in 0..dh { oref[hh * dh + d] += w * vh[vrow + d]; }
                }
                let w = (scores[cur_len] - mx).exp() / sum;
                let vnrow = hh * dh;
                for d in 0..dh { oref[hh * dh + d] += w * vn[vnrow + d]; }
                if debug {
                    eprintln!("  head{hh}: max={mx:.4} sum_exp={sum:.2} scores[0..3]={:?} out[..2]={:?}", &scores[..3.min(lp)], &oref[hh * dh..hh * dh + 2]);
                }
            }
            Ok(())
        }))
    }
}