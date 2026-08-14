//! M2: SoVITS 解码（sovits_decode.onnx）
//! 输入: codes int64[1,1,L] / text int64[1,N] / refer f32[1,1025,T] / sv_emb f32[1,20480] / noise f32[1,192,2L]
//! 输出: audio f32[1,1,2L*640]
use anyhow::Result;
use ndarray::Array;
use ort::ep::CPU;
use ort::session::Session;
use ort::value::Tensor;

/// ort 的 builder/session/run 错误类型为非 Send 的泛型 Error<R>，不能直接用 ? 转 anyhow，
/// 这里统一映射为字符串。
fn ort_ok<T, R>(r: std::result::Result<T, ort::Error<R>>) -> anyhow::Result<T> {
    r.map_err(|_| anyhow::anyhow!("ort error"))
}

pub struct SoVitsDecoder {
    session: Session,
}

impl SoVitsDecoder {
    pub fn new(model_path: &str) -> Result<Self> {
        let builder = ort_ok(Session::builder())?;
        let mut builder = ort_ok(builder.with_execution_providers([CPU::default().build()]))?;
        let session = ort_ok(builder.commit_from_file(model_path))?;
        Ok(Self { session })
    }

    /// 解码。codes: [L] 语义 token；text: [N] 音素 id；refer: [1025*T]；sv_emb: [20480]；noise: [192*2L]
    pub fn decode(
        &mut self,
        codes: &[i64],
        text: &[i64],
        refer: &[f32],
        sv_emb: &[f32],
        noise: &[f32],
    ) -> Result<Vec<f32>> {
        let l = codes.len();
        let n = text.len();
        let t = refer.len() / 1025;
        let frames = 2 * l;
        let codes_t = Tensor::from_array(Array::from_shape_vec((1usize, 1, l), codes.to_vec())?)?;
        let text_t = Tensor::from_array(Array::from_shape_vec((1usize, n), text.to_vec())?)?;
        let refer_t = Tensor::from_array(Array::from_shape_vec((1usize, 1025, t), refer.to_vec())?)?;
        let sv_t = Tensor::from_array(Array::from_shape_vec((1usize, 20480), sv_emb.to_vec())?)?;
        let noise_t = Tensor::from_array(Array::from_shape_vec((1usize, 192, frames), noise.to_vec())?)?;
        let outputs = ort_ok(self.session.run(ort::inputs![
            "codes" => codes_t,
            "text" => text_t,
            "refer" => refer_t,
            "sv_emb" => sv_t,
            "noise" => noise_t,
        ]))?;
        let (_shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        Ok(data.to_vec())
    }
}
