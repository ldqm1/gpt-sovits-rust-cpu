//! 最小 npz 读取器（npz = zip of npy）。
//! 支持 dtype: <f4 <f8 <i8 <i2 |b1 |u1
use std::collections::HashMap;
use std::io::Read;

pub struct NpArray {
    pub dtype: String, // 原始 descr，如 "<f4"
    pub shape: Vec<usize>,
    pub fortran: bool, // fortran_order=True 时需列主序->行主序转置
    pub data: Vec<u8>,
}

impl NpArray {
    pub fn elem_count(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn as_f32(&self) -> Vec<f32> {
        debug_assert_eq!(self.dtype, "<f4");
        let mut out = Vec::with_capacity(self.elem_count());
        for c in self.data.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        out
    }
    pub fn as_f64(&self) -> Vec<f64> {
        debug_assert_eq!(self.dtype, "<f8");
        let mut out = Vec::with_capacity(self.elem_count());
        for c in self.data.chunks_exact(8) {
            out.push(f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
        }
        out
    }
    pub fn as_i64(&self) -> Vec<i64> {
        debug_assert_eq!(self.dtype, "<i8");
        let mut out = Vec::with_capacity(self.elem_count());
        for c in self.data.chunks_exact(8) {
            out.push(i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
        }
        out
    }
    pub fn as_i16(&self) -> Vec<i16> {
        debug_assert_eq!(self.dtype, "<i2");
        let mut out = Vec::with_capacity(self.elem_count());
        for c in self.data.chunks_exact(2) {
            out.push(i16::from_le_bytes([c[0], c[1]]));
        }
        out
    }
    pub fn as_bool(&self) -> Vec<bool> {
        debug_assert_eq!(self.dtype, "|b1");
        self.data.iter().map(|&b| b != 0).collect()
    }
}

/// 解析单个 .npy 内容
fn parse_npy(buf: &[u8]) -> anyhow::Result<NpArray> {
    if buf.len() < 10 || &buf[0..6] != b"\x93NUMPY" {
        anyhow::bail!("bad npy magic");
    }
    let (header_len, data_off) = match buf[6] {
        1 => {
            let l = u16::from_le_bytes([buf[8], buf[9]]) as usize;
            (l, 10 + l)
        }
        2 | 3 => {
            let l = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;
            (l, 12 + l)
        }
        v => anyhow::bail!("unsupported npy version {v}"),
    };
    let header = std::str::from_utf8(&buf[10..10 + header_len])?;
    // 解析 descr 与 shape
    let descr = {
        let start = header.find("'descr': ").map(|i| i + 9).unwrap_or(0);
        let rest = &header[start..];
        let end = rest.find(',').unwrap_or(rest.len());
        rest[..end].trim().trim_matches('\'').to_string()
    };
    let fortran = header.contains("'fortran_order': True");
    let shape = {
        let start = header.find("'shape': ").map(|i| i + 9).unwrap_or(0);
        let rest = &header[start..];
        let end = rest.find(')').map(|i| i + 1).unwrap_or(rest.len());
        let inner = &rest[..end].trim();
        let inner = inner.trim_start_matches('(').trim_end_matches(')').trim_end_matches(',');
        if inner.is_empty() {
            vec![]
        } else {
            inner.split(',').map(|x| x.trim().parse::<usize>().unwrap_or(0)).collect()
        }
    };
    let data = buf[data_off..].to_vec();
    Ok(NpArray { dtype: descr, shape, fortran, data })
}

/// 读取 npz 文件，key 去掉 ".npy" 后缀
pub fn load_npz(path: &str) -> anyhow::Result<HashMap<String, NpArray>> {
    let file = std::fs::File::open(path)?;
    let mut zip = zip::ZipArchive::new(file)?;
    let mut out = HashMap::new();
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        let name = entry.name().to_string();
        if !name.ends_with(".npy") {
            continue;
        }
        let mut buf = Vec::new();
        entry.read_to_end(&mut buf)?;
        let arr = parse_npy(&buf)?;
        out.insert(name.trim_end_matches(".npy").to_string(), arr);
    }
    Ok(out)
}
