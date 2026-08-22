//! G2PW 多音字消歧（g2pW ONNX 推理，对齐 onnx_api.py）
//! 输入: 整句文本（含多音字）-> 输出每字拼音（TONE3 格式）
use anyhow::Result;
use ndarray::Array;
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;
use std::collections::HashMap;

use crate::tokenizer::BertTokenizer;

fn ort_ok<T, R: std::fmt::Debug>(r: std::result::Result<T, ort::Error<R>>) -> anyhow::Result<T> {
    r.map_err(|e| anyhow::anyhow!("ort error: {:?}", e))
}

pub struct G2PW {
    session: Session,
    pub labels: Vec<String>,                    // sorted 唯一 "字 拼音"
    pub char2phonemes: HashMap<char, Vec<usize>>,
    pub chars: Vec<char>,                       // sorted unique
    pub polyphonic: std::collections::HashSet<char>,
    pub mono_dict: HashMap<char, String>,       // monophonic -> bopomofo
    pub bopo2pinyin: HashMap<String, String>,   // bopomofo -> pinyin (无调)
    pub char_bopo: HashMap<char, Vec<String>>,  // char -> [bopomofo...]
    pub pinyin_dict: HashMap<char, String>,     // char -> 拼音(首位, 带调)
    pub phrases: HashMap<String, Vec<Vec<String>>>, // 短语 -> 每字拼音列表
    pub prefix_set: std::collections::HashSet<String>, // mmseg 前缀
    pub tokenizer: BertTokenizer,
}

impl G2PW {
    pub fn load(onnx_dir: &str, g2pw_model_dir: &str, tokenizer_path: &str) -> Result<Self> {
        let b = Session::builder().map_err(|e| anyhow::anyhow!("{:?}", e))?;
        let b = b.with_optimization_level(ort::session::builder::GraphOptimizationLevel::All)
            .map_err(|e| anyhow::anyhow!("opt: {:?}", e))?;
        let mut b = b.with_execution_providers([ort::ep::CPU::default().build()])
            .map_err(|e| anyhow::anyhow!("ep: {:?}", e))?;
        let session = b.commit_from_file(&format!("{onnx_dir}/g2pW.onnx"))
            .map_err(|e| anyhow::anyhow!("commit: {:?}", e))?;
        // labels / char2phonemes
        let poly_txt = std::fs::read_to_string(format!("{g2pw_model_dir}/POLYPHONIC_CHARS.txt"))?;
        // get_phoneme_labels（config 无 use_char_phoneme -> False）
        let mut labels_set = std::collections::HashSet::new();
        let mut poly_raw: Vec<(char, String)> = Vec::new();
        for line in poly_txt.lines() {
            if line.trim().is_empty() { continue; }
            let parts: Vec<&str> = line.split('\u{9}').collect();
            if parts.len() >= 2 {
                let b = parts[1].to_string();
                if let Some(ch) = parts[0].chars().next() {
                    poly_raw.push((ch, b.clone()));
                    labels_set.insert(b);
                }
            }
        }
        let mut labels: Vec<String> = labels_set.into_iter().collect();
        labels.sort();
        let mut char2phonemes: HashMap<char, Vec<usize>> = HashMap::new();
        for (ch, b) in &poly_raw {
            if let Some(idx) = labels.iter().position(|x| x == b) {
                char2phonemes.entry(*ch).or_default().push(idx);
            }
        }
        let mut chars: Vec<char> = char2phonemes.keys().copied().collect();
        chars.sort();
        let polyphonic: std::collections::HashSet<char> = chars.iter().copied().collect();
        // mono_dict
        let mono_txt = std::fs::read_to_string(format!("{g2pw_model_dir}/MONOPHONIC_CHARS.txt"))?;
        let mut mono_dict = HashMap::new();
        for line in mono_txt.lines() {
            if line.trim().is_empty() { continue; }
            let mut it = line.split('\u{9}');
            if let (Some(c), Some(b)) = (it.next(), it.next()) {
                if let Some(ch) = c.chars().next() { mono_dict.insert(ch, b.to_string()); }
            }
        }
        // bopomofo -> pinyin
        let bopo_json = std::fs::read_to_string(format!("{g2pw_model_dir}/bopomofo_to_pinyin_wo_tune_dict.json"))?;
        let bv: serde_json::Value = serde_json::from_str(&bopo_json)?;
        let mut bopo2pinyin = HashMap::new();
        if let Some(o) = bv.as_object() {
            for (k, v) in o {
                if let Some(s) = v.as_str() { bopo2pinyin.insert(k.clone(), s.to_string()); }
            }
        }
        let _ = &mono_dict;
        // char_bopomofo_dict.json
        let cb_json = std::fs::read_to_string(format!("{g2pw_model_dir}/char_bopomofo_dict.json"))?;
        let cbv: serde_json::Value = serde_json::from_str(&cb_json)?;
        let mut char_bopo: HashMap<char, Vec<String>> = HashMap::new();
        if let Some(o) = cbv.as_object() {
            for (k, v) in o {
                if let Some(ch) = k.chars().next() {
                    if let Some(arr) = v.as_array() {
                        let list: Vec<String> = arr.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect();
                        char_bopo.insert(ch, list);
                    }
                }
            }
        }
        // pinyin_dict.json（TONE3 单字）
        let pd_path = match std::fs::read_to_string("TEMP/jieba_export/pinyin_dict.json") {
            Ok(c) => c,
            Err(_) => std::fs::read_to_string("../TEMP/jieba_export/pinyin_dict.json")?,
        };
        let pdv: serde_json::Value = serde_json::from_str(&pd_path)?;
        let mut pinyin_dict = HashMap::new();
        if let Some(o) = pdv.as_object() {
            for (k, v) in o {
                if let Some(ch) = k.chars().next() {
                    if let Some(s) = v.as_str() {
                        // 取首个拼音（pypinyin 默认首位）
                        if let Some(first) = s.split(',').next() {
                            pinyin_dict.insert(ch, first.to_string());
                        }
                    }
                }
            }
        }
        // phrases_pinyin.json
        let phr_path = match std::fs::read_to_string("TEMP/jieba_export/phrases_pinyin.json") {
            Ok(c) => c,
            Err(_) => std::fs::read_to_string("../TEMP/jieba_export/phrases_pinyin.json")?,
        };
        let pv: serde_json::Value = serde_json::from_str(&phr_path)?;
        let mut phrases: HashMap<String, Vec<Vec<String>>> = HashMap::new();
        let mut prefix_set = std::collections::HashSet::new();
        if let Some(o) = pv.as_object() {
            for (k, v) in o {
                let mut plist = Vec::new();
                if let Some(arr) = v.as_array() {
                    for item in arr {
                        if let Some(inner) = item.as_array() {
                            let syl: Vec<String> = inner.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect();
                            plist.push(syl);
                        }
                    }
                }
                phrases.insert(k.clone(), plist);
                // 前缀（含自身）
                let chars: Vec<char> = k.chars().collect();
                for i in 1..=chars.len() {
                    prefix_set.insert(chars[..i].iter().collect());
                }
            }
        }
        let tokenizer = BertTokenizer::from_tokenizer_json(tokenizer_path)?;
        eprintln!("G2PW labels: {} chars: {}", labels.len(), chars.len());
        Ok(Self { session, labels, char2phonemes, chars, polyphonic, mono_dict, bopo2pinyin, char_bopo, pinyin_dict, phrases, prefix_set, tokenizer })
    }

    /// 单字拼音（fallback，用 mono 表或 pinyin dict——简化：TONE3 char 直查）
    /// 带调拼音 -> TONE3（yín -> yin2, jué -> jue2; 调号移到音节末尾）
    pub fn tone_symbol_to_tone3(&self, p: &str) -> String {
        const TONE_SYM: [(&str, &str); 26] = [
            ("ā","a/1"),("á","a/2"),("ǎ","a/3"),("à","a/4"),
            ("ē","e/1"),("é","e/2"),("ě","e/3"),("è","e/4"),
            ("ō","o/1"),("ó","o/2"),("ǒ","o/3"),("ò","o/4"),
            ("ī","i/1"),("í","i/2"),("ǐ","i/3"),("ì","i/4"),
            ("ū","u/1"),("ú","u/2"),("ǔ","u/3"),("ù","u/4"),
            ("ǖ","v/1"),("ǘ","v/2"),("ǚ","v/3"),("ǜ","v/4"),
            ("ń","n/2"),("ǹ","n/4"),
        ];
        // 先转占位符 "/1" 等
        let mut out = p.to_string();
        let mut found = None;
        for (sym, repl) in TONE_SYM {
            if out.contains(sym) {
                let tone_char = repl.split('/').nth(1).unwrap_or("");
                if found.is_none() { found = Some(tone_char.to_string()); }
                out = out.replace(sym, repl.split('/').next().unwrap_or(""));
            }
        }
        // 移动 /N 到末尾（多个就删除中间，只留一个）
        if let Some(t) = found {
            out = out.replace('/', "");
            out.push_str(&t);
        }
        out
    }

    /// bopomofo -> TONE3 pinyin（如 ㄧ1 -> yi1）
    pub fn bopomofo_to_pinyin(&self, b: &str) -> Option<String> {
        let tone = b.chars().last()?;
        if !tone.is_digit(10) { return None; }
        let base: String = b.chars().take(b.chars().count() - 1).collect();
        let comp = self.bopo2pinyin.get(&base)?;
        Some(format!("{comp}{tone}"))
    }

    /// 单字拼音（对齐 onnx_api：mono 表优先，否则 pypinyin）
    pub fn char_pinyin_simple(&self, c: char) -> Option<String> {
        if let Some(b) = self.mono_dict.get(&c) {
            return self.bopomofo_to_pinyin(b);
        }
        self.pinyin_dict.get(&c).map(|p| self.tone_symbol_to_tone3(p)).or_else(|| {
            if let Some(list) = self.char_bopo.get(&c) {
                list.first().and_then(|b| self.bopomofo_to_pinyin(b))
            } else { None }
        })
    }

    /// 对单个多音字构造 ONNX 输入并推理（对齐 _prepare_data + prepare_onnx_input）
    pub fn predict_char(&mut self, sentence: &str, query_id: usize) -> anyhow::Result<Option<String>> {
        let text = sentence.to_lowercase();
        let chars: Vec<char> = text.chars().collect();
        let query_char = match chars.get(query_id) { Some(c) => c, None => return Ok(None) };
        // tokenize + map（简化：直接 wordpiece 逐词）
        let tokens = self.tokenizer.tokenize(&text);
        // 找 query 位置：text2token 映射（简化：按字符计数定位）
        let mut text2token = vec![0usize; chars.len()];
        {
            let mut ti = 0usize;
            for (ci, _ch) in chars.iter().enumerate() {
                while ti < tokens.len() && text2token[ci] == 0 && ti > 0 {
                    // 简单：每个 token 消耗至少1字符
                    break;
                }
                text2token[ci] = ti;
                let tok = &tokens[ti.min(tokens.len() - 1)];
                let tmp = tok.trim_start_matches("##");
                let _ = tmp;
                if tok.starts_with("##") { /* substep */ }
                else { ti += 1; }
            }
        }
        let _ = text2token;
        // text2token: 每个字符到其 token 起始（对齐 tokenize_and_map）
        // 简化逐字符累计：每个 token 消耗 len(token) 个字符（## 前缀不计）
        let mut text2token: Vec<usize> = vec![0; chars.len()];
        {
            let mut ti = 0usize;
            let mut ci = 0usize;
            let mut char_consumed = 0usize;
            for tok in &tokens {
                let plain: String = tok.trim_start_matches("##").to_string();
                let n = plain.chars().count().max(1);
                for _ in 0..n {
                    if ci < chars.len() {
                        text2token[ci] = ti;
                        ci += 1;
                    }
                }
                char_consumed += n;
                ti += 1;
                let _ = char_consumed;
            }
        }
        let position_id: i64 = text2token.get(query_id).copied().unwrap_or(query_id) as i64 + 1; // [CLS] +1
        // 构造输入
        let proc_tokens: Vec<String> = {
            let mut v = vec!["[CLS]".to_string()];
            v.extend(tokens.iter().cloned());
            v.push("[SEP]".to_string());
            v
        };
        let input_ids = self.tokenizer.convert_tokens_to_ids(&proc_tokens);
        let tt: Vec<i64> = vec![0; input_ids.len()];
        let am: Vec<i64> = vec![1; input_ids.len()];
        let nlabels = self.labels.len();
        let mut phoneme_mask = vec![0f32; nlabels];
        if let Some(pl) = self.char2phonemes.get(&query_char) {
            for &idx in pl { phoneme_mask[idx] = 1.0; }
        }
        let char_idx = self.chars.iter().position(|&c| c == *query_char).unwrap_or(0) as i64;
        let (pi, ptt, pam) = (input_ids.len(), tt.len(), am.len());
        let ids_t = Tensor::from_array(Array::from_shape_vec((1usize, pi), input_ids)?)?;
        let tt_t = Tensor::from_array(Array::from_shape_vec((1usize, ptt), tt)?)?;
        let am_t = Tensor::from_array(Array::from_shape_vec((1usize, pam), am)?)?;
        let pm_t = Tensor::from_array(Array::from_shape_vec((1usize, nlabels), phoneme_mask)?)?;
        let ci_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![char_idx])?)?;
        let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![position_id])?)?;
        let feed: Vec<(String, SessionInputValue)> = vec![
            ("input_ids".into(), ids_t.into()),
            ("token_type_ids".into(), tt_t.into()),
            ("attention_mask".into(), am_t.into()),
            ("phoneme_mask".into(), pm_t.into()),
            ("char_ids".into(), ci_t.into()),
            ("position_ids".into(), pos_t.into()),
        ];
        // 限域：session run 结束后释放 &mut self 借用
        let pred_label: Option<String> = {
            let out = ort_ok(self.session.run(feed))?;
            let (_sh, probs_slice) = out[0].try_extract_tensor::<f32>()?;
            let probs_vec: Vec<f32> = probs_slice.iter().copied().collect();
            let row_len = nlabels;
            let pred = (0..row_len).fold(0usize, |best, i| {
                if probs_vec[i] > probs_vec[best] { i } else { best }
            });
            self.labels.get(pred).cloned()
        };
        if let Some(lbl) = pred_label {
            return Ok(self.bopomofo_to_pinyin(&lbl));
        }
        Ok(None)
    }
}

impl G2PW {
    /// mmseg 正向最大匹配分词（复刻 mmseg.py）
    pub fn mmseg_cut(&self, text: &str) -> Vec<String> {
        let mut words = Vec::new();
        let mut remain = text.to_string();
        while !remain.is_empty() {
            let mut matched = String::new();
            let chars: Vec<char> = remain.chars().collect();
            let n = chars.len();
            let mut yielded = false;
            for index in 0..n {
                let word: String = chars[..index + 1].iter().collect();
                if self.prefix_set.contains(&word) {
                    matched = word.clone();
                } else {
                    if !matched.is_empty() {
                        words.push(matched.clone());
                        remain = chars[index..].iter().collect();
                    } else {
                        words.push(word.clone());
                        remain = chars[index + 1..].iter().collect();
                    }
                    yielded = true;
                    break;
                }
            }
            if !yielded {
                if !matched.is_empty() { words.push(matched); }
                else if !remain.is_empty() { words.push(remain.clone()); }
                break;
            }
        }
        words
    }

    /// lazy_pinyin（对齐 G2PW __call__）：
    /// 1) pypinyin 短语基线（mmseg 切词 -> 短语/单字）
    /// 2) 多音字位置用 G2PW 模型覆盖
    pub fn lazy_pinyin_full(&mut self, text: &str) -> Vec<String> {
        // 1) 基线
        let han_blocks = split_han_blocks(text);
        let mut result: Vec<String> = Vec::new();
        for block in han_blocks {
            let words = self.mmseg_cut(&block);
            for w in words {
                if let Some(ph) = self.phrases.get(&w) {
                    for syl in ph {
                        if let Some(p) = syl.first() {
                            result.push(self.tone_symbol_to_tone3(p));
                        }
                    }
                } else {
                    for c in w.chars() {
                        if let Some(p) = self.pinyin_dict.get(&c) {
                            result.push(self.tone_symbol_to_tone3(p.split(',').next().unwrap_or("")));
                        } else if let Some(p) = self.char_pinyin_simple(c) {
                            result.push(p);
                        } else {
                            result.push(c.to_string());
                        }
                    }
                }
            }
        }
        // 2) 多音字覆盖
        let chars: Vec<char> = text.chars().collect();
        // 保持 result 长度 == 汉字数（若非汉字字符会错位；此处 text 全汉字）
        for (qi, c) in chars.iter().enumerate() {
            if self.polyphonic.contains(c) {
                if let Ok(Some(p)) = self.predict_char(text, qi) {
                    if qi < result.len() { result[qi] = p; }
                }
            }
        }
        result
    }
}

/// 找子串在文本中的字符偏移（按字符，非字节）
fn find_substr_offset(text: &str, sub: &str) -> Option<usize> {
    let t: Vec<char> = text.chars().collect();
    let s: Vec<char> = sub.chars().collect();
    if s.is_empty() || s.len() > t.len() { return None; }
    'outer: for i in 0..=(t.len() - s.len()) {
        for j in 0..s.len() {
            if t[i + j] != s[j] { continue 'outer; }
        }
        return Some(i);
    }
    None
}

/// 把非汉字符号过滤分隔（简单版：只保留汉字块）
fn split_han_blocks(text: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        if (c as u32) >= 0x4E00 && (c as u32) <= 0x9FFF {
            cur.push(c);
        } else {
            if !cur.is_empty() { blocks.push(cur.clone()); cur.clear(); }
        }
    }
    if !cur.is_empty() { blocks.push(cur); }
    blocks
}

impl G2PW {
    /// lazy_pinyin 含标点版：非汉字符号返回原字符，汉字块走 mmseg+模型（对齐 chinese2 的 g2pw.lazy_pinyin）
    pub fn lazy_pinyin_raw(&mut self, text: &str) -> Vec<String> {
        // 逐字符切：汉字连续成块，标点独立
        let chars: Vec<char> = text.chars().collect();
        let mut result: Vec<String> = Vec::new();
        let mut i = 0usize;
        let is_han = |c: char| (c as u32) >= 0x4E00 && (c as u32) <= 0x9FFF;
        while i < chars.len() {
            if is_han(chars[i]) {
                // 收集汉字块
                let mut block = String::new();
                while i < chars.len() && is_han(chars[i]) { block.push(chars[i]); i += 1; }
                // 对该块：mmseg 切词 + 模型覆盖
                let block_py = self.lazy_pinyin_block(&block);
                result.extend(block_py);
            } else {
                result.push(chars[i].to_string());
                i += 1;
            }
        }
        result
    }

    /// 汉字块 lazy_pinyin（内部：mmseg 短语 + 多音字模型覆盖）
    fn lazy_pinyin_block(&mut self, block: &str) -> Vec<String> {
        let mut result: Vec<String> = Vec::new();
        let words = self.mmseg_cut(block);
        for w in words {
            if let Some(ph) = self.phrases.get(&w) {
                for syl in ph {
                    if let Some(p) = syl.first() {
                        result.push(self.tone_symbol_to_tone3(p));
                    }
                }
            } else {
                for c in w.chars() {
                    if let Some(p) = self.pinyin_dict.get(&c) {
                        result.push(self.tone_symbol_to_tone3(p.split(',').next().unwrap_or("")));
                    } else if let Some(p) = self.char_pinyin_simple(c) {
                        result.push(p);
                    } else {
                        result.push(c.to_string());
                    }
                }
            }
        }
        // 多音字模型覆盖
        let bchars: Vec<char> = block.chars().collect();
        for (qi, c) in bchars.iter().enumerate() {
            if self.polyphonic.contains(c) {
                if let Ok(Some(p)) = self.predict_char(block, qi) {
                    if qi < result.len() { result[qi] = p; }
                }
            }
        }
        result
    }
}
