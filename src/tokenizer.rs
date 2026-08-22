//! WordPiece tokenizer（复刻 HF BertTokenizer，读 tokenizer.json 的 vocab）
//! 服务：BERT 特征（/text）+ G2PW 多音字消歧（共用同一 tokenizer.json）
use anyhow::Result;
use std::collections::HashMap;

pub struct BertTokenizer {
    pub vocab: HashMap<String, i64>,      // token -> id
    pub id_to_token: Vec<String>,
    pub cls_id: i64,
    pub sep_id: i64,
    pub unk_id: i64,
    pub pad_id: i64,
    pub mask_id: i64,
}

impl BertTokenizer {
    /// 从 HF tokenizer.json 加载（解析 vocab 对象 + special tokens）
    pub fn from_tokenizer_json(path: &str) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let v: serde_json::Value = serde_json::from_str(&raw)?;
        // vocab 在 model.vocab
        let model = &v["model"];
        let vocab = model["vocab"].as_object().ok_or_else(|| anyhow::anyhow!("no vocab"))?;
        let mut map = HashMap::new();
        let mut id2tok: Vec<String> = Vec::new();
        for (tok, idv) in vocab {
            let id = idv.as_i64().unwrap_or(0);
            map.insert(tok.clone(), id);
            if (id as usize) >= id2tok.len() {
                id2tok.resize((id as usize) + 1, String::new());
            }
            id2tok[id as usize] = tok.clone();
        }
        // special tokens
        let cls = v["post_processor"]["single"][0]["SpecialToken"]["id"].as_str().unwrap_or("[CLS]");
        let sep = v["post_processor"]["single"][1]["Sequence"]["id"].as_str().unwrap_or("A");
        // 直接查 special ids 段
        let cls_id = *map.get(cls).unwrap_or(&101);
        let unk_id = *map.get("[UNK]").unwrap_or(&100);
        let pad_id = *map.get("[PAD]").unwrap_or(&0);
        let mask_id = *map.get("[MASK]").unwrap_or(&103);
        let sep_str = *map.get("[SEP]").unwrap_or(&102);
        let sep_id = sep_str;
        Ok(Self {
            vocab: map,
            id_to_token: id2tok,
            cls_id, sep_id, unk_id, pad_id, mask_id,
        })
    }

    pub fn tokenize(&self, text: &str) -> Vec<String> {
        // 中文逐字（bert-base-chinese 特性：所有 CJK 单字），英文/数字按 WordPiece 拆
        // 空格：HF BertTokenizer 逐字时保留空格为单独 token？实际按 whitespace split 后
        // 简化+对齐：先按 HF 的 basic_tokenizer（Chinese chars 单字，其余按空格/标点分词再 WordPiece）
        self.wordpiece_tokenize_text(text)
    }

    /// 对一整段文本做 basic + wordpiece（对齐 HF BertTokenizerFast）
    fn wordpiece_tokenize_text(&self, text: &str) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut cur_word = String::new();
        let chars: Vec<char> = text.chars().collect();
        let is_chinese = |c: char| (c as u32) >= 0x4E00 && (c as u32) <= 0x9FFF || (c as u32) >= 0x3400 && (c as u32) <= 0x4DBF;
        for &c in &chars {
            if is_chinese(c) {
                // 汉字：先 flush 英文词，再直接单字 tokenize
                if !cur_word.is_empty() {
                    self.wordpiece_word(&cur_word, &mut out);
                    cur_word.clear();
                }
                let single = c.to_string();
                self.push_or_unk(single, &mut out);
            } else if c.is_alphanumeric() {
                cur_word.push(c);
            } else {
                // 标点/空格：flush 英文；标点作为独立词 wordpiece（一般为 [UNK] 或标点 token）
                if !cur_word.is_empty() {
                    self.wordpiece_word(&cur_word, &mut out);
                    cur_word.clear();
                }
                // 空格跳过（HF 不产 token）；标点尝试 wordpiece
                if c != ' ' {
                    self.push_or_unk(c.to_string(), &mut out);
                }
            }
        }
        if !cur_word.is_empty() {
            self.wordpiece_word(&cur_word, &mut out);
        }
        out
    }

    /// 单个词的 WordPiece 拆分（最长匹配 + ## 续词）
    fn wordpiece_word(&self, word: &str, out: &mut Vec<String>) {
        if word.is_empty() { return; }
        if self.vocab.contains_key(word) {
            out.push(word.to_string());
            return;
        }
        let lower = word.to_lowercase();
        if self.vocab.contains_key(&lower) {
            out.push(lower);
            return;
        }
        // 最长匹配拆分（低代码量：按字符前缀贪婪）
        let chars: Vec<char> = lower.chars().collect();
        let mut start = 0usize;
        let mut bad = false;
        while start < chars.len() {
            let mut end = chars.len();
            let mut found = false;
            while end > start {
                let sub: String = chars[start..end].iter().collect();
                let token = if start == 0 { sub.clone() } else { format!("##{sub}") };
                if self.vocab.contains_key(&token) {
                    out.push(token);
                    start = end;
                    found = true;
                    break;
                }
                end -= 1;
            }
            if !found {
                bad = true;
                break;
            }
        }
        if bad {
            out.push("[UNK]".to_string());
        }
    }

    fn push_or_unk(&self, tok: String, out: &mut Vec<String>) {
        if self.vocab.contains_key(&tok) {
            out.push(tok);
        } else {
            out.push("[UNK]".to_string());
        }
    }

    /// 编码：返回 (input_ids, token_type_ids, attention_mask)，含 [CLS]/[SEP]
    pub fn encode(&self, text: &str) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
        let toks = self.tokenize(text);
        let mut ids = vec![self.cls_id];
        let mut tt = vec![0i64];
        let mut am = vec![1i64];
        for t in &toks {
            ids.push(*self.vocab.get(t).unwrap_or(&self.unk_id));
            tt.push(0);
            am.push(1);
        }
        ids.push(self.sep_id);
        tt.push(0);
        am.push(1);
        (ids, tt, am)
    }

    pub fn convert_tokens_to_ids(&self, toks: &[String]) -> Vec<i64> {
        toks.iter().map(|t| *self.vocab.get(t).unwrap_or(&self.unk_id)).collect()
    }
}
