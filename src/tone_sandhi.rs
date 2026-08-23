//! 中文变调（复刻 tone_sandhi.py：一/不/轻声/三声 + 合并预处理）
use std::collections::HashSet;

pub struct ToneSandhi {
    pub must_neural_tone_words: HashSet<String>,
    pub must_not_neural_tone_words: HashSet<String>,
    pub punc: HashSet<char>,
}

impl ToneSandhi {
    pub fn new() -> Self {
        // must_neural_tone_words 从 tone_sandhi.py 提取（内嵌常用）
        let neural: &str = include_str!("data/neural_words.txt");
        let must_neural_tone_words = neural.lines().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        let must_not_neural_tone_words = HashSet::from([
            "我们".into(), "你们".into(), "他们".into(), "女士".into(), "男士".into(), "孩子".into(), "日子".into(), "桌子".into(),
            "石头".into(), "老乡".into(), "普通话".into(), "星期天".into(), "安的".into(),
        ]);
        let punc = HashSet::from(['，', '。', '！', '？', '；', '、']);
        Self { must_neural_tone_words, must_not_neural_tone_words, punc }
    }

    /// 不 变调
    fn _bu_sandhi(&self, word: &str, finals: &mut Vec<String>) {
        if word.chars().count() == 3 && word.chars().nth(1) == Some('不') {
            finals[1] = swap_tone(&finals[1], '5');
        } else {
            let chars: Vec<char> = word.chars().collect();
            for (i, &ch) in chars.iter().enumerate() {
                if ch == '不' && i + 1 < chars.len() && finals[i + 1].ends_with('4') {
                    finals[i] = swap_tone(&finals[i], '2');
                }
            }
        }
    }

    /// 一 变调
    fn _yi_sandhi(&self, word: &str, finals: &mut Vec<String>) {
        let chars: Vec<char> = word.chars().collect();
        // 数字序列一保持
        if word.contains('一') && chars.iter().filter(|c| **c != '一').all(|c| c.is_numeric()) { return; }
        if chars.len() == 3 && chars[1] == '一' && chars[0] == chars[2] {
            finals[1] = swap_tone(&finals[1], '5');
        } else if word.starts_with("第一") {
            finals[1] = swap_tone(&finals[1], '1');
        } else {
            for (i, &ch) in chars.iter().enumerate() {
                if ch == '一' && i + 1 < chars.len() {
                    if finals[i + 1].ends_with('4') {
                        finals[i] = swap_tone(&finals[i], '2');
                    } else {
                        if !self.punc.contains(&chars[i + 1]) { finals[i] = swap_tone(&finals[i], '4'); }
                    }
                }
            }
        }
    }

    /// 轻声
    fn _neural_sandhi(&self, word: &str, pos: &str, finals: &mut Vec<String>) {
        let chars: Vec<char> = word.chars().collect();
        // AA 叠词 n/v/a
        for j in 1..chars.len() {
            if chars[j] == chars[j - 1] && "nva".contains(pos.chars().next().unwrap_or(' ')) && !self.must_not_neural_tone_words.contains(word) {
                finals[j] = swap_tone(&finals[j], '5');
            }
        }
        let ge_idx = word.chars().position(|c| c == '个');
        let last = chars.last().copied().unwrap_or(' ');
        if !chars.is_empty() && "吧呢哈啊呐噻嘛吖嗨呐哦哒额滴哩哟喽啰耶喔诶".contains(last) {
            let lidx = finals.len() - 1;
finals[lidx] = swap_tone(&finals[lidx], '5');
        } else if !chars.is_empty() && "的地得".contains(last) {
            let lidx = finals.len() - 1;
finals[lidx] = swap_tone(&finals[lidx], '5');
        } else if chars.len() == 1 && "了着过".contains(last) && ["ul", "uz", "ug"].contains(&pos) {
            let lidx = finals.len() - 1;
finals[lidx] = swap_tone(&finals[lidx], '5');
        } else if chars.len() > 1 && "们子".contains(last) && ['r', 'n'].contains(&pos.chars().next().unwrap_or(' ')) && !self.must_not_neural_tone_words.contains(word) {
            let lidx = finals.len() - 1;
finals[lidx] = swap_tone(&finals[lidx], '5');
        } else if chars.len() > 1 && "上下里".contains(last) && ['s', 'l', 'f'].contains(&pos.chars().next().unwrap_or(' ')) {
            let lidx = finals.len() - 1;
finals[lidx] = swap_tone(&finals[lidx], '5');
        } else if chars.len() > 1 && "来去".contains(last) && "上下进出回过起开".contains(chars[chars.len() - 2]) {
            let lidx = finals.len() - 1;
finals[lidx] = swap_tone(&finals[lidx], '5');
        } else if let Some(gidx) = ge_idx {
            // "个" 做量词后缀（含"第一个/那个/这个/几个"等）：变 5
            // Python 行为："第一个" -> e5（word_list 拆分后"个"触发 must_neural 分支）
            if gidx < finals.len() && gidx <= 2 {
                finals[gidx] = swap_tone(&finals[gidx], '5');
            }
        } else if word == "个" {
            if !finals.is_empty() {
                let fl = finals.len() - 1;
                finals[fl] = swap_tone(&finals[fl], '5');
            }
        } else if self.must_neural_tone_words.contains(word) {
            let lidx = finals.len() - 1;
finals[lidx] = swap_tone(&finals[lidx], '5');
        }
    }

    /// 三声
    fn _three_sandhi(&self, word: &str, finals: &mut Vec<String>) {
        let n = finals.len();
        if n == 2 && all_tone_three(finals) {
            finals[0] = swap_tone(&finals[0], '2');
        } else if n == 3 {
            // 简化：全三声前两个变 2
            if all_tone_three(finals) { finals[0] = swap_tone(&finals[0], '2'); finals[1] = swap_tone(&finals[1], '2'); }
            else if finals[0].ends_with('3') && finals[1].ends_with('3') && !finals[2].ends_with('3') {
                finals[0] = swap_tone(&finals[0], '2');
            }
        } else if n == 4 {
            for i in 0..2 { if all_tone_three(&finals[i*2..i*2+2].to_vec()) { finals[i*2] = swap_tone(&finals[i*2], '2'); } }
        }
    }

    pub fn modified_tone(&self, word: &str, pos: &str, finals: &mut Vec<String>) {
        self._bu_sandhi(word, finals);
        self._yi_sandhi(word, finals);
        self._neural_sandhi(word, pos, finals);
        self._three_sandhi(word, finals);
    }
}

fn all_tone_three(finals: &[String]) -> bool {
    finals.iter().all(|f| f.ends_with('3'))
}

fn swap_tone(s: &str, tone: char) -> String {
    let mut r = s.to_string();
    if !r.is_empty() {
        let last = r.pop().unwrap_or(' ');
        if last.is_ascii_digit() { r.push(tone); } else { r.push(last); r.push(tone); }
    }
    r
}
impl ToneSandhi {
    /// pre_merge_for_modify 的合并（对齐 Python：_merge_bu/_merge_yi/_merge_reduplication/_merge_continuous_three_tones/_merge_er）
    pub fn pre_merge_for_modify(&self, seg: &[(String, String)], word_finals: &[Vec<String>]) -> Vec<(String, String)> {
        let seg = self.merge_bu(seg);
        let seg = self.merge_yi(&seg);
        let seg = self.merge_reduplication(&seg);
        let seg = self.merge_continuous_three_tones(&seg, word_finals);
        let seg = self.merge_continuous_three_tones_2(&seg, word_finals);
        let seg = self.merge_er(&seg);
        seg
    }

    fn merge_bu(&self, seg: &[(String, String)]) -> Vec<(String, String)> {
        let mut new_seg: Vec<(String, String)> = Vec::new();
        let mut last_word = String::new();
        for (word, pos) in seg {
            let mut w = word.clone();
            if last_word == "不" {
                w = format!("不{w}");
            }
            let wb = w.clone();
            if wb != "不" {
                // 修正 moved
                let wv = w.clone();
                new_seg.push((wv, pos.clone()));
            }
            last_word = wb;
        }
        if last_word == "不" {
            new_seg.push((last_word, "d".to_string()));
        }
        new_seg
    }

    fn merge_yi(&self, seg: &[(String, String)]) -> Vec<(String, String)> {
        let mut new_seg: Vec<(String, String)> = Vec::new();
        let mut i = 0usize;
        while i < seg.len() {
            let (word, pos) = &seg[i];
            let mut merged = false;
            if i >= 1 && word == "一" && i + 1 < seg.len() {
                let last = if !new_seg.is_empty() { new_seg.last().unwrap().clone() } else { seg[i - 1].clone() };
                if last.0 == seg[i + 1].0 && last.1 == "v" && seg[i + 1].1 == "v" {
                    let combined = format!("{}{}{}", last.0, "一", seg[i + 1].0);
                    if !new_seg.is_empty() {
                        new_seg.last_mut().unwrap().0 = combined;
                    }
                    i += 2;
                    merged = true;
                }
            }
            if !merged {
                new_seg.push((word.clone(), pos.clone()));
                i += 1;
            }
        }
        // function 2
        let seg2 = new_seg;
        let mut out: Vec<(String, String)> = Vec::new();
        for (word, pos) in seg2 {
            if !out.is_empty() && out.last().unwrap().0 == "一" {
                let last = out.last_mut().unwrap();
                last.0 = format!("一{word}");
                last.1 = pos.clone();
            } else {
                out.push((word, pos));
            }
        }
        out
    }

    fn merge_reduplication(&self, seg: &[(String, String)]) -> Vec<(String, String)> {
        let mut new_seg: Vec<(String, String)> = Vec::new();
        for (word, pos) in seg {
            if let Some(last) = new_seg.last() {
                if word == &last.0 {
                    let l = new_seg.last_mut().unwrap();
                    l.0 = format!("{}{}", l.0, word);
                } else {
                    new_seg.push((word.clone(), pos.clone()));
                }
            } else {
                new_seg.push((word.clone(), pos.clone()));
            }
        }
        new_seg
    }

    fn merge_continuous_three_tones(&self, seg: &[(String, String)], word_finals: &[Vec<String>]) -> Vec<(String, String)> {
        let mut new_seg: Vec<(String, String)> = Vec::new();
        let mut merge_last: Vec<bool> = vec![false; seg.len()];
        for i in 0..seg.len() {
            let (word, pos) = &seg[i];
            let mut merged = false;
            if i >= 1 {
                let sub_prev = word_finals.get(i - 1).cloned().unwrap_or_default();
                let sub_cur = word_finals.get(i).cloned().unwrap_or_default();
                if all_tone_three(&sub_prev) && all_tone_three(&sub_cur) && !merge_last[i - 1] {
                    let prev_word = &seg[i - 1].0;
                    let is_red = prev_word.chars().count() == 2 && prev_word.chars().nth(0) == prev_word.chars().nth(1);
                    if !is_red && prev_word.chars().count() + word.chars().count() <= 3 {
                        if let Some(last) = new_seg.last_mut() {
                            last.0 = format!("{}{}", last.0, word);
                        }
                        merge_last[i] = true;
                        merged = true;
                    } else {
                        new_seg.push((word.clone(), pos.clone()));
                        merged = true;
                    }
                }
            }
            if !merged {
                new_seg.push((word.clone(), pos.clone()));
            }
        }
        new_seg
    }

    fn merge_continuous_three_tones_2(&self, seg: &[(String, String)], word_finals: &[Vec<String>]) -> Vec<(String, String)> {
        let mut new_seg: Vec<(String, String)> = Vec::new();
        let mut merge_last: Vec<bool> = vec![false; seg.len()];
        for i in 0..seg.len() {
            let (word, pos) = &seg[i];
            let mut merged = false;
            if i >= 1 {
                let sub_prev = word_finals.get(i - 1).cloned().unwrap_or_default();
                let sub_cur = word_finals.get(i).cloned().unwrap_or_default();
                if sub_prev.last().map(|s| s.ends_with('3')).unwrap_or(false) &&
                   sub_cur.first().map(|s| s.ends_with('3')).unwrap_or(false) &&
                   !merge_last[i - 1] {
                    let prev_word = &seg[i - 1].0;
                    let is_red = prev_word.chars().count() == 2 && prev_word.chars().nth(0) == prev_word.chars().nth(1);
                    if !is_red && prev_word.chars().count() + word.chars().count() <= 3 {
                        if let Some(last) = new_seg.last_mut() {
                            last.0 = format!("{}{}", last.0, word);
                        }
                        merge_last[i] = true;
                        merged = true;
                    } else {
                        new_seg.push((word.clone(), pos.clone()));
                        merged = true;
                    }
                }
            }
            if !merged {
                new_seg.push((word.clone(), pos.clone()));
            }
        }
        new_seg
    }

    fn merge_er(&self, seg: &[(String, String)]) -> Vec<(String, String)> {
        let mut new_seg: Vec<(String, String)> = Vec::new();
        for (word, pos) in seg {
            if let Some(last) = new_seg.last() {
                if word == "儿" && last.0 != "#" {
                    new_seg.last_mut().unwrap().0 = format!("{}{}", new_seg.last().unwrap().0, word);
                } else {
                    new_seg.push((word.clone(), pos.clone()));
                }
            } else {
                new_seg.push((word.clone(), pos.clone()));
            }
        }
        new_seg
    }
}

