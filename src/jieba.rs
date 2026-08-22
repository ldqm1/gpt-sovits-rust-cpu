//! jieba 分词（复刻：词典加载 + DAG + DP 最大概率 + HMM 新词 + 词性标注 Viterbi）
use std::collections::HashMap;

pub struct Jieba {
    pub freq: HashMap<String, i64>,     // 词 -> 频次
    pub total: f64,
    pub word_tag: HashMap<String, String>, // 词 -> 默认词性
    pub hmm_start: HashMap<String, f64>,
    pub hmm_trans: HashMap<String, HashMap<String, f64>>,
    pub hmm_emit: HashMap<String, HashMap<char, f64>>,
    pub char_state: HashMap<char, Vec<(String, String)>>,
    pub pos_start: HashMap<String, f64>,
    pub pos_trans: HashMap<String, HashMap<String, f64>>,
    pub pos_emit: HashMap<String, HashMap<char, f64>>,
}

impl Jieba {
    pub fn load(dict_json: &str, export_dir: &str) -> anyhow::Result<Self> {
        let raw = std::fs::read_to_string(dict_json)?;
        let dv: serde_json::Value = serde_json::from_str(&raw)?;
        let mut freq = HashMap::new();
        let mut total = 0.0f64;
        let mut word_tag = HashMap::new();
        if let Some(obj) = dv.as_object() {
            for (w, arr) in obj {
                if let Some(v) = arr.as_array() {
                    if let Some(c) = v.get(0).and_then(|x| x.as_i64()) {
                        freq.insert(w.clone(), c); total += c as f64;
                        if let Some(tag) = v.get(1).and_then(|x| x.as_str()) { word_tag.insert(w.clone(), tag.to_string()); }
                    }
                }
            }
        }
        let mut parse_f = |p: &str, what: &str| -> anyhow::Result<()> { let _ = (p, what); Ok(()) };
        // 前缀填充（对齐 gen_pfdict：所有词的前缀补默认 0，使 DAG 可连接）
        let all_words: Vec<String> = freq.keys().cloned().collect();
        for w in all_words {
            let chars: Vec<char> = w.chars().collect();
            for i in 1..chars.len() {
                let prefix: String = chars[..i].iter().collect();
                freq.entry(prefix).or_insert(0);
            }
        }
        let _ = &mut parse_f;
        // HMM start/trans/emit
        let rs: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{export_dir}/hmm_start.json"))?)?;
        let mut hmm_start = HashMap::new();
        if let Some(o) = rs.as_object() { for (k, v) in o { hmm_start.insert(k.clone(), v.as_f64().unwrap_or(0.0)); } }
        let rt: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{export_dir}/hmm_trans.json"))?)?;
        let mut hmm_trans = HashMap::new();
        if let Some(o) = rt.as_object() { for (k, v) in o { let mut m = HashMap::new(); if let Some(inner) = v.as_object() { for (k2, v2) in inner { m.insert(k2.clone(), v2.as_f64().unwrap_or(0.0)); } } hmm_trans.insert(k.clone(), m); } }
        let re: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{export_dir}/hmm_emit.json"))?)?;
        let mut hmm_emit = HashMap::new();
        if let Some(o) = re.as_object() { for (k, v) in o { let mut m = HashMap::new(); if let Some(inner) = v.as_object() { for (k2, v2) in inner { if let Some(c2) = k2.chars().next() { m.insert(c2, v2.as_f64().unwrap_or(0.0)); } } } hmm_emit.insert(k.clone(), m); } }
        // char_state
        let rc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{export_dir}/char_state.json"))?)?;
        let mut char_state = HashMap::new();
        if let Some(o) = rc.as_object() { for (k, v) in o { if let Some(c) = k.chars().next() { let mut list = Vec::new(); if let Some(arr) = v.as_array() { for item in arr { if let Some(pair) = item.as_array() { let st = pair.get(0).and_then(|x| x.as_str()).unwrap_or(""); let tag = pair.get(1).and_then(|x| x.as_str()).unwrap_or(""); list.push((st.to_string(), tag.to_string())); } } } char_state.insert(c, list); } } }
        // pos_start/trans/emit
        let rps: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{export_dir}/pos_start.json"))?)?;
        let mut pos_start = HashMap::new();
        if let Some(o) = rps.as_object() { for (k, v) in o { pos_start.insert(k.clone(), v.as_f64().unwrap_or(0.0)); } }
        let rpt: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{export_dir}/pos_trans.json"))?)?;
        let mut pos_trans = HashMap::new();
        if let Some(o) = rpt.as_object() { for (k, v) in o { let mut m = HashMap::new(); if let Some(inner) = v.as_object() { for (k2, v2) in inner { m.insert(k2.clone(), v2.as_f64().unwrap_or(0.0)); } } pos_trans.insert(k.clone(), m); } }
        let rpe: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{export_dir}/pos_emit.json"))?)?;
        let mut pos_emit = HashMap::new();
        if let Some(o) = rpe.as_object() { for (k, v) in o { let mut m = HashMap::new(); if let Some(inner) = v.as_object() { for (k2, v2) in inner { if let Some(c2) = k2.chars().next() { m.insert(c2, v2.as_f64().unwrap_or(0.0)); } } } pos_emit.insert(k.clone(), m); } }
        Ok(Self { freq, total, word_tag, hmm_start, hmm_trans, hmm_emit, char_state, pos_start, pos_trans, pos_emit })
    }

    /// 构建 DAG：sentence 每位置到可达结尾索引
    pub fn get_dag(&self, sentence: &str) -> Vec<Vec<usize>> {
        let chars: Vec<char> = sentence.chars().collect();
        let n = chars.len();
        let mut dag = vec![Vec::new(); n];
        for k in 0..n {
            let mut i = k;
            let mut frag = chars[k].to_string();
            while i < n && self.freq.contains_key(&frag) {
                if self.freq[&frag] > 0 { dag[k].push(i); }
                i += 1;
                if i < n { frag.push(chars[i]); }
            }
        }
        dag
    }

    /// DP 最大概率路径（复刻 calc），返回每个位置选取的结束索引
    pub fn calc(&self, sentence: &str, dag: &[Vec<usize>]) -> Vec<usize> {
        let chars: Vec<char> = sentence.chars().collect();
        let n = chars.len();
        let logtotal = self.total.ln();
        let mut route = vec![n; n + 1]; // route[idx] = 该句的最优 end
        let mut scores = vec![f64::NEG_INFINITY; n + 1];
        scores[n] = 0.0;
        for idx in (0..n).rev() {
            let mut best = f64::NEG_INFINITY;
            let mut best_x = idx;
            for &x in &dag[idx] {
                let word: String = chars[idx..=x].iter().collect();
                let freq = self.freq.get(&word).copied().unwrap_or(1);
                let score = (freq as f64).ln() - logtotal + scores[x + 1];
                // Python max((score,x)): 分数相等选更大的 x（tuple 比较）
                if score > best + 1e-12 || (score - best).abs() <= 1e-12 && x > best_x {
                    best = score; best_x = x;
                }
            }
            route[idx] = best_x;
            scores[idx] = best;
        }
        route
    }

    /// 分词（无 HMM 版本，纯 DAG+DP）；词性标注后续叠加
    pub fn cut_no_hmm(&self, sentence: &str) -> Vec<String> {
        let chars: Vec<char> = sentence.chars().collect();
        let dag = self.get_dag(sentence);
        let route = self.calc(sentence, &dag);
        let mut words = Vec::new();
        let mut x = 0usize;
        let n = chars.len();
        while x < n {
            let y = route[x] + 1;
            let w: String = chars[x..y].iter().collect();
            words.push(w);
            x = y;
        }
        words
    }
}
impl Jieba {
    /// HMM 新词发现（复刻 finalseg.cut + viterbi）
    pub fn cut_hmm(&self, buf: &str) -> Vec<String> {
        const MIN_FLOAT: f64 = -3.14e100;
        let states = ['B', 'M', 'E', 'S'];
        // Python PrevStatus: B<-[E,S], M<-[M,B], S<-[S,E], E<-[B,M]
        let prev_map: HashMap<char, Vec<char>> = [
            ('B', vec!['E', 'S']),
            ('M', vec!['M', 'B']),
            ('S', vec!['S', 'E']),
            ('E', vec!['B', 'M']),
        ].into_iter().collect();
        // PrevStatus: E->B/S, M->M/E, B->M/E, S->B/S（jieba: 'E':['B','S'], 'S':['B','S'], 'M':['M','E'], 'B':['M','E']）
        let obs: Vec<char> = buf.chars().collect();
        let n = obs.len();
        if n == 0 { return vec![]; }
        // 查找字符是否都是汉字（re_han 过滤，简化：全中文字符）
        let all_han = obs.iter().all(|c| (0x4E00..=0x9FFF).contains(&(*c as u32)));
        if !all_han {
            // 非汉字块：按 re_skip/其他，简化直接返回每个字符
            return obs.iter().map(|c| c.to_string()).collect();
        }
        // Viterbi
        let mut v: Vec<HashMap<char, f64>> = Vec::with_capacity(n);
        let mut paths: HashMap<char, Vec<char>> = HashMap::new();
        let mut init = HashMap::new();
        let start_s = ['B', 'M', 'E', 'S'];
        for s in start_s.iter() {
            let sp = self.hmm_start.get(&s.to_string()).copied().unwrap_or(MIN_FLOAT);
            let ep = self.hmm_emit.get(&s.to_string()).and_then(|m| m.get(&obs[0])).copied().unwrap_or(MIN_FLOAT);
            init.insert(*s, sp + ep);
            paths.insert(*s, vec![*s]);
        }
        v.push(init);
        for t in 1..n {
            let mut row = HashMap::new();
            let mut newpath: HashMap<char, Vec<char>> = HashMap::new();
            for &y in states.iter() {
                let em = self.hmm_emit.get(&y.to_string()).and_then(|m| m.get(&obs[t])).copied().unwrap_or(MIN_FLOAT);
                let mut best = f64::NEG_INFINITY;
                let mut best_state = 'B';
                if let Some(allowed) = prev_map.get(&y) {
                    for &pc in allowed.iter() {
                        if let Some(prev_score) = v[t - 1].get(&pc) {
                            let tp = self.hmm_trans.get(&pc.to_string()).and_then(|m| m.get(&y.to_string())).copied().unwrap_or(MIN_FLOAT);
                            let score = prev_score + tp + em;
                            if score > best { best = score; best_state = pc; }
                        }
                    }
                }
                row.insert(y, best);
                let mut np = paths.get(&best_state).cloned().unwrap_or_default();
                np.push(y);
                newpath.insert(y, np);
            }
            v.push(row);
            paths = newpath;
        }
        let _ = &v;
        let mut best_end = 'S';
        let mut best_score = f64::NEG_INFINITY;
        for &e in ['E', 'S'].iter() {
            if let Some(sc) = v[n - 1].get(&e) {
                if *sc > best_score { best_score = *sc; best_end = e; }
            }
        }
        let pos_list = paths.get(&best_end).cloned().unwrap_or_default();
        // 由 BMES 序列分组
        let mut words = Vec::new();
        let mut begin = 0usize;
        let mut nexti = 0usize;
        let mut cur = String::new();
        for (i, &pos) in pos_list.iter().enumerate() {
            match pos {
                'B' => { begin = i; }
                'E' => {
                    let w: String = obs[begin..=i].iter().collect();
                    words.push(w);
                    nexti = i + 1;
                    cur.clear();
                }
                'S' => {
                    words.push(obs[i].to_string());
                    nexti = i + 1;
                    cur.clear();
                }
                _ => {}
            }
        }
        let _ = begin; let _ = nexti;
        if !cur.is_empty() { words.push(cur); }
        words
    }

    /// 完整 cut（复刻 __cut_DAG：DAG+DP，单字累积 buf 用 HMM）
    pub fn cut(&self, sentence: &str) -> Vec<String> {
        let dag = self.get_dag(sentence);
        let route = self.calc(sentence, &dag);
        let chars: Vec<char> = sentence.chars().collect();
        let n = chars.len();
        let mut words = Vec::new();
        let mut x = 0usize;
        let mut buf = String::new();
        while x < n {
            let y = route[x] + 1;
            let l_word: String = chars[x..y].iter().collect();
            if y - x == 1 {
                buf.push_str(&l_word);
            } else {
                flush_buf(&mut buf, &mut words, self);
                words.push(l_word);
            }
            x = y;
        }
        flush_buf(&mut buf, &mut words, self);
        words
    }
}

fn flush_buf(buf: &mut String, words: &mut Vec<String>, j: &Jieba) {
    if buf.is_empty() { return; }
    if buf.chars().count() == 1 {
        words.push(buf.clone());
    } else if !j.freq.contains_key(buf) {
        let rec = j.cut_hmm(buf);
        for t in rec { words.push(t); }
    } else {
        for c in buf.chars() { words.push(c.to_string()); }
    }
    buf.clear();
}

impl Jieba {
    /// 词性标注 Viterbi（复刻 posseg.viterbi；状态 = "B-n"/"M-v" 复合）
    /// obs: 短字符串（汉字块），返回 [(词, 词性)]
    pub fn viterbi_pos(&self, obs_chars: &[char]) -> Vec<(String, String)> {
        const MIN_FLOAT: f64 = -3.14e100;
        const MIN_INF: f64 = f64::NEG_INFINITY;
        let n = obs_chars.len();
        if n == 0 { return vec![]; }
        let all_states: Vec<String> = self.pos_start.keys().cloned().collect();
        // 每个字符候选
        let cand = |c: char| -> Vec<String> {
            if let Some(list) = self.char_state.get(&c) {
                let mut v = Vec::new();
                for (st, tag) in list { v.push(format!("{st}->{tag}")); }
                v
            } else { all_states.clone() }
        };
        let mut v: Vec<HashMap<String, f64>> = Vec::new();
        let mut mem: Vec<HashMap<String, String>> = Vec::new();
        // init
        {
            let mut row = HashMap::new();
            let mut mrow = HashMap::new();
            for y in cand(obs_chars[0]) {
                let sp = self.pos_start.get(&y).copied().unwrap_or(MIN_FLOAT);
                let ep = self.pos_emit.get(&y).and_then(|m| m.get(&obs_chars[0])).copied().unwrap_or(MIN_FLOAT);
                row.insert(y.clone(), sp + ep);
                mrow.insert(y, String::new());
            }
            v.push(row); mem.push(mrow);
            if std::env::var("VV3").is_ok() {
                let same: bool = v[0].keys().all(|k| mem[0].contains_key(k)) && mem[0].keys().all(|k| v[0].contains_key(k));
                eprintln!("same_v_mem0={same} init: v0.len={} mem0.len={} v0keys={:?} mem0keys={:?}",
                    v[0].len(), mem[0].len(),
                    v[0].keys().take(3).collect::<Vec<_>>(),
                    mem[0].keys().take(3).collect::<Vec<_>>());
            }
        }
        for t in 1..n {
            // prev_states = mem[t-1] 中 trans 非空
            let mut prev_states: Vec<String> = Vec::new();
            if let Some(pm) = mem.get(t - 1) {
                for (x, _) in pm {
                    if let Some(tr) = self.pos_trans.get(x) {
                        if !tr.is_empty() { prev_states.push(x.clone()); }
                    }
                }
            }
            // prev_states_expect_next
            let mut psen: std::collections::HashSet<String> = std::collections::HashSet::new();
            for x in &prev_states {
                if let Some(tr) = self.pos_trans.get(x) {
                    for y in tr.keys() { psen.insert(y.clone()); }
                }
            }
            // obs_states
            if std::env::var("VV6").is_ok() && t == 1 {
                eprintln!("t=1 prev_states={:?} cand1={:?}", &prev_states[..prev_states.len().min(5)], &cand(obs_chars[1])[..cand(obs_chars[1]).len().min(5)]);
            }
            let mut obs_states: Vec<String> = cand(obs_chars[t]).into_iter()
                .filter(|y| psen.contains(y)).collect();
            if obs_states.is_empty() {
                if !psen.is_empty() { obs_states = psen.into_iter().collect(); }
                else { obs_states = all_states.clone(); }
            }
            let mut row = HashMap::new();
            let mut mrow = HashMap::new();
            for y in obs_states {
                let mut best = f64::NEG_INFINITY;
                let mut bs = String::new();
                for y0 in &prev_states {
                    let pv = v[t - 1].get(y0).copied().unwrap_or(MIN_FLOAT);
                    let tp = self.pos_trans.get(y0).and_then(|m| m.get(&y)).copied().unwrap_or(MIN_INF);
                    let ep = self.pos_emit.get(&y).and_then(|m| m.get(&obs_chars[t])).copied().unwrap_or(MIN_FLOAT);
                    let sc = pv + tp + ep;
                    if sc > best { best = sc; bs = y0.clone(); }
                }
                row.insert(y.clone(), best);
                mrow.insert(y, bs);
            }
            if std::env::var("VV4").is_ok() {
                let same: bool = v.last().unwrap().keys().all(|k| mem.last().unwrap().contains_key(k)) && mem.last().unwrap().keys().all(|k| v.last().unwrap().contains_key(k));
                eprintln!("t={t} same={same} vlen={} memlen={} prev_states={}", v.last().unwrap().len(), mem.last().unwrap().len(), prev_states.len());
            }
            v.push(row); mem.push(mrow);
        }
        // last = max over mem[-1].keys 的 v
        if std::env::var("VV2").is_ok() {
            eprintln!("viterbi_pos: n={} memlens={:?}", n, mem.iter().map(|m| m.len()).collect::<Vec<_>>());
            if let (Some(lm), Some(lv)) = (mem.last(), v.last()) {
                eprintln!("  last mem keys {:?}", lm.keys().take(6).collect::<Vec<_>>());
                eprintln!("  last v keys {:?}", lv.keys().take(6).collect::<Vec<_>>());
                for y in lm.keys().take(3) {
                    eprintln!("    y={y} v={:?}", lv.get(y));
                }
            }
        }
        let mut best_state = String::new();
        if let (Some(last_mem), Some(last_v)) = (mem.last(), v.last()) {
            let mut bs: f64 = f64::NEG_INFINITY;
            for y in last_mem.keys() {
                if let Some(sc) = last_v.get(y) {
                    if *sc > bs { bs = *sc; best_state = y.clone(); }
                }
            }
        }
        // backtrace
        if std::env::var("VV5").is_ok() {
            eprintln!("best_state={:?} mem_last_keys={:?}", best_state, mem.last().map(|m| m.keys().take(3).collect::<Vec<_>>()));
        }
        let mut route: Vec<String> = vec![String::new(); n];
        let mut state = best_state;
        let mut i = n - 1;
        loop {
            route[i] = state.clone();
            if i == 0 { break; }
            if let Some(m) = mem.get(i) {
                if let Some(prev) = m.get(&state) {
                    state = prev.clone();
                } else { break; }
            } else { break; }
            i -= 1;
        }
        // 组装
        let mut words: Vec<(String, String)> = Vec::new();
        let mut begin = 0usize;
        let mut nexti = 0usize;
        let get_pos = |st: &str| -> char { st.chars().next().unwrap_or('S') };
        let get_tag = |st: &str| -> String {
            if let Some(idx) = st.find('>') { st[idx + 1..].to_string() }
            else if let Some(idx) = st.find('-') { st[idx + 1..].to_string() }
            else { st.to_string() }
        };
        for (i, st) in route.iter().enumerate() {
            match get_pos(st) {
                'B' => { begin = i; }
                'E' => {
                    let w: String = obs_chars[begin..=i].iter().collect();
                    let tag = get_tag(st);
                    words.push((w, tag));
                    nexti = i + 1;
                }
                'S' => {
                    let tag = get_tag(st);
                    words.push((obs_chars[i].to_string(), tag));
                    nexti = i + 1;
                }
                _ => {}
            }
        }
        if nexti < n {
            if let Some(rem) = route.get(nexti) {
                let w: String = obs_chars[nexti..].iter().collect();
                let tag = get_tag(rem);
                words.push((w, tag));
            }
        }
        words
    }

    /// debug: 打印 viterbi 的 candidates/prev_states/route
/// debug: 打印 viterbi 的 candidates/prev_states/route
    pub fn viterbi_debug(&self, obs_chars: &[char]) {
        let all_states: Vec<String> = self.pos_start.keys().cloned().collect();
        let c0 = obs_chars[0];
        let cand0 = if let Some(list) = self.char_state.get(&c0) {
            list.iter().map(|(st, tag)| format!("{st}->{tag}")).collect::<Vec<_>>()
        } else { all_states.clone() };
        eprintln!("cand0 for {:?} = {:?}", c0, &cand0[..cand0.len().min(5)]);
        for st in &cand0[..cand0.len().min(5)] {
            eprintln!("  start {st}={:?} emit={:?}", self.pos_start.get(st), self.pos_emit.get(st).and_then(|m| m.get(&c0)));
        }
        let r = self.viterbi_pos(obs_chars);
        eprintln!("viterbi result = {:?}", r);
        eprintln!("pos_trans count = {}", self.pos_trans.len());
        eprintln!("char_state 半 = {:?}", self.char_state.get(&'半').map(|v| v.iter().take(4).collect::<Vec<_>>()));
        eprintln!("pos_emit keys sample = {:?}", self.pos_emit.keys().take(3).collect::<Vec<_>>());
    }

    /// posseg.lcut 对拍（复刻 __cut_DAG）：返回 [(词, 词性)]
    pub fn lcut(&self, sentence: &str) -> Vec<(String, String)> {
        let dag = self.get_dag(sentence);
        let route = self.calc(sentence, &dag);
        let chars: Vec<char> = sentence.chars().collect();
        let n = chars.len();
        let mut out: Vec<(String, String)> = Vec::new();
        let mut x = 0usize;
        let mut buf = String::new();
        while x < n {
            let y = route[x] + 1;
            let l_word: String = chars[x..y].iter().collect();
            if y - x == 1 {
                buf.push_str(&l_word);
            } else {
                // flush buf
                postag_flush_buf(&mut buf, &mut out, self);
                let tag = self.word_tag.get(&l_word).cloned().unwrap_or_else(|| "x".to_string());
                out.push((l_word, tag));
            }
            x = y;
        }
        postag_flush_buf(&mut buf, &mut out, self);
        out
    }
}

fn postag_flush_buf(buf: &mut String, out: &mut Vec<(String, String)>, j: &Jieba) {
    if buf.is_empty() { return; }
    let bchars: Vec<char> = buf.chars().collect();
    if bchars.len() == 1 {
        let tag = j.word_tag.get(buf).cloned().unwrap_or_else(|| "x".to_string());
        out.push((buf.clone(), tag));
    } else if !j.freq.contains_key(buf) {
        // HMM 词性识别（简化：按汉字块逐字 Viterbi）
        let rec = j.viterbi_pos(&bchars);
        for (w, t) in rec { out.push((w, t)); }
    } else {
        for c in buf.chars() {
            let tag = j.word_tag.get(&c.to_string()).cloned().unwrap_or_else(|| "x".to_string());
            out.push((c.to_string(), tag));
        }
    }
    buf.clear();
}
