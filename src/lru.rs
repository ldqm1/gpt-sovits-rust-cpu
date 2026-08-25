//! 简易 LRU 缓存（固定容量，超限淘汰最旧）；用于 ref_cache 防无限膨胀 + 支持主动失效。
use std::collections::{HashMap, VecDeque};

pub struct LruCache<V> {
    map: HashMap<String, V>,
    order: VecDeque<String>, // 插入顺序（队尾最新）；命中不改变顺序（最近命中提升复杂，容量小影响低）
    cap: usize,
}

impl<V> LruCache<V> {
    pub fn new(cap: usize) -> Self {
        Self { map: HashMap::new(), order: VecDeque::new(), cap }
    }

    pub fn get(&self, k: &str) -> Option<&V> {
        self.map.get(k)
    }

    /// 插入；若超 cap 淘汰最旧键。返回被淘汰的键（如有）。
    pub fn insert(&mut self, k: String, v: V) -> Option<String> {
        let mut evicted = None;
        if !self.map.contains_key(&k) {
            self.order.push_back(k.clone());
            while self.order.len() > self.cap {
                let old = self.order.pop_front().unwrap();
                self.map.remove(&old);
                evicted = Some(old);
            }
        }
        self.map.insert(k, v);
        evicted
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }
}
