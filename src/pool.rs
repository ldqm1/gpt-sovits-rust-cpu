//! 模型会话池。
//!
//! ort 2.0.0-rc.13 的 `Session::run` 需要 `&mut self`（非线程安全共享），
//! 因此并发推理必须预建多份实例、每请求独占租借（信号量限流 + 用完归还）。
//! 池内实例在租借期间被 `&mut` 独占访问，天然无锁互斥。
use std::sync::{Arc, Mutex};

pub struct ModelPool<T> {
    items: Mutex<Vec<T>>,
    sem: Arc<tokio::sync::Semaphore>,
    capacity: usize,
}

impl<T> ModelPool<T> {
    pub fn new(items: Vec<T>) -> Self {
        let capacity = items.len();
        assert!(capacity > 0, "model pool must be non-empty");
        Self {
            items: Mutex::new(items),
            sem: Arc::new(tokio::sync::Semaphore::new(capacity)),
            capacity,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// 异步租借（tokio 上下文；等待可用实例）。
    /// 流式/流水线等需要跨线程持有时，先在 async 侧 acquire 再 move 进 std 线程。
    pub async fn acquire(self: &Arc<Self>) -> PoolGuard<T> {
        let permit = self.sem.clone().acquire_owned().await.expect("model pool semaphore closed");
        let item = self.items.lock().unwrap().pop().expect("model pool underflow");
        PoolGuard { pool: self.clone(), item: Some(item), _permit: permit }
    }

    /// 热切换：整体替换池内实例（容量保持不变；已在租借中的旧实例继续用到归还后丢弃）。
    pub fn swap_all(&self, new_items: Vec<T>) {
        assert_eq!(new_items.len(), self.capacity, "pool swap must keep capacity");
        *self.items.lock().unwrap() = new_items;
    }

    /// 同步访问池内所有实例（不经过 async acquire）——用于启动预热等一次性初始化。
    /// 池此时应处于空闲态（服务未开始接请求），直接逐个取出、调用 f、放回。
    pub fn for_each_sync(&self, mut f: impl FnMut(&mut T)) {
        let mut items = self.items.lock().unwrap();
        for it in items.iter_mut() {
            f(it);
        }
    }
}

pub struct PoolGuard<T> {
    pool: Arc<ModelPool<T>>,
    item: Option<T>,
    _permit: tokio::sync::OwnedSemaphorePermit,
}

impl<T> PoolGuard<T> {
    pub fn get_mut(&mut self) -> &mut T {
        self.item.as_mut().expect("pool guard already returned")
    }
}

impl<T> Drop for PoolGuard<T> {
    fn drop(&mut self) {
        if let Some(it) = self.item.take() {
            self.pool.items.lock().unwrap().push(it);
        }
        // _permit 释放信号量许可
    }
}
