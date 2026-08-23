//! P0.1 KV Native Layout 访存 microbenchmark（不改模型）
//! 对比两种 KV 布局下"每步 attention 读取 + 布局转换"的访存代价：
//!   旧：[L,512] 行主序 → 转置读(跨步) → 瘦点积(读跨步 128B 块)
//!   新：[H,L,32]  → 无转置 → 瘦点积(读连续 128B 行)
//! L ∈ {128,256,351,512,1024}，H=16，Dh=32。验证新布局不会因 transpose 消失而访存反弹。
use std::hint::black_box;
use std::time::Instant;

const H: usize = 16;
const DH: usize = 32;
const D: usize = H * DH; // 512

fn bench_l(l: usize, reps: usize) -> (f64, f64, f64, f64) {
    // 旧布局 [L,512] 行主序；新布局 [H,L,32]
    let old: Vec<f32> = vec![1.0; l * D];
    let new: Vec<f32> = vec![1.0; H * l * DH];
    let q: Vec<f32> = vec![0.5; H * DH];
    let lq = l / 2; // 当前 query 位置

    // 1) 旧布局：转置 [L,D] -> [H,L,Dh]（模拟每个 Transpose kernel 的跨步读写）
    let t0 = Instant::now();
    let mut acc = 0.0f32;
    for _ in 0..reps {
        let mut dst = vec![0.0f32; H * l * DH];
        for h in 0..H {
            for row in 0..l {
                let s = &old[row * D + h * DH..row * D + h * DH + DH];
                let drow = &mut dst[h * l * DH + row * DH..h * l * DH + row * DH + DH];
                drow.copy_from_slice(s);
            }
        }
        acc += dst[0];
    }
    black_box(acc);
    let t_trans = t0.elapsed().as_secs_f64() / reps as f64 * 1e3;

    // 2) 旧布局 score：读 q 对应 K 行（跨步：head 块间隔 512 f32 = 2048B）
    let t0 = Instant::now();
    let mut acc = 0.0f32;
    for _ in 0..reps {
        for h in 0..H {
            let mut s = 0.0f32;
            for d in 0..DH {
                s += q[h * DH + d] * old[lq * D + h * DH + d];
            }
            acc += s;
        }
    }
    black_box(acc);
    let t_old_score = t0.elapsed().as_secs_f64() / reps as f64 * 1e3;

    // 3) 新布局：无转置；score 读连续 128B 行
    let t0 = Instant::now();
    let mut acc = 0.0f32;
    for _ in 0..reps {
        for h in 0..H {
            let mut s = 0.0f32;
            for d in 0..DH {
                s += q[h * DH + d] * new[h * l * DH + lq * DH + d];
            }
            acc += s;
        }
    }
    black_box(acc);
    let t_new_score = t0.elapsed().as_secs_f64() / reps as f64 * 1e3;

    // 4) 新布局整 KV 转置代价（0，但为公平给出"无转置"参照，直接 0）
    (t_trans, t_old_score, 0.0, t_new_score)
}

#[test]
fn layout_bench() {
    let ls = [128usize, 256, 351, 512, 1024];
    println!("== P0.1 KV 布局访存对比（H=16 Dh=32；单位 ms/次） ==");
    println!("{:<6} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12} {:>10}",
        "L", "旧转置", "旧score", "旧合计", "新转置", "新score", "新合计", "加速比");
    for &l in &ls {
        let reps = if l <= 351 { 2000 } else { 1000 };
        let (t_trans, t_old, t_new_trans, t_new_score) = bench_l(l, reps);
        let old_tot = t_trans + t_old;
        let new_tot = t_new_trans + t_new_score;
        println!("{:<6} {:>12.4} {:>12.4} {:>12.4} {:>12.4} {:>12.4} {:>12.4} {:>9.2}x",
            l, t_trans, t_old, old_tot, t_new_trans, t_new_score, new_tot,
            old_tot / new_tot);
    }
    println!("（说明：旧=每次转置整 KV + 跨步读 score；新=零转置 + 连续 128B 读 score）");
}